"""Obj-3/4: sensor-side SNN — delta-spike windows -> NORMAL / STRESS.

A window of W consecutive readings (sensor order from neurocrop_config.json)
is delta-encoded by scripts/spike_encode.py into W-1 steps of ON/OFF spikes;
two LIF layers integrate them; a linear readout of the summed spikes gives
NORMAL vs STRESS logits. Labels from `expected_transition_state`: windows
holding an EVENT row (or a RAMP prodrome row with --include-ramp) are
positive. Train/val split is by time (last 20% of the series is validation,
with a W-row gap), so overlapping windows never straddle the split.
Independent testing is done by scripts/early_warning.py on a different
simulated week (data/sim/earlywarn_holdout.csv).

Run: python scripts/train_sensor_snn.py --csv data/sim/earlywarn_bridge.csv --include-ramp --encoding sod --epochs 50 --out runs/run_sensor_snn_sod
     (runs/run_sensor_snn_delta = same with --encoding delta, kept for comparison)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import snntorch as snn
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spike_encode import SENSOR_KEYS, delta_encode, sod_encode  # noqa: E402

ENCODERS = {"delta": delta_encode, "sod": sod_encode}

BASE = Path(__file__).resolve().parent.parent


def load_series(csv_path: str | Path):
    """Rows with sensor_status ok -> (timestamps, states, raw [T, n_sensors])."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("sensor_status", "ok") == "ok"]
    raw = np.array([[float(r[k]) for k in SENSOR_KEYS] for r in rows], dtype=float)
    return ([r["timestamp"] for r in rows],
            [r.get("expected_transition_state", "NORMAL") for r in rows], raw)


def build_windows(csv_path: str | Path, window: int = 8, include_ramp: bool = False, encoding: str = "delta"):
    """(N, W-1, 2*n_sensors) spikes (delta or send-on-delta) + (N,) 0/1 labels."""
    _, states, raw = load_series(csv_path)
    n = len(raw) - window + 1
    X = torch.from_numpy(ENCODERS[encoding](np.stack([raw[i:i + window] for i in range(n)])))

    def pos(flags):
        return any(s == "EVENT" or (include_ramp and s == "RAMP") for s in flags)

    y = torch.tensor([1 if pos(states[i:i + window]) else 0 for i in range(n)])
    return X, y


class SensorSNN(torch.nn.Module):
    def __init__(self, n_in: int = 2 * len(SENSOR_KEYS), beta: float = 0.9):
        super().__init__()
        self.fc1 = torch.nn.Linear(n_in, 64)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid())
        self.fc2 = torch.nn.Linear(64, 32)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid())
        self.readout = torch.nn.Linear(32, 2)

    def forward(self, x):
        """x: [B, T, n_in] spikes -> (logits [B, 2], hidden spike rate)."""
        self.lif1.reset_mem()
        self.lif2.reset_mem()
        logits, spikes, n = 0, 0, 0
        for t in range(x.shape[1]):
            s1, _ = self.lif1(self.fc1(x[:, t, :]))
            s2, _ = self.lif2(self.fc2(s1))
            logits = logits + self.readout(s2)
            spikes += s1.sum().item() + s2.sum().item()
            n += s1.numel() + s2.numel()
        return logits, spikes / max(1, n)


def load_sensor_model(run_dir: str | Path):
    """(net in eval mode, encoder) for a trained run directory; the encoder is
    read from its metrics file so weights and spike coding always match."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metrics_sensor_snn.json").read_text(encoding="utf-8"))
    enc = "sod" if meta.get("encoding") in ("sod", "sod_resid") else "delta"  # sod_resid: on 24-h changes
    net = SensorSNN()
    net.load_state_dict(torch.load(run_dir / "best_sensor_snn.pt", map_location="cpu"))
    net.eval()
    return net, ENCODERS[enc]


def main() -> None:
    ap = argparse.ArgumentParser(description="Sensor-side SNN stress classifier.")
    ap.add_argument("--csv", type=Path, default=BASE / "data/sim/earlywarn_bridge.csv")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--include-ramp", action="store_true",
                    help="label RAMP-prodrome windows positive (early-warning training)")
    ap.add_argument("--encoding", choices=list(ENCODERS), default="delta",
                    help="delta = step change; sod = send-on-delta (sees slow drift)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    X, y = build_windows(a.csv, a.window, include_ramp=a.include_ramp, encoding=a.encoding)
    cut = int(len(y) * 0.8)
    tr_i = list(range(0, cut - a.window))
    va_i = list(range(cut, len(y)))
    if a.max_train:
        tr_i = sorted(random.Random(a.seed).sample(tr_i, min(a.max_train, len(tr_i))))
    print(f"windows={len(y)} pos={int(y.sum())} train={len(tr_i)} (pos {int(y[tr_i].sum())}) "
          f"val={len(va_i)} (pos {int(y[va_i].sum())})", flush=True)
    train_dl = DataLoader(TensorDataset(X[tr_i], y[tr_i]), batch_size=a.batch, shuffle=True)
    val_dl = DataLoader(TensorDataset(X[va_i], y[va_i]), batch_size=a.batch)

    net = SensorSNN()
    n_pos = int(y[tr_i].sum())
    w = torch.tensor([len(tr_i) / max(1, 2 * (len(tr_i) - n_pos)), len(tr_i) / max(1, 2 * n_pos)])
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    a.out.mkdir(parents=True, exist_ok=True)

    def evaluate():
        net.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for x, t in val_dl:
                pred = net(x)[0].argmax(1)
                tp += int(((t == 1) & (pred == 1)).sum())
                fp += int(((t == 0) & (pred == 1)).sum())
                fn += int(((t == 1) & (pred == 0)).sum())
                tn += int(((t == 0) & (pred == 0)).sum())
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return (tp + tn) / max(1, tp + fp + fn + tn), prec, rec

    best_f1, history = -1.0, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        net.train()
        tot_loss, tot_n, s_sum = 0.0, 0, 0.0
        for x, t in train_dl:
            opt.zero_grad()
            out, r = net(x)
            loss = loss_fn(out, t)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(t)
            tot_n += len(t)
            s_sum += r * len(t)
        acc, prec, rec = evaluate()
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, tot_n), "val_acc": acc,
                        "val_precision": prec, "val_recall": rec, "val_f1": f1,
                        "spike_rate": s_sum / max(1, tot_n), "minutes": (time.time() - t0) / 60})
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"epoch {ep}/{a.epochs} loss={history[-1]['train_loss']:.3f} "
                  f"val_f1={f1:.3f} rec={rec:.3f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                       a.out / "best_sensor_snn.pt")
    h = history[-1]
    metrics = {"model": f"sensor-snn-{a.encoding}-{2 * len(SENSOR_KEYS)}-64-32-2", "sensors": SENSOR_KEYS,
               "encoding": a.encoding, "encoding_note": "ON/OFF spikes, thresholds = config absolute_change_thresholds",
               "csv": a.csv.name, "window": a.window, "include_ramp": a.include_ramp,
               "windows_n": len(y), "positives": int(y.sum()),
               "train_n": len(tr_i), "val_n": len(va_i), "split": "time-ordered 80/20 with W-row gap",
               "best_val_f1": best_f1, "final_val_recall": h["val_recall"],
               "final_val_precision": h["val_precision"], "mean_spike_rate": h["spike_rate"],
               "params": sum(p.numel() for p in net.parameters()), "seed": a.seed,
               "history": history}
    (a.out / "metrics_sensor_snn.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(f"best val_f1={best_f1:.4f} params={metrics['params']} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
