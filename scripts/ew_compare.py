"""Obj-4 / H0-H1: early warning — sensor SNN vs conventional methods.

Same training data (data/sim/earlywarn_bridge.csv, RAMP windows positive), same
time-ordered 80/20 split with a W-row gap, same loss (class-weighted CE),
optimiser (Adam 1e-3), epochs (50) and best-val-F1 checkpoint rule for every
learned model, 3 seeds each. Scored by early_warning.score_fires on the
held-out week + the 10 virtual scenarios (data/sim/scenarios/), never trained on.

Methods
  snn        delta ON/OFF spikes -> 2 LIF layers (the NeuroCrop model)
  snn_sod    same SNN, send-on-delta (level-crossing) spikes: sees slow drift
  threshold  the existing rule detector (% + absolute change, per-crop), no learning
  logreg     logistic regression on the z-scored raw window
  mlp_raw    ANN 64-32 on the z-scored raw window
  mlp_delta  ANN twin of the SNN: same delta input, same 64-32 sizes, ReLU
  gru        GRU(32) over the z-scored raw window (standard temporal deep model)

Energy: operations per window inference (SNN: measured spike-driven
accumulates; ANN: multiply-accumulates) x 45 nm energy per op
(AC 0.9 pJ, MAC 4.6 pJ; Horowitz, ISSCC 2014). A theoretical
neuromorphic-hardware estimate, NOT a laptop measurement: on a CPU the
SNN does not save energy.

All data SIMULATED. Run: python scripts/ew_compare.py --out runs/run_ew_compare
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from early_warning import WINDOW, score_fires  # noqa: E402
from spike_encode import delta_encode, sod_encode  # noqa: E402
from train_sensor_snn import SensorSNN, build_windows, load_series  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
E_AC, E_MAC = 0.9e-12, 4.6e-12
TRAIN_CSV = BASE / "data/sim/earlywarn_bridge.csv"


def test_sets() -> list[tuple[str, Path, str]]:
    sets = [("holdout", BASE / "data/sim/earlywarn_holdout.csv", "held-out week, same ramp")]
    man = BASE / "data/sim/scenarios/manifest.json"
    if man.exists():
        for m in json.loads(man.read_text(encoding="utf-8")):
            sets.append((m["name"], BASE / "data/sim/scenarios" / f"{m['name']}.csv", m["change_vs_training"]))
    return sets


# ---------- conventional models (all return (logits, 0.0) like SensorSNN) ----------
class LogReg(torch.nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc = torch.nn.Linear(n_in, 2)

    def forward(self, x):
        return self.fc(x.flatten(1)), 0.0


class MLP(torch.nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x.flatten(1)), 0.0


class GRU(torch.nn.Module):
    def __init__(self, n_feat, hidden=32):
        super().__init__()
        self.gru = torch.nn.GRU(n_feat, hidden, batch_first=True)
        self.fc = torch.nn.Linear(hidden, 2)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1]), 0.0


def raw_windows(csv_path):
    _, states, raw = load_series(csv_path)
    n = len(raw) - WINDOW + 1
    return np.stack([raw[i:i + WINDOW] for i in range(n)]).astype(np.float32)


def train(net, X, y, seed, epochs=50, lr=1e-3, batch=32):
    """Identical protocol to scripts/train_sensor_snn.py."""
    random.seed(seed)
    cut = int(len(y) * 0.8)
    tr, va = list(range(0, cut - WINDOW)), list(range(cut, len(y)))
    g = torch.Generator().manual_seed(seed)
    n_pos = int(y[tr].sum())
    w = torch.tensor([len(tr) / max(1, 2 * (len(tr) - n_pos)), len(tr) / max(1, 2 * n_pos)])
    loss_fn, opt = torch.nn.CrossEntropyLoss(weight=w), torch.optim.Adam(net.parameters(), lr=lr)
    best, best_state = -1.0, None
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(tr), generator=g).split(batch):
            idx = [tr[i] for i in b]
            opt.zero_grad()
            loss_fn(net(X[idx])[0], y[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(X[va])[0].argmax(1)
        t = y[va]
        tp, fp, fn = int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 1)).sum()), int(((t == 1) & (p == 0)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return best


def snn_ops(net: SensorSNN, x: torch.Tensor) -> float:
    """Mean spike-driven accumulates per window (input, hidden1, hidden2 spikes x fan-out)."""
    net.lif1.reset_mem()
    net.lif2.reset_mem()
    ops = 0.0
    with torch.no_grad():
        for t in range(x.shape[1]):
            s0 = x[:, t, :]
            s1, _ = net.lif1(net.fc1(s0))
            s2, _ = net.lif2(net.fc2(s1))
            ops += float(s0.sum() * 64 + s1.sum() * 32 + s2.sum() * 2)
    return ops / x.shape[0]


def ann_macs(name: str, n_flat: int, n_feat: int) -> int:
    if name == "logreg":
        return n_flat * 2
    if name.startswith("mlp"):
        return n_flat * 64 + 64 * 32 + 32 * 2
    if name == "gru":
        return WINDOW * 3 * (n_feat * 32 + 32 * 32) + 32 * 2
    raise KeyError(name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Early-warning comparison: SNN vs conventional.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--methods", nargs="+", default=None, help="subset of methods (default: all)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import neurocrop as nc
    cfg = nc.load_config(BASE / "neurocrop_config.json")

    Xd, y = build_windows(TRAIN_CSV, WINDOW, include_ramp=True)          # [N,7,8] delta spikes
    Xr_np = raw_windows(TRAIN_CSV)
    cut = int(len(y) * 0.8)
    mu = Xr_np[:cut - WINDOW].reshape(-1, Xr_np.shape[-1]).mean(0)       # train-only normalisation
    sd = Xr_np[:cut - WINDOW].reshape(-1, Xr_np.shape[-1]).std(0) + 1e-6
    Xr = torch.from_numpy((Xr_np - mu) / sd)
    Xs = torch.from_numpy(sod_encode(Xr_np))
    n_feat = Xr.shape[-1]

    makers = {
        "snn": (lambda: SensorSNN(), "delta"),
        "snn_sod": (lambda: SensorSNN(), "sod"),
        "logreg": (lambda: LogReg(WINDOW * n_feat), "raw"),
        "mlp_raw": (lambda: MLP(WINDOW * n_feat), "raw"),
        "mlp_delta": (lambda: MLP(Xd.shape[1] * Xd.shape[2]), "delta"),
        "gru": (lambda: GRU(n_feat), "raw"),
    }
    sets = [(n, p, c, *load_series(p)) for n, p, c in test_sets()]
    results: dict = {"methods": {}, "test_sets": {n: c for n, _, c, *_ in sets},
                     "data": "SIMULATED (pcse_bridge_v1)", "train_csv": TRAIN_CSV.name,
                     "energy_note": "theoretical 45nm per-op energy (AC 0.9 pJ, MAC 4.6 pJ, Horowitz 2014); not measured"}

    def evaluate(fires_for) -> dict:
        per = {}
        for name, _, _, ts, states, raw in sets:
            fires = fires_for(raw)
            with torch.no_grad():
                leads, far = score_fires(ts, states, fires, a.horizon)
            per[name] = {"leads": [l["lead_min"] for l in leads],
                         "prodrome": [l["prodrome_min"] for l in leads],
                         "warned": sum(l["lead_min"] > 0 for l in leads), "events": len(leads),
                         "far_rate": far["far_rate"], "false_alerts_per_week": far["false_alerts_per_week"]}
        return per

    # rule baseline (deterministic, crop thresholds of the simulated Potato file)
    def rule_fires(raw):
        def f(end):
            return int(nc.detect_event(raw[end - 1], raw[end], cfg, crop_type="Potato")[0] != "NORMAL")
        return f
    results["methods"]["threshold"] = {"params": 0, "runs": [{"seed": None, "per_set": evaluate(rule_fires)}],
                                       "ops_per_window": 4, "op": "compare"}

    if a.methods:
        makers = {k: v for k, v in makers.items() if k in a.methods}
    for name, (make, kind) in makers.items():
        runs, first_net = [], None
        for seed in a.seeds:
            torch.manual_seed(seed)
            net = make()
            X = {"delta": Xd, "sod": Xs, "raw": Xr}[kind]
            t0 = time.time()
            val_f1 = train(net, X, y, seed, a.epochs)
            first_net = first_net or net

            def fires_for(raw, net=net, kind=kind):
                cache = {}

                def f(end):
                    if end not in cache:
                        w = raw[end - WINDOW + 1:end + 1]
                        x = (delta_encode(w) if kind == "delta" else sod_encode(w) if kind == "sod"
                             else ((w - mu) / sd).astype(np.float32))
                        cache[end] = int(net(torch.from_numpy(np.asarray(x, dtype=np.float32))[None])[0].argmax(1).item() == 1)
                    return cache[end]
                return f
            per = evaluate(fires_for)
            # latency: batch-1 CPU forward on 200 windows
            xs = X[:200]
            with torch.no_grad():
                t1 = time.perf_counter()
                for i in range(len(xs)):
                    net(xs[i:i + 1])
                ms = (time.perf_counter() - t1) * 1000 / len(xs)
            runs.append({"seed": seed, "val_f1": val_f1, "train_s": time.time() - t0,
                         "cpu_ms_per_window": ms, "per_set": per})
            print(f"{name} seed {seed}: val_f1={val_f1:.3f} holdout leads={per['holdout']['leads']} "
                  f"far={per['holdout']['far_rate']:.3f}", flush=True)
        params = sum(p.numel() for p in make().parameters())
        entry = {"params": params, "input": kind, "runs": runs}
        if name.startswith("snn"):
            ops = snn_ops(first_net, Xd if kind == "delta" else Xs)
            entry.update(ops_per_window=ops, op="AC", energy_pj=ops * E_AC * 1e12)
        else:
            macs = ann_macs(name, WINDOW * n_feat if kind == "raw" else Xd.shape[1] * Xd.shape[2], n_feat)
            entry.update(ops_per_window=macs, op="MAC", energy_pj=macs * E_MAC * 1e12)
        results["methods"][name] = entry

    # summary table: mean over seeds and over scenario sets
    summary = {}
    for name, m in results["methods"].items():
        row = {}
        for set_name in results["test_sets"]:
            vals = [r["per_set"][set_name] for r in m["runs"]]
            row[set_name] = {
                "warned": float(np.mean([v["warned"] for v in vals])),
                "mean_lead_min": float(np.mean([np.mean(v["leads"]) for v in vals])),
                "far_rate": float(np.mean([v["far_rate"] for v in vals])),
                "false_alerts_per_week": float(np.mean([v["false_alerts_per_week"] for v in vals])),
                "lead_sd_over_seeds": float(np.std([np.mean(v["leads"]) for v in vals])),
            }
        summary[name] = row
    results["summary"] = summary
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ew_compare.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    lines = ["| method | params | ops/window | est. energy (pJ) | " + " | ".join(results["test_sets"]) + " |",
             "|---|---|---|---|" + "---|" * len(results["test_sets"])]
    for name, m in results["methods"].items():
        cells = [f"{summary[name][s]['warned']:.1f}/5, {summary[name][s]['mean_lead_min']:.0f}m, "
                 f"FAR {summary[name][s]['far_rate']:.1%}, {summary[name][s]['false_alerts_per_week']:.1f} FA/wk"
                 for s in results["test_sets"]]
        e = f"{m['energy_pj']:.0f}" if "energy_pj" in m else "-"
        lines.append(f"| {name} | {m['params']} | {m['ops_per_window']:.0f} {m['op']} | {e} | " + " | ".join(cells) + " |")
    (a.out / "ew_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
