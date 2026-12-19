"""Obj-3/5: fewer timesteps for the converted spiking ResNet-18 (photo latency).

One 256-step pass per held-out photo records the running output after every
step; from it: accuracy at a fixed step count, and an EARLY-EXIT rule: stop
at the first step t >= t_min where the predicted class has not changed for
the last `stable` steps (output depends only on spikes so far, so this is
exact, not an approximation). Rule is chosen on the field VALIDATION photos
(highest accuracy within 1 point of the 256-step accuracy, fewest mean steps),
then reported on the test photos.

Run (GPU, WSL venv with spikingjelly):
  python scripts/early_exit_photo.py --model runs/run_field_rn18_tom/snn_converted_p999_T256.pt --out runs/run_early_exit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_data import plantdoc, plantvillage, tom2024  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def trace(snn, items, device, T: int, batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """[N, T] predicted class after each step (running sum of outputs) + labels."""
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    preds, ys = [], []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        x = torch.stack([tf(load()) for load, _ in chunk]).to(device)
        for m in snn.modules():
            if hasattr(m, "reset"):
                m.reset()
        acc, steps = 0, []
        with torch.no_grad():
            for _ in range(T):
                acc = acc + snn(x)
                steps.append(acc.argmax(1).cpu())
        preds.append(torch.stack(steps, 1).numpy())
        ys += [y for _, y in chunk]
    return np.concatenate(preds), np.array(ys)


def exit_step(p: np.ndarray, t_min: int, stable: int) -> np.ndarray:
    """Per photo: index of the exit step (0-based) under the rule; last step if never stable."""
    T = p.shape[1]
    out = np.full(len(p), T - 1)
    for n in range(len(p)):
        for t in range(max(t_min, stable) - 1, T):
            if (p[n, t - stable + 1:t + 1] == p[n, t]).all():
                out[n] = t
                break
    return out


def rule_metrics(p, y, t_min, stable):
    e = exit_step(p, t_min, stable)
    return {"accuracy": float((p[np.arange(len(p)), e] == y).mean()), "mean_steps": float(e.mean() + 1),
            "p90_steps": float(np.percentile(e + 1, 90))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=BASE / "runs/run_field_rn18_tom/snn_converted_p999_T256.pt")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--traces", type=Path, help="reuse a saved traces.npz instead of running the network")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.traces:
        d = np.load(a.traces)
        names = sorted({k[:-2] for k in d.files})
        analyse({n: (d[f"{n}_p"], d[f"{n}_y"]) for n in names}, a)
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    snn = torch.load(a.model, map_location="cpu", weights_only=False).to(device).eval()
    sets = {"val_pd": plantdoc("val"), "val_tom": tom2024("val"), "test_pd": plantdoc("test"),
            "test_tom": tom2024("test"), "test_lab": plantvillage("test")}
    traces = {}
    for name, items in sets.items():
        t0 = time.time()
        traces[name] = trace(snn, items, device, a.T)
        print(f"{name}: n={len(items)} acc@T={np.mean(traces[name][0][:, -1] == traces[name][1]):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "traces.npz", **{f"{k}_p": v[0] for k, v in traces.items()},
                        **{f"{k}_y": v[1] for k, v in traces.items()})
    analyse(traces, a)


def analyse(traces: dict, a) -> None:
    res = {"model": str(a.model), "T": a.T, "fixed_steps": {}, "rules_val": [], "chosen": None, "test": {}}
    for name, (p, y) in traces.items():
        res["fixed_steps"][name] = {t: float((p[:, t - 1] == y).mean()) for t in (16, 32, 48, 64, 96, 128, 192, 256) if t <= a.T}
    # choose the rule on validation photos (PlantDoc + TOM2024 val pooled)
    pv = np.concatenate([traces["val_pd"][0], traces["val_tom"][0]])
    yv = np.concatenate([traces["val_pd"][1], traces["val_tom"][1]])
    full = float((pv[:, -1] == yv).mean())
    for t_min in (8, 16, 32, 64, 96, 128, 160, 192):
        for stable in (8, 16, 32, 48, 64):
            res["rules_val"].append({"t_min": t_min, "stable": stable, **rule_metrics(pv, yv, t_min, stable)})
    ok = [r for r in res["rules_val"] if r["accuracy"] >= full - 0.01]
    # no qualifying rule = early exit does not help: report the most accurate rule, flagged
    best = min(ok, key=lambda r: (r["mean_steps"], -r["accuracy"])) if ok else max(
        res["rules_val"], key=lambda r: (r["accuracy"], -r["mean_steps"]))
    res["chosen"] = {**best, "val_accuracy_at_T": full, "within_1_point_of_full_T": bool(ok)}
    for name in ("test_pd", "test_tom", "test_lab"):
        p, y = traces[name]
        res["test"][name] = {"at_T": float((p[:, -1] == y).mean()), **rule_metrics(p, y, best["t_min"], best["stable"])}
    (a.out / "early_exit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"chosen": res["chosen"], "test": res["test"]}, indent=1))


if __name__ == "__main__":
    main()
