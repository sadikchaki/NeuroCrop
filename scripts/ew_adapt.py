"""Obj-4: early warning adapted to REAL sensor behaviour (sim-to-real fix).

Why: on real greenhouse sensors the simulator-trained live model alerts ~33x/week
on healthy crops (scripts/ew_real.py). Here the models learn "normal" from real
readings and "stress" from the project's stress pattern added on top of them.

Data: AGC 2019 greenhouse (data/greenhouse/agc2_15min, MEASURED, no labels) +
the simulated training week (data/sim/earlywarn_bridge.csv).
  train  4 compartments (TRAIN_COMPS), rows before SPLIT; stress pattern added
         with VARIED shape (linear/exp/sigmoid), prodrome 4-16 steps, size 0.4-1.2
  val    same 4 compartments, rows from SPLIT: checkpoint + global alert rule
  test   2 other compartments (TEST_COMPS), rows from SPLIT: never trained on.
         First BASELINE_DAYS = site baseline (thresholds / scaling / site rule),
         scored on the days after it. Stress for scoring = the simulator's own
         pattern (linear, 8 steps; full and half size) and a slow 12-h build-up.
Inputs: change vs the same time yesterday (24 h residual). Per site: send-on-delta
thresholds (SNN) and z-scaling (ANNs) learnt from the site's baseline week.
Added stress rows are SEMI-SYNTHETIC; clean alert counts are on real readings.

Alert = P(stress) >= p_min for k consecutive windows, once per run of firing
windows, and no new alert within COOLDOWN windows of the last one (as live).
A stress event counts as warned only if an alert is actually sent during its
prodrome (before onset). Rules: global = best detection on val with <= 1 clean
alert/week; site = same criterion on the site's own baseline week.

Run: python scripts/ew_adapt.py --out runs/run_ew_adapt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from early_warning import STEP_MIN, WINDOW  # noqa: E402
from ew_compare import GRU, MLP, TRAIN_CSV, LogReg, test_sets  # noqa: E402
from spike_encode import DELTA_THRESHOLDS, fit_site_thresholds, sod_encode  # noqa: E402
from train_sensor_snn import SensorSNN, load_sensor_model, load_series  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
DAY = 24 * 60 // STEP_MIN
W = WINDOW
TRAIN_COMPS = ["AICU", "Automatoes", "Digilog", "IUACAAS"]
TEST_COMPS = ["Reference", "TheAutomators"]
SPLIT = datetime(2020, 3, 23)
BASELINE_DAYS = 7
P_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
K_GRID = (1, 2, 3, 4)
COOLDOWN = 24  # windows = 6 h between alerts for one zone
MAX_FA_WEEK = 1.0
SENSORS = ["air_temp_c", "relative_humidity_pct", "soil_moisture_vwc_pct", "co2_ppm"]


# ---------------- data ----------------
def segments(ts: list[str], raw: np.ndarray):
    t = np.array(ts, dtype="datetime64[s]")
    gap = np.flatnonzero(np.diff(t) != np.timedelta64(STEP_MIN, "m")) + 1
    cuts = [0, *gap.tolist(), len(t)]
    return [(t[a:b], raw[a:b]) for a, b in zip(cuts, cuts[1:]) if b - a >= DAY + W]


def ramp_scale(n: int, R: int, shape: str) -> float:
    p = 1.0 - n / (R + 1)
    return p ** 2 if shape == "exp" else 1.0 / (1.0 + np.exp(-10.0 * (p - 0.5))) if shape == "sigmoid" else p


def inject(raw: np.ndarray, rng, per_week: float, R_choices, shapes, scale_range):
    """Add the simulator's stress pattern (pcse_bridge: air +9 C, RH -28, soil x(1-0.35))
    at random onsets >= 130 rows apart. Returns raw copy, row states, [(onset, R)]."""
    out, states, events = raw.copy(), np.zeros(len(raw), np.int8), []  # 0 normal, 1 ramp, 2 onset
    n_events = int(round(len(raw) * STEP_MIN / (60 * 24 * 7) * per_week))
    free = np.ones(len(raw), bool)
    free[:DAY + W + max(R_choices)] = False
    for _ in range(n_events):
        if not free.any():
            break
        e = int(rng.choice(np.flatnonzero(free)))
        R, shape = int(rng.choice(R_choices)), str(rng.choice(shapes))
        scale = float(rng.uniform(*scale_range))
        free[max(0, e - 130 - R):e + 130] = False
        for n in range(R, -1, -1):
            s = scale * ramp_scale(n, R, shape) if n else scale
            r = out[e - n]
            r[0] += 9.0 * s
            r[1] = max(15.0, r[1] - 28.0 * s)
            r[2] = max(5.0, r[2] * (1.0 - 0.35 * s))
            states[e - n] = 2 if n == 0 else 1
        events.append((e, R))
    return out, states, events


def chunks_of(seg_t, seg_raw, states, events, lo, hi):
    """Windows on the 24-h residual whose END time is in [lo, hi), as one contiguous chunk."""
    res = seg_raw[DAY:] - seg_raw[:-DAY]
    win = np.lib.stride_tricks.sliding_window_view(res, W, axis=0).transpose(0, 2, 1)  # [n, W, 4]
    pos = np.lib.stride_tricks.sliding_window_view((states[DAY:] > 0).astype(np.int8), W).max(1)
    end_row = DAY + W - 1 + np.arange(len(win))
    end_t = seg_t[end_row]
    keep = np.flatnonzero((end_t >= np.datetime64(lo)) & (end_t < np.datetime64(hi)))
    if len(keep) == 0:
        return None
    a, b = keep[0], keep[-1] + 1
    ev = [(e, R) for e, R in events if end_row[a] + R <= e <= end_row[b - 1]]
    return {"res": win[a:b].astype(np.float32), "y": pos[a:b], "end_row": end_row[a:b], "raw": seg_raw,
            "events": ev, "hours": end_t[a:b]}


def load_comp(name: str):
    ts, _, raw = load_series(BASE / "data/greenhouse/agc2_15min" / f"{name}.csv")
    return segments(ts, raw)


def build(segs, lo, hi, mode: str, seed: int):
    """mode: clean | varied (training) | full | half | slow (scoring patterns)."""
    rng = np.random.default_rng(seed)
    out = []
    for t, r in segs:
        if mode == "clean":
            rr, st, ev = r, np.zeros(len(r), np.int8), []
        elif mode == "varied":
            rr, st, ev = inject(r, rng, 5, (4, 8, 12, 16), ("linear", "exp", "sigmoid"), (0.4, 1.2))
        else:
            R, sc = {"full": (8, (1.0, 1.0)), "half": (8, (0.5, 0.5)), "slow": (48, (1.0, 1.0))}[mode]
            rr, st, ev = inject(r, rng, 3 if mode == "slow" else 5, (R,), ("linear",), sc)
        c = chunks_of(t, rr, st, ev, lo, hi)
        if c is not None:
            out.append(c)
    return out


def site_params(segs, lo, hi, target):
    """Baseline period [lo, hi) of a site, CLEAN readings: SoD thresholds + residual scale."""
    res = [c["res"][:, -1] for c in build(segs, lo, hi, "clean", 0)]
    base = np.concatenate(res)
    return {"th": fit_site_thresholds(base, target), "sd": base.std(0) + 1e-6}


# ---------------- models ----------------
def encode(kind: str, res: np.ndarray, site: dict) -> torch.Tensor:
    if kind == "sod":
        return torch.from_numpy(sod_encode(res, site["th"]))
    return torch.from_numpy((res / site["sd"]).astype(np.float32))


def fit(net, X, y, Xv, yv, seed, epochs=30, batch=128, lr=1e-3):
    random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    n_pos = int(y.sum())
    w = torch.tensor([len(y) / max(1, 2 * (len(y) - n_pos)), len(y) / max(1, 2 * n_pos)], dtype=torch.float32)
    loss_fn, opt = torch.nn.CrossEntropyLoss(weight=w), torch.optim.Adam(net.parameters(), lr=lr)
    yt = torch.from_numpy(y.astype(np.int64))
    best, best_state = -1.0, None
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(y), generator=g).split(batch):
            opt.zero_grad()
            loss_fn(net(X[b])[0], yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(Xv[i:i + 4096])[0].argmax(1) for i in range(0, len(Xv), 4096)]).numpy()
        tp, fp, fn = int(((yv == 1) & (p == 1)).sum()), int(((yv == 0) & (p == 1)).sum()), int(((yv == 1) & (p == 0)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return best


def probs(net, X) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([torch.softmax(net(X[i:i + 4096])[0], 1)[:, 1].numpy() for i in range(0, len(X), 4096)])


# ---------------- scoring ----------------
def alert_rows(p, end_row, p_min, k, cooldown=COOLDOWN):
    """Rows at which the live rule sends an alert (once per firing run, cooldown between alerts)."""
    out, streak, warned, last = [], 0, False, -10 ** 9
    for i, v in enumerate(p >= p_min):
        streak = streak + 1 if v else 0
        if streak == 0:
            warned = False
        if streak >= k and not warned and i - last > cooldown:
            out.append(int(end_row[i]))
            warned, last = True, i
    return out


def score(chunk_probs, chunks, p_min, k, cooldown=COOLDOWN):
    """chunk_probs aligned with chunks. Returns alerts/week (all alerts) + per-event warned & lead."""
    n_alerts, n_win, warned, leads, events = 0, 0, 0, [], 0
    for p, c in zip(chunk_probs, chunks):
        al = alert_rows(p, c["end_row"], p_min, k, cooldown)
        n_win += len(p)
        stress_rows = set()
        for e, R in c["events"]:
            events += 1
            hit = [a for a in al if e - R <= a <= e - 1]
            stress_rows.update(range(e - R, e + W))  # alerts whose window holds stress rows are not false
            if hit:
                warned += 1
                leads.append((e - min(hit)) * STEP_MIN)
        n_alerts += sum(a not in stress_rows for a in al)
    weeks = n_win * STEP_MIN / (60 * 24 * 7)
    return {"false_alerts_per_week": n_alerts / weeks if weeks else 0.0, "events": events,
            "warned": warned / events if events else None, "mean_lead_min": float(np.mean(leads)) if leads else 0.0}


def choose_rule(p_clean, clean, p_full, full, p_half, half):
    """Best mean warned rate (full + half) with <= MAX_FA_WEEK clean alerts/week; else fewest alerts."""
    rows = []
    for pm in P_GRID:
        for k in K_GRID:
            fa = score(p_clean, clean, pm, k)["false_alerts_per_week"]
            det = np.mean([score(p_full, full, pm, k)["warned"] or 0, score(p_half, half, pm, k)["warned"] or 0])
            rows.append((fa, det, pm, k))
    ok = [r for r in rows if r[0] <= MAX_FA_WEEK]
    fa, det, pm, k = max(ok, key=lambda r: (r[1], -r[0])) if ok else min(rows, key=lambda r: (r[0], -r[1]))
    return {"p_min": pm, "k": k, "fa_per_week": fa, "warned": det, "meets_fa_limit": bool(ok)}


def guard_rule(g, p_clean, clean):
    """Site guard: keep the global rule unless the site's baseline week is noisier than allowed;
    then make it stricter (higher p_min, then more windows), never looser."""
    order = sorted({(pm, k) for pm in P_GRID for k in K_GRID if (pm, k) >= (g["p_min"], g["k"])})
    for pm, k in order:
        fa = score(p_clean, clean, pm, k)["false_alerts_per_week"]
        if fa <= MAX_FA_WEEK:
            return {"p_min": pm, "k": k, "baseline_fa_per_week": fa, "changed": (pm, k) != (g["p_min"], g["k"])}
    return {"p_min": order[-1][0], "k": order[-1][1], "baseline_fa_per_week": fa, "changed": True}


# ---------------- main ----------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--methods", nargs="+", default=None, help="subset of methods (default: all)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    far = datetime(2100, 1, 1)
    base_end = SPLIT + timedelta(days=BASELINE_DAYS)

    # target normal spike rate = simulated training data's NORMAL residual windows (as ew_diurnal)
    sim_ts, sim_states, sim_raw = load_series(TRAIN_CSV)
    sim_res = sim_raw[DAY:] - sim_raw[:-DAY]
    sim_win = np.lib.stride_tricks.sliding_window_view(sim_res, W, axis=0).transpose(0, 2, 1)
    sim_pos = np.lib.stride_tricks.sliding_window_view(
        np.array([s in ("RAMP", "EVENT") for s in sim_states[DAY:]], np.int8), W).max(1)
    s_norm = sod_encode(sim_win[sim_pos == 0])
    target = (s_norm[..., :4] + s_norm[..., 4:]).sum(1).mean(0)
    sim_site = {"th": DELTA_THRESHOLDS, "sd": sim_res[np.array([s == "NORMAL" for s in sim_states[DAY:]])].std(0) + 1e-6}

    comps = {c: load_comp(c) for c in TRAIN_COMPS + TEST_COMPS}
    t_start = {c: min(t[0] for t, _ in s) for c, s in comps.items()}
    site = {c: site_params(comps[c], t_start[c], t_start[c] + np.timedelta64(BASELINE_DAYS, "D"), target) for c in TRAIN_COMPS}
    site.update({c: site_params(comps[c], SPLIT, base_end, target) for c in TEST_COMPS})

    data = {"train": {c: build(comps[c], datetime(2000, 1, 1), SPLIT, "varied", 1 + i) for i, c in enumerate(TRAIN_COMPS)}}
    for mode, sd in (("clean", 0), ("full", 2), ("half", 3)):
        data[f"val_{mode}"] = {c: build(comps[c], SPLIT, far, mode, sd + 10 * i) for i, c in enumerate(TRAIN_COMPS)}
    for mode, sd in (("clean", 0), ("full", 4), ("half", 5), ("slow", 6)):
        data[f"base_{mode}"] = {c: build(comps[c], SPLIT, base_end, mode, sd + 10 * i) for i, c in enumerate(TEST_COMPS)}
        data[f"test_{mode}"] = {c: build(comps[c], base_end, far, mode, sd + 10 * i) for i, c in enumerate(TEST_COMPS)}
    flat = lambda name: [(c, ch) for c, chs in data[name].items() for ch in chs]  # noqa: E731
    n_train = sum(len(ch["y"]) for _, ch in flat("train"))
    print(f"train windows {n_train} (+{len(sim_win)} simulated), positive "
          f"{sum(int(ch['y'].sum()) for _, ch in flat('train'))}; test weeks "
          f"{sum(len(ch['y']) for _, ch in flat('test_clean')) * STEP_MIN / 10080:.1f}", flush=True)

    methods = {"snn_sod": (lambda: SensorSNN(), "sod"), "logreg": (lambda: LogReg(W * 4), "z"),
               "mlp": (lambda: MLP(W * 4), "z"), "gru": (lambda: GRU(4), "z"),
               "mlp_sod": (lambda: MLP((W - 1) * 8), "sod")}  # ANN twin: same spikes as the SNN
    if a.methods:
        methods = {k: v for k, v in methods.items() if k in a.methods}
    else:
        methods.pop("mlp_sod")  # run separately (runs/run_ew_adapt_mlp_sod/), added after the main run
    res = {"design": __doc__.split("\n\n")[1:4], "split": SPLIT.isoformat(), "train_comps": TRAIN_COMPS,
           "test_comps": TEST_COMPS, "cooldown_windows": COOLDOWN, "max_false_alerts_per_week": MAX_FA_WEEK,
           "site_params": {c: {"th": np.round(v["th"], 3).tolist(), "sd": np.round(v["sd"], 3).tolist()} for c, v in site.items()},
           "target_spike_rate": target.round(3).tolist(), "methods": {}}

    def stack(name, kind):
        xs = [encode(kind, ch["res"], site[c]) for c, ch in flat(name)]
        return torch.cat(xs), np.concatenate([ch["y"] for _, ch in flat(name)])

    def chunk_probs(net, kind, name, comp=None):
        return [probs(net, encode(kind, ch["res"], site[c])) for c, ch in flat(name) if comp in (None, c)]

    def chunks(name, comp=None):
        return [ch for c, ch in flat(name) if comp in (None, c)]

    for mname, (make, kind) in methods.items():
        Xtr, ytr = stack("train", kind)
        Xs = encode(kind, sim_win.astype(np.float32), sim_site)
        Xtr, ytr = torch.cat([Xtr, Xs]), np.concatenate([ytr, sim_pos])
        Xv, yv = torch.cat([stack("val_full", kind)[0], stack("val_clean", kind)[0]]), np.concatenate(
            [stack("val_full", kind)[1], stack("val_clean", kind)[1]])
        runs = []
        for seed in a.seeds:
            torch.manual_seed(seed)
            net = make()
            f1 = fit(net, Xtr, ytr, Xv, yv, seed, a.epochs)
            P = {n: chunk_probs(net, kind, n) for n in ("val_clean", "val_full", "val_half")}
            g = choose_rule(P["val_clean"], chunks("val_clean"), P["val_full"], chunks("val_full"),
                            P["val_half"], chunks("val_half"))
            run = {"seed": seed, "val_f1": f1, "global_rule": g, "test": {}}
            for c in TEST_COMPS:
                B = {m: chunk_probs(net, kind, f"base_{m}", c) for m in ("clean", "full", "half")}
                srule = choose_rule(B["clean"], chunks("base_clean", c), B["full"], chunks("base_full", c),
                                    B["half"], chunks("base_half", c))
                T = {m: chunk_probs(net, kind, f"test_{m}", c) for m in ("clean", "full", "half", "slow")}
                guard = guard_rule(g, B["clean"], chunks("base_clean", c))
                run["test"][c] = {"site_rule_chosen": srule, "site_guard_chosen": guard}
                for label, (pm, k, cd) in {"global_rule_no_cooldown": (g["p_min"], g["k"], 0),
                                           "global_rule": (g["p_min"], g["k"], COOLDOWN),
                                           "site_rule": (srule["p_min"], srule["k"], COOLDOWN),
                                           "site_guard": (guard["p_min"], guard["k"], COOLDOWN)}.items():
                    run["test"][c][label] = {m: score(T[m], chunks(f"test_{m}", c), pm, k, cd)
                                             for m in ("clean", "full", "half", "slow")}
            if kind == "sod":  # cross-check on the 11 simulated weeks (global rule, default thresholds)
                sim = []
                for nm, path, _ in test_sets():
                    ts, sts, rw = load_series(path)
                    st = np.array([{"RAMP": 1, "EVENT": 2}.get(s, 0) for s in sts], np.int8)
                    ev = []
                    for e in np.flatnonzero(st == 2):
                        R = 0
                        while e - R - 1 >= 0 and st[e - R - 1] == 1:
                            R += 1
                        ev.append((int(e), R))
                    t = np.array(ts, dtype="datetime64[s]")
                    ch = chunks_of(t, rw, st, [x for x in ev if x[1] > 0], datetime(1900, 1, 1), far)
                    s = score([probs(net, encode(kind, ch["res"], sim_site))], [ch], g["p_min"], g["k"])
                    s["abrupt_events_not_scored"] = sum(1 for x in ev if x[1] == 0)
                    sim.append({"set": nm, **s})
                run["sim"] = sim
                torch.save(net.state_dict(), a.out / f"{mname}_seed{seed}.pt")
            runs.append(run)
            t = run["test"]
            print(mname, seed, f"f1={f1:.3f} global={g}", {c: (round(t[c]["site_rule"]["clean"]["false_alerts_per_week"], 2),
                  t[c]["site_rule"]["full"]["warned"], t[c]["site_rule"]["slow"]["warned"]) for c in TEST_COMPS}, flush=True)
        res["methods"][mname] = runs

    # reference: the current live model (raw send-on-delta, default thresholds, its tuned rule, no cooldown)
    old, old_enc = load_sensor_model(BASE / "runs/run_sensor_snn_sod")
    rule = json.loads((BASE / "runs/run_sensor_snn_sod/alert_rule.json").read_text(encoding="utf-8"))
    ref = {}
    for c in TEST_COMPS:
        ref[c] = {}
        for m in ("clean", "full", "half", "slow"):
            chs = chunks(f"test_{m}", c)
            pp = [probs(old, torch.from_numpy(old_enc(np.stack([ch["raw"][r - W + 1:r + 1] for r in ch["end_row"]]))))
                  for ch in chs]
            ref[c][m] = score(pp, chs, rule["p_min"], rule["consecutive_windows"], 0)
    res["current_live_model"] = ref
    (a.out / "ew_adapt.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    report(res, a.out)


def report(res: dict, out: Path) -> None:
    def agg(runs, rule, part, key):
        v = [r["test"][c][rule][part][key] for r in runs for c in res["test_comps"]]
        v = [x for x in v if x is not None]
        return np.mean(v), np.std(v)

    lines = ["Rules: global = chosen on the training compartments' later weeks; site rule = re-chosen on each test "
             "site's baseline week; site guard = global, made stricter only if the baseline week is noisy.", "",
             f"Test: compartments {', '.join(res['test_comps'])}, from {res['split'][:10]} + 7-day baseline "
             f"(never trained on). Mean ± SD over seeds x compartments. Clean = real readings; "
             f"stress = added pattern (semi-synthetic). Warned = alert sent before onset.", "",
             "| method | rule | false alerts/week (clean) | warned, full | warned, half | warned, slow 12 h | lead, full |",
             "|---|---|---|---|---|---|---|"]
    ref = res["current_live_model"]
    m = lambda part, key: np.mean([ref[c][part][key] or 0 for c in res["test_comps"]])  # noqa: E731
    lines.append(f"| current live model (simulator-trained) | p>=0.9, 2 windows | {m('clean', 'false_alerts_per_week'):.1f} | "
                 f"{m('full', 'warned'):.0%} | {m('half', 'warned'):.0%} | {m('slow', 'warned'):.0%} | {m('full', 'mean_lead_min'):.0f} min |")
    for name, runs in res["methods"].items():
        for rule in ("global_rule_no_cooldown", "global_rule", "site_rule", "site_guard"):
            fa, fa_sd = agg(runs, rule, "clean", "false_alerts_per_week")
            lines.append(f"| {name} | {rule.replace('_', ' ')} | {fa:.2f} ± {fa_sd:.2f} | "
                         f"{agg(runs, rule, 'full', 'warned')[0]:.0%} | {agg(runs, rule, 'half', 'warned')[0]:.0%} | "
                         f"{agg(runs, rule, 'slow', 'warned')[0]:.0%} | {agg(runs, rule, 'full', 'mean_lead_min')[0]:.0f} min |")
    snn = res["methods"].get("snn_sod", [])
    if snn and "sim" in snn[0]:
        w = [np.mean([s["warned"] for s in r["sim"] if s["warned"] is not None]) for r in snn]
        fa = [np.mean([s["false_alerts_per_week"] for s in r["sim"]]) for r in snn]
        lines += ["", f"snn_sod on the 11 simulated weeks (global rule): warned {np.mean(w):.0%}, "
                      f"false alerts/week {np.mean(fa):.2f} (events on each week's first day have no 'yesterday' and are not scored)"]
    (out / "ew_adapt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
