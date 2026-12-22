"""Report figures from the result files in runs/ (no numbers typed in by hand).

Writes PNGs to docs/figures/. Each figure reads only JSON results already cited in
docs/requirements.md; missing optional runs are skipped.

Run: python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "docs/figures"
# validated default categorical slots (light surface), text inks, recessive grid
S1, S2, S3, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def load(p):
    p = BASE / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def style(ax, xlabel):
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def save(fig, name, note, ax=None):
    ax = ax or fig.axes[0]
    ax.annotate(note, xy=(0, 0), xycoords="axes fraction", xytext=(0, -46), textcoords="offset points",
                fontsize=8, color=INK2, ha="left", va="top", wrap=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def ew_table():
    """Mean over seeds x the 2 unseen compartments, global rule (as in requirements.md)."""
    rows = {}
    for path in ("runs/run_ew_adapt/ew_adapt.json", "runs/run_ew_adapt_mlp_sod/ew_adapt.json"):
        r = load(path)
        for m, runs in r["methods"].items():
            t = [run["test"][c]["global_rule"] for run in runs for c in run["test"]]
            rows[m] = {"fa": np.mean([x["clean"]["false_alerts_per_week"] for x in t]),
                       **{k: 100 * np.mean([x[k]["warned"] for x in t]) for k in ("full", "half", "slow")}}
    old = load("runs/run_ew_adapt/ew_adapt.json")["current_live_model"]
    rows["old"] = {"fa": np.mean([old[c]["clean"]["false_alerts_per_week"] for c in old]),
                   **{k: 100 * np.mean([old[c][k]["warned"] for c in old]) for k in ("full", "half", "slow")}}
    names = {"snn_sod": "Spiking network (live model)", "mlp_sod": "Standard network, same spike input",
             "mlp": "MLP, raw changes", "logreg": "Logistic regression, raw changes", "gru": "GRU, raw changes",
             "old": "Previous model (simulation-trained)"}
    order = ["snn_sod", "mlp_sod", "mlp", "logreg", "gru", "old"]
    return [(names[k], rows[k]) for k in order]


def fig_false_alerts(tab):
    fig, ax = plt.subplots(figsize=(7, 3.0))
    labels, vals = [n for n, _ in tab][::-1], [r["fa"] for _, r in tab][::-1]
    cols = [S1 if n.startswith("Spiking") else GRAY for n in labels]
    ax.barh(labels, vals, height=0.6, color=cols)
    ax.set_xscale("log")
    for y, v in enumerate(vals):
        ax.text(v * 1.08, y, f"{v:.2f}" if v < 10 else f"{v:.0f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0.1, 100)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    style(ax, "False alerts per week on healthy crops (log scale, lower is better)")
    ax.set_title("Early warning on real greenhouse sensors, 2 unseen compartments", loc="left", color=INK, fontsize=11)
    save(fig, "fig1_ew_false_alerts.png",
         "Mean of 3 training seeds x 2 compartments, alert rule chosen on validation data. "
         "Source: runs/run_ew_adapt/, runs/run_ew_adapt_mlp_sod/.")


def fig_warned(tab):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(tab))[::-1]
    h = 0.26
    for i, (k, lab, col) in enumerate((("full", "Full-size stress (2 h build-up)", S1),
                                       ("half", "Half-size stress", S2), ("slow", "Slow 12-h build-up", S3))):
        ax.barh(y + (1 - i) * (h + 0.02), [r[k] for _, r in tab], height=h, color=col, label=lab)
    ax.set_yticks(y, [n for n, _ in tab])
    ax.set_xlim(0, 100)
    style(ax, "Stress events warned before onset (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5)
    save(fig, "fig2_ew_warned.png",
         "Stress added on top of real readings (semi-synthetic); an event counts only if an alert was sent "
         "before onset. Same runs as Figure 1.")


def fig_photo_snn_vs_ann():
    ann, snn = load("runs/run_field_eval_rn18_tom/field_eval.json"), load("runs/run_field_eval_conv_p999_T256/field_eval.json")
    sets = [("tom2024", "TOM2024 field photos (n=234)"), ("plantdoc", "PlantDoc field photos (n=69)"),
            ("plantvillage", "PlantVillage lab photos (n=2,734)")]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    y = np.arange(len(sets))[::-1]
    for i, (d, lab, col) in enumerate(((ann, "Standard network (ResNet-18)", GRAY), (snn, "Spiking network, 256 steps", S1))):
        v = [100 * d["sets"][k]["accuracy"] for k, _ in sets]
        ax.barh(y + (0.5 - i) * 0.36, v, height=0.34, color=col, label=lab)
        for yy, vv in zip(y + (0.5 - i) * 0.36, v):
            ax.text(vv + 1, yy, f"{vv:.1f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [n for _, n in sets])
    ax.set_xlim(0, 105)
    style(ax, "Accuracy on held-out test photos (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5)
    save(fig, "fig3_photo_snn_vs_ann.png",
         "The spiking network is the same ResNet-18 converted to spikes. "
         "Source: runs/run_field_eval_rn18_tom/, runs/run_field_eval_conv_p999_T256/.")


def fig_robustness():
    base = load("runs/run_photo_robustness/photo_robustness.json")
    light = load("runs/run_photo_robustness_light/photo_robustness.json")
    series = [("Current photo model", base, S1)] + ([("Trained with wider lighting", light, S2)] if light else [])
    conds = list(base["sets"]["tom2024_test"])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, (sk, title) in zip(axes, (("tom2024_test", "TOM2024 (n=234)"), ("plantdoc_test", "PlantDoc (n=69)"))):
        y = np.arange(len(conds))[::-1]
        h = 0.8 / len(series)
        for i, (lab, d, col) in enumerate(series):
            ax.barh(y + (len(series) - 1) / 2 * h - i * h, [100 * d["sets"][sk][c]["accuracy"] for c in conds],
                    height=h * 0.9, color=col, label=lab)
        ax.set_yticks(y, conds)
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        style(ax, "Accuracy (%)")
    if len(series) > 1:
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8.5)
    save(fig, "fig4_photo_robustness.png",
         "Held-out field test photos degraded like poor phone photos; spiking network, 256 steps. "
         "Source: runs/run_photo_robustness*/.")


def fig_drought():
    r = load("runs/run_ew_drought/ew_drought.json")
    if not r:
        return
    rule = load("runs/run_ew_soil_rule/ew_soil_rule.json")
    names = list(r["scenarios"])
    series = [("Spiking early-warning model", S1,
               [100 * np.mean([x["warned"] for x in r["scenarios"][n].values()]) for n in names])]
    if rule:
        series.append((f"Soil-dryness rule (below {rule['chosen']['share']:.0%} of normal)", S2,
                       [100 * np.mean([rule["test"]["greenhouse"][c][n]["warned"] for c in rule["test"]["greenhouse"]]) for n in names]))
    fig, ax = plt.subplots(figsize=(7, 2.6 + 0.8 * (len(series) - 1)))
    h = 0.8 / len(series)
    y = np.arange(len(names))[::-1]
    for i, (label, color, v) in enumerate(series):
        yy = y + (len(series) - 1) * h / 2 - i * h
        ax.barh(yy, v, height=h - 0.04, color=color, label=label)
        for a, b in zip(yy, v):
            ax.text(b + 1, a, f"{b:.0f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"Soil dries {n}" for n in names])
    ax.set_xlim(0, 108)
    style(ax, "Droughts warned while the soil was drying (%)")
    if len(series) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, fontsize=8.5)
    save(fig, "fig5_drought.png",
         "Soil moisture alone lowered on real greenhouse readings (semi-synthetic). Mean of 2 unseen compartments. "
         "Source: runs/run_ew_drought/, runs/run_ew_soil_rule/.")


def main() -> None:
    tab = ew_table()
    fig_false_alerts(tab)
    fig_warned(tab)
    fig_photo_snn_vs_ann()
    fig_robustness()
    fig_drought()


if __name__ == "__main__":
    main()
