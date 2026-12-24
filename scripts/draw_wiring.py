"""Draw the hardware setup diagrams for docs/hardware-setup-no-co2.md.

  docs/figures/wiring_node_no_co2.png   one sensor node: ESP32 + DHT22 + soil sensor on a breadboard
  docs/figures/setup_overview.png       the whole setup: two zones, laptop, phone

Schematic, not to scale: on the real ESP32 the pins sit on both long sides; find them by the
labels printed next to them.

Run: python scripts/draw_wiring.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs/figures"
RED, BLACK, YELLOW, GREEN, GREY = "#d62728", "#222222", "#e0a800", "#1f9e46", "#9a9a9a"
INK, INK2 = "#191919", "#555555"


def box(ax, x, y, w, h, color, label, sub="", text_color="white", fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=color, edgecolor="none", zorder=2))
    ax.text(x + w / 2, y + h - 0.35, label, ha="center", va="top", fontsize=fs, color=text_color,
            fontweight="bold", zorder=3)
    if sub:
        ax.text(x + w / 2, y + h - 0.85, sub, ha="center", va="top", fontsize=9.5, color=text_color, zorder=3)


def wire(ax, pts, color, dashed=False):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=3.2, solid_capstyle="round", solid_joinstyle="round",
            ls=(0, (4, 3)) if dashed else "-", zorder=4)


def dot(ax, x, y, color):
    ax.plot([x], [y], "o", ms=9, color=color, markeredgecolor="white", markeredgewidth=1.5, zorder=6)


def pin(ax, x, y, label, side, color=INK):
    ax.add_patch(Rectangle((x - 0.09, y - 0.09), 0.18, 0.18, facecolor="#e8c15a", edgecolor="#8a6d1d", zorder=5))
    ha, dx = ("right", -0.2) if side == "left" else ("left", 0.2) if side == "right" else ("center", 0)
    dy = -0.28 if side == "below" else 0.3 if side == "above" else 0
    ax.text(x + dx, y + dy, label, ha=ha, va="center", fontsize=10.5, color=color, fontweight="bold", zorder=6)


def node_diagram() -> None:
    fig, ax = plt.subplots(figsize=(17, 10.5))
    ax.set_xlim(0, 18)
    ax.set_ylim(-0.6, 10.6)
    ax.axis("off")
    ax.text(0.2, 10.5, "One sensor node (build it twice: Zone 1 and Zone 2), without the CO\u2082 sensor for now",
            fontsize=16, fontweight="bold", color=INK, va="top")

    # ESP32: pins drawn on one side for clarity; on the board they are on both long sides
    box(ax, 0.4, 2.3, 3.4, 6.1, "#1d3b6e", "ESP32 DevKit", "stays on the table")
    for name, y in (("3V3", 6.55), ("GND", 5.95), ("D4 / GPIO4", 4.1), ("D34 / GPIO34", 3.0)):
        pin(ax, 3.8, y, name, "left", "white")
    ax.add_patch(Rectangle((1.65, 1.95), 0.9, 0.4, facecolor="#bbbbbb", edgecolor="none", zorder=3))
    wire(ax, [(2.1, 1.95), (2.1, 0.7)], "#444444")
    ax.text(2.3, 1.35, "USB data cable", fontsize=9.5, color=INK2, va="center")
    box(ax, 0.6, -0.4, 3.0, 1.1, "#555555", "LAPTOP", fs=12)

    # breadboard: one rail pair and two 5-hole rows
    ax.add_patch(FancyBboxPatch((5.0, 2.1), 12.3, 4.9, boxstyle="round,pad=0.02,rounding_size=0.2",
                                facecolor="#f1efe8", edgecolor="#c9c5b8", zorder=1))
    ax.text(5.3, 2.4, "BREADBOARD", fontsize=11, color=INK2, fontweight="bold", va="center")
    for y, c, lab in ((6.55, RED, "+ rail (3.3 V)"), (5.95, "#2b5fd9", "\u2212 rail (GND)")):
        ax.add_patch(Rectangle((5.4, y - 0.11), 11.6, 0.22, facecolor=c, alpha=0.22, edgecolor=c, zorder=2))
        ax.text(6.9, y, lab, ha="center", va="center", fontsize=10, color=c, fontweight="bold", zorder=3,
                bbox=dict(facecolor="#f1efe8", edgecolor="none", pad=1))
    for x, y0, lab in ((9.8, 3.9, "row A"), (14.6, 2.8, "row B")):
        ax.add_patch(Rectangle((x - 0.17, y0), 0.34, 1.35, facecolor="#d9d4c3", edgecolor="#a8a28d", zorder=2))
        ax.text(x + 0.35, y0 + 0.7, lab + "\n(5 joined holes)", fontsize=9, color=INK2, va="center")

    # both sensors above the board
    for x, col, name, sub, pins in ((9.8, "#3a7d44", "DHT22", "air temperature + humidity", ("+", "OUT", "\u2212")),
                                    (14.6, "#6b4f2a", "Soil sensor v1.2", "probe goes into the pot",
                                     ("VCC", "AOUT", "GND"))):
        box(ax, x - 1.7, 7.8, 3.4, 1.9, col, name, sub, fs=12)
        for lab, dx in zip(pins, (-1.0, 0.0, 1.0)):
            pin(ax, x + dx, 7.8, lab, "above", "white")

    for y, c in ((6.55, RED), (5.95, BLACK)):                    # ESP32 power to the rails
        wire(ax, [(3.8, y), (5.6, y)], c)
        dot(ax, 5.6, y, c)
    for x, c, row_y, pin_y in ((9.8, YELLOW, 4.95, 4.1), (14.6, GREEN, 3.85, 3.0)):
        wire(ax, [(x - 1, 7.8), (x - 1, 6.55)], RED)
        dot(ax, x - 1, 6.55, RED)
        wire(ax, [(x + 1, 7.8), (x + 1, 5.95)], BLACK)
        dot(ax, x + 1, 5.95, BLACK)
        wire(ax, [(x, 7.8), (x, row_y)], c)
        dot(ax, x, row_y, c)
        wire(ax, [(3.8, pin_y), (x, pin_y)], c)
        dot(ax, x, pin_y, c)

    for i, (c, lab) in enumerate(((RED, "3.3 V power"), (BLACK, "GND (ground)"),
                                  (YELLOW, "DHT22 signal \u2192 D4"), (GREEN, "soil signal \u2192 D34"))):
        y = 1.5 - i * 0.5
        ax.plot([5.3, 5.85], [y, y], color=c, lw=3.2)
        ax.text(6.0, y, lab, va="center", fontsize=10, color=INK)
    ax.text(9.6, 1.7, "\u25cf  = the wire's end plugs in here. Wires that only cross are NOT connected.\n"
            "10 male-to-female jumpers: female end on the ESP32 or sensor pin,\n"
            "male end in the breadboard.\n"
            "Schematic, not to scale: find each ESP32 pin by the label printed next to it.",
            fontsize=9.5, color=INK2, va="top", linespacing=1.6)
    fig.savefig(OUT / "wiring_node_no_co2.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overview_diagram() -> None:
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.text(0.2, 6.8, "The whole setup", fontsize=16, fontweight="bold", color=INK, va="top")
    for i, (zone, note) in enumerate((("ZONE 1", "watered daily (control)"),
                                      ("ZONE 2", "drought test later"))):
        y = 3.7 - i * 3.0
        ax.add_patch(FancyBboxPatch((0.5, y), 2.2, 2.1, boxstyle="round,pad=0.02,rounding_size=0.2",
                                    facecolor="#7a5a32", edgecolor="none"))
        ax.text(1.6, y + 1.8, f"{zone} pot", ha="center", va="top", color="white", fontsize=12, fontweight="bold")
        ax.text(1.6, y + 1.3, "tomato plant", ha="center", va="top", color="white", fontsize=10)
        ax.text(1.6, y + 0.35, note, ha="center", va="center", color="white", fontsize=8.5)
        box(ax, 3.6, y + 0.15, 3.0, 1.8, "#1d3b6e", f"Node {i + 1}", f"ESP32 + DHT22 + soil\nZONE_ID \"{zone.replace(' ', '_')}\"")
        wire(ax, [(2.7, y + 0.9), (3.6, y + 0.9)], GREEN)
        ax.text(3.15, y + 0.65, "soil probe\nin the pot", ha="center", va="top", fontsize=8.5, color=INK2)
        laptop_y = 4.1 - i * 1.2                                  # two separate cables, two ports
        wire(ax, [(6.6, y + 1.05), (7.8, y + 1.05), (7.8, laptop_y), (8.6, laptop_y)], "#444444")
        ax.text(7.95, 5.0 - i * 3.0, f"USB cable {i + 1}\n(own COM port)", ha="left", va="center", fontsize=9, color=INK2)
    box(ax, 8.6, 2.3, 3.2, 2.4, "#555555", "LAPTOP", "neurocrop_live.py --no-co2\nruns all the AI, offline\nWi-Fi hotspot on")
    wire(ax, [(11.8, 3.5), (13.0, 3.5)], "#2b5fd9", dashed=True)
    ax.text(12.4, 3.7, "Wi-Fi hotspot\n(no internet)", ha="center", va="bottom", fontsize=9, color="#2b5fd9")
    box(ax, 13.0, 2.4, 2.6, 2.2, "#3a7d44", "PHONE", "opens the alerts page;\ntakes leaf photos")
    ax.text(8.0, 0.2, "Keep both pots side by side, same sun and shade. Keep the nodes dry and out of direct sun.",
            ha="center", fontsize=10, color=INK2)
    fig.savefig(OUT / "setup_overview.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    node_diagram()
    overview_diagram()
    print("wrote", OUT / "wiring_node_no_co2.png", "and", OUT / "setup_overview.png")
