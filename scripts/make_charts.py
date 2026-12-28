"""Draw the three DEVELOPMENT_LOG figures from results/*.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml_project.data import ROOT  # noqa: E402

R = ROOT / "results"
BLUE, ORANGE, PALE, INK, SOFT, GRID = "#257de0", "#f47230", "#9dc8f7", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})


def titles(ax, title, sub):
    ax.set_title(title + "\n", loc="left", fontsize=12.5, fontweight="bold", pad=10)
    ax.text(0, 1.03, sub, transform=ax.transAxes, color=SOFT, fontsize=9.5)


def finish(fig, name):
    fig.savefig(R / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def ladder():
    d = json.loads((R / "ladder.json").read_text())
    names = [n for n in ("RF", "CNN", "CNN + pitch", "CNN + noise", "CNN + mic", "CNN + mask",
                         "CNN + all", "AST", "AST + all") if n in d]
    old = json.loads((R / "deployment.json").read_text())["Student, ONNX INT8"]["sources"]
    new = json.loads((R / "small_model.json").read_text())["models"]["distilled INT8"]["sources"]
    for n, src in (("Small model, old", old), ("Small model, new", new)):
        d[n] = {"sources": src, "summary": {"pd1": [sum(v["pd1"] for v in src.values()) / len(src)]}}
        names.append(n)
    fig, ax = plt.subplots(figsize=(8, 0.46 * len(names) + 1.2))
    for i, n in enumerate(reversed(names)):
        ax.scatter([s["pd1"] for s in d[n]["sources"].values()], [i] * len(d[n]["sources"]),
                   s=26, color=PALE, edgecolor="white", linewidth=1, zorder=2)
        m = d[n]["summary"]["pd1"][0]
        ax.scatter([m], [i], s=95, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(1.04, i, f"{m:.0%}", va="center", fontweight="bold")
    ax.set_yticks(range(len(names)), list(reversed(names)))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    titles(ax, "Share of unfamiliar drones caught at 1% false alarms",
           "Large dot: average (also at right). Small dots: the ten held-out drone sources")
    finish(fig, "model_ladder.png")


def fools(top=15, min_recordings=5):
    d = json.loads((R / "false_alarms_v2.json").read_text())["by_type"]
    d = [r for r in d if r["recordings"] >= min_recordings][:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(d) + 1.2))
    ax.barh(range(len(d)), [r["rate"] for r in d], height=0.62, color=BLUE)
    for i, r in enumerate(d):
        ax.text(r["rate"] + 0.004, i, f"{r['rate']:.0%}", va="center", fontsize=9)
    ax.set_yticks(range(len(d)), [r["category"].replace("_", " ").replace("/", " / ") for r in d])
    ax.xaxis.set_visible(False)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    titles(ax, "What fools the detector",
           "New small model: share of one-second windows wrongly flagged, threshold aimed at 1%")
    finish(fig, "what_fools_it.png")


def distance():
    new, old = (json.loads((R / f).read_text()) for f in ("range_v2.json", "range.json"))
    d = {"old": old["INT8 student"], "new": new["INT8 student"], "flights": new["AST teacher"]["flights"]}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for name, label, color, pale, dx in (("new", "New small model", BLUE, PALE, -0.06),
                                         ("old", "Old small model", ORANGE, "#fbc7ab", 0.06)):
        b = d[name]["bins"]
        x, p = [i + dx for i in range(len(b))], [q["pd"] for q in b]
        ax.errorbar(x, p, yerr=[[max(0, q["pd"] - q["lo"]) for q in b], [max(0, q["hi"] - q["pd"]) for q in b]],
                    fmt="none", ecolor=pale, elinewidth=4, zorder=2)
        ax.plot(x, p, color=color, linewidth=2, marker="o", markersize=9, markeredgecolor="white",
                markeredgewidth=2, zorder=3, label=label)
        ax.text(x[0] - 0.12, p[0], f"{p[0]:.0%}", ha="right", va="center", fontsize=9.5)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xticks(range(len(b)), [q["range"] for q in b])
    ax.set_xlim(-0.6, len(b) - 0.6)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Estimated distance from the microphone", color=SOFT)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    titles(ax, "Share of seconds detected, by distance",
           f"{d['flights']} real flyovers of 4 drones never trained on; bars: 95% interval over flights")
    finish(fig, "range_curve.png")


if __name__ == "__main__":
    ladder()
    fools()
    distance()
