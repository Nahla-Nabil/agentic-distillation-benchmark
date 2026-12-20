"""Figures for the SCIBT 2027 paper (run from the repo root; needs huggingface_hub, pandas, matplotlib).

Fig. 1  effect of a distillation variant over same-pair SFT (chains 3+5, points, 95% CI from the crossed
        bootstrap in docs/final_stats_r8.py) against the reference model's own chains-3+5 success.
Fig. 2  success by chain length (1, 3, 5) per student, SFT vs Self-distilled vs Distilled.
Every number comes from NahlaNabil/adbench-run result files (same selection as docs/final_stats_r8.py).
"""
import json
import re
from pathlib import Path

import matplotlib
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = "NahlaNabil/adbench-run"
OUT = Path(__file__).parent
CACHE = Path.home() / "AppData/Local/Temp/bootall4k"
BLUE, PINK, GREEN, NAVY, INK, MUTED = "#2a78d6", "#e0569a", "#008300", "#184f95", "#0b0b0b", "#52514e"
# Shade ramps (dark -> light) per family, and a soft yellow for the "below SFT" region.
BLUES = ("#1c5bb0", "#3f87dd", "#7fb2ee")
PINKS = ("#c2185b", "#e0569a", "#f08cbd")
GREENS = ("#2e7d32", "#4f9f54", "#86c38a")
YELLOW = "#fff9dc"


def tint(hex_colour, f=0.45):
    """Mix a colour with white (f = share of white), for the lighter CI bars."""
    h = hex_colour.lstrip("#"); rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(c + (255 - c) * f):02x}" for c in rgb)

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "xtick.labelsize": 7.2, "axes.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "pdf.fonttype": 42})

# ---- Fig. 2 (paper): reference competence vs (variant - SFT). One point per condition, KD term in fp32
# where it exists (the nine variants of the Spearman test in docs/final_stats_r8.py). Values from
# docs/final_stats_r8.py, statistics of record (Holm family 41).
# (label, family colour, reference competence on chains 3+5, diff vs SFT, CI low, CI high, label dx, dy, ha)
POINTS = [
    ("Qwen3-4B, 14B teacher", BLUES[0], 93.3, 17.6, -0.8, 38.4, -2, 9, "right"),
    ("Qwen3-4B, self", BLUES[1], 73.3, 6.1, -12.5, 28.0, 3, -6, "left"),
    ("Qwen3-1.7B, self", BLUES[2], 41.3, 0.4, -9.8, 10.7, 3, -6, "left"),
    ("Granite-2B, own SFT", PINKS[0], 67.6, 7.6, -4.0, 19.6, -3, 14, "right"),
    ("Granite-2B, 8B teacher", PINKS[1], 36.0, -8.9, -24.4, 6.2, 3, -7, "left"),
    ("Granite-2B, self", PINKS[2], 6.7, -53.3, -73.3, -31.6, 3, 0, "left"),
    ("OLMo-2-7B, own SFT", GREENS[0], 29.3, 4.9, -1.3, 12.0, -3, 12, "right"),
    ("OLMo-2-7B, 13B teacher", GREENS[1], 0.0, -18.2, -34.7, -3.1, 3, 10, "left"),
    ("OLMo-2-7B, self", GREENS[2], 0.0, -29.3, -44.4, -15.1, 3, -14, "left"),
]


def fig1():
    """Dot plot: one row per variant, ordered by the reference model's own success (in brackets)."""
    rows = sorted(POINTS, key=lambda r: -r[2])
    fig, ax = plt.subplots(figsize=(3.15, 1.92))
    ys = list(range(len(rows)))[::-1]
    ax.axvspan(-78, 0, color=YELLOW, zorder=0, lw=0)
    ax.text(-76, len(rows) - 0.55, "below SFT", fontsize=7, color="#9a7b00", va="center")
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for y, (label, c, x, d, lo, hi, *_rest) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=tint(c), lw=2.6, solid_capstyle="round", zorder=2)
        ax.plot([d], [y], "o", ms=6, color=c, mec="white", mew=0.7, zorder=3)
    names = [f"{r[0].replace(chr(10), ' ')} [{max(r[2], 0):.0f}%]" for r in rows]
    ax.set_yticks(ys, names, fontsize=7.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-78, 50)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("Distillation $-$ SFT (points)", fontsize=8)
    ax.grid(axis="x", color="#e6e5e1", lw=0.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig_competence.pdf", bbox_inches="tight", pad_inches=0.03,
                metadata={"Creator": None, "Producer": None})


# ---- Fig. 3 (paper): KD term in fp16 vs fp32, mean over the same seeds, with same-seed SFT ----
# (label, colour, fp16 mean, fp32 mean, SFT mean on the same seeds)
PREC = [
    ("Qwen3-4B, 14B teacher", BLUES[0], 93.3, 84.3, 66.7),
    ("Qwen3-4B, self", BLUES[1], 83.2, 72.8, 66.7),
    ("OLMo-2-7B, own SFT", GREENS[0], 8.0, 34.2, 29.3),
    ("OLMo-2-7B, self", GREENS[1], 4.0, 0.0, 29.3),
]


def fig_precision():
    fig, ax = plt.subplots(figsize=(3.15, 1.45))
    ys = list(range(len(PREC)))[::-1]
    for y, (label, c, a, b, sft) in zip(ys, PREC):
        ax.axhspan(y - 0.42, y + 0.42, xmin=0, xmax=1, color=YELLOW if y % 2 else "#fffdf2", lw=0, zorder=0)
        ax.plot([sft], [y], marker="|", ms=11, mew=1.6, color=MUTED, zorder=2)
        ax.annotate("", xy=(b, y), xytext=(a, y),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.3, mutation_scale=8, shrinkA=4, shrinkB=4))
        ax.scatter([a], [y], s=34, color=c, zorder=3)
        ax.scatter([b], [y], s=34, facecolor="white", edgecolor=c, linewidth=1.4, zorder=3)
    ax.set_yticks(ys, [r[0] for r in PREC], fontsize=7.2)
    ax.set_xlim(-3, 100)
    ax.set_ylim(-0.7, len(PREC) - 0.3)
    ax.set_xlabel("Success on chains 3+5 (%)")
    ax.grid(axis="x", color="#e6e5e1", lw=0.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=MUTED, label="fp16"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="fp32"),
         Line2D([], [], marker="|", ls="", color=MUTED, ms=9, mew=1.6, label="SFT")]
    ax.legend(handles=h, loc="lower center", fontsize=7, frameon=False, handletextpad=0.3, ncol=3,
              bbox_to_anchor=(0.5, 0.98), columnspacing=1.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig_precision.pdf", bbox_inches="tight", pad_inches=0.03,
                metadata={"Creator": None, "Producer": None})


# ---- Fig. 2: success by chain length, computed from the result files ----
def seed_of(f):
    return int(re.search(r"v2-seed(\d+)/", f)[1])


def load():
    files = [f for f in HfApi().list_repo_files(REPO) if f.endswith(".json") and "/stages/" in f
             and re.search(r"v2-seed[0-9]+/", f)]
    rows = []

    def add(f, student, cond):
        for r in json.load(open(hf_hub_download(REPO, f, local_dir=CACHE), encoding="utf-8")):
            if r["task_set"] in ("unseen_tools", "unseen_tools_ctx4096"):
                rows.append(dict(student=student, cond=cond, seed=seed_of(f),
                                 chain=r["chain_length"], success=r["success"]))
    for f in files:
        n = f.rsplit("/", 1)[1][:-5]
        m = re.fullmatch(r"primary4k_eval_(sft_only|self_distill|distilled)", n) or \
            re.fullmatch(r"sweep_main_baseline_(sft_only|self_distill)", n)
        if m:
            add(f, "Qwen3-4B", m[1])
        m = re.fullmatch(r"pair2t_(sft_only|self_distill_small|distilled_8b)", n)
        if m:
            add(f, "Qwen3-1.7B", m[1])
        m = re.fullmatch(r"pair5_(sft_only|self_distill_granite_fp32|distilled_granite_fp32)", n)
        if m:
            add(f, "Granite-2B", m[1])
        m = re.fullmatch(r"pair4_(sft_only|self_distill_olmo7|distilled_olmo7)", n)
        if m:
            add(f, "OLMo-2-7B", m[1])
    d = pd.DataFrame(rows)
    d["cond"] = d.cond.map(lambda c: "SFT" if c == "sft_only" else ("Self-distilled" if "self" in c else "Distilled"))
    return d


def fig2(d):
    students = ["Qwen3-4B", "Qwen3-1.7B", "Granite-2B", "OLMo-2-7B"]
    style = {"SFT": (NAVY, "o", "-"), "Self-distilled": (PINK, "s", "-"), "Distilled": (GREEN, "^", "-")}
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.55), sharey=True)
    tab = d.groupby(["student", "cond", "seed", "chain"]).success.mean().groupby(["student", "cond", "chain"]).mean() * 100
    for ax, s in zip(axes, students):
        for cond, (c, mk, ls) in style.items():
            if (s, cond) not in tab.index.droplevel(2):
                continue
            y = tab.loc[(s, cond)]
            ax.plot(y.index, y.values, color=c, marker=mk, ms=3.5, lw=1.2, ls=ls, label=cond)
        ax.set_title(s, fontsize=7.5, color=INK)
        ax.set_xticks([1, 3, 5])
        ax.set_xlabel("Chain length")
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color="#e6e5e1", lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Success (%)")
    axes[0].legend(fontsize=6, frameon=False, loc="lower left", handlelength=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "fig_chains.pdf")
    tab.round(1).to_csv(OUT / "fig_chains_values.csv")
    print(tab.round(1).unstack("chain").to_string())


if __name__ == "__main__":
    fig1()
    fig_precision()
    fig2(load())
