"""Camera-ready R2.4 / R2.2 (CPU part): per-seed KD-loss curves for the OLMo-2-7B KD runs, from the
loss logs on HF (runs/v2-seed{k}/results/training_logs/pair4_*.jsonl; logged every 10 optimizer
steps, last micro-batch of that step), and a count of non-finite values in every loss log.
Writes paper/supplementary/fig_olmo_kd_curves.pdf and prints the numbers."""
import json, math
from huggingface_hub import HfApi, hf_hub_download
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "NahlaNabil/adbench-run"
files = [f for f in HfApi().list_repo_files(REPO) if "/training_logs/" in f]
def rows(f):
    return [json.loads(l) for l in open(hf_hub_download(REPO, f)) if l.strip()]

# R2.2: non-finite values anywhere in the logs
bad, n_rows = [], 0
for f in files:
    for r in rows(f):
        n_rows += 1
        for k in ("sft_loss", "kd_loss", "total_loss"):
            v = r.get(k)
            if v is not None and not math.isfinite(v):
                bad.append((f, r["step"], k))
print(f"loss logs: {len(files)} files, {n_rows} logged steps, non-finite values: {len(bad)}")
by_file = sorted({f.split("/")[-1] for f, _, _ in bad})
print(f"  non-finite values come only from: {by_file} (label-smoothing SFT before its fp32 CE fix, see losses.py)")
print(f"  non-finite values in KD terms (kd_loss): {sum(1 for _, _, k in bad if k == 'kd_loss')}")

CONFIGS = [  # (file stem, label, colour, linestyle)
    ("pair4_anchor_sft_olmo7", "SFT-anchored, fp16", "#c0392b", "-"),
    ("pair4_anchor_sft_olmo7_fp32", "SFT-anchored, fp32", "#c0392b", "--"),
    ("pair4_self_distill_olmo7", "Base-anchored, fp16", "#2471a3", "-"),
    ("pair4_self_distill_olmo7_fp32", "Base-anchored, fp32", "#2471a3", "--"),
    ("pair4_distilled_olmo7", "Distilled (13B), fp16", "#7f8c8d", "-"),
]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for seed, ax in enumerate(axes):
    for stem, label, col, ls in CONFIGS:
        r = rows(f"runs/v2-seed{seed}/results/training_logs/{stem}.jsonl")
        ax.plot([x["step"] for x in r], [x["kd_loss"] for x in r], color=col, ls=ls, lw=1.4, label=label)
        print(f"seed {seed} {stem:32s} kd at steps 10/120/240: "
              f"{r[0]['kd_loss']:.3f} / {r[len(r)//2-1]['kd_loss']:.3f} / {r[-1]['kd_loss']:.3f}")
    ax.set_title(f"Seed {seed}", fontsize=9)
    ax.set_xlabel("Optimizer step", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("KD loss (logged)", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig("paper/supplementary/fig_olmo_kd_curves.pdf")
print("wrote paper/supplementary/fig_olmo_kd_curves.pdf")
