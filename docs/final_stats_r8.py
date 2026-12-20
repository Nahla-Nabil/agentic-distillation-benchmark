"""Round 8 statistics (2026-10-05; extends final_stats_r7.py with fp32 and Granite): every reported contrast, crossed seeds x templates bootstrap
(20,000 resamples, p floored at 1/n), Holm over one family. Main pair: SFT and Self-distilled seeds 0-9
(0-4 primary4k_eval_*, 5-9 sweep_main_baseline_*), Distilled seeds 0-4. Second pair = pair2t_ (thinking off).
OLMo-7B = pair4_. Contrasts against single-seed conditions are excluded (Methods F)."""
import json, os, re
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download
T = "C:/Users/nahla/AppData/Local/Temp/"; DEST = T + "bootall4k"; REPO = "NahlaNabil/adbench-run"
api = HfApi(); files = [f for f in api.list_repo_files(REPO) if f.endswith(".json") and "/stages/" in f and re.search(r"v2-seed[0-9]+/", f)]
def get(f): return json.load(open(hf_hub_download(REPO, f, local_dir=DEST), encoding="utf-8"))
def seed_of(f): return int(re.search(r"v2-seed(\d+)/", f)[1])
rows = []
def add(f, group, ts_map=None):
    for r in get(f):
        ts = r["task_set"]
        pool = "ext" if ts == "unseen_tools_ext" else ("prim" if ts in ("unseen_tools", "unseen_tools_ctx4096") else None)
        if pool: rows.append(dict(task_id=r["task_id"], chain_length=r["chain_length"], success=r["success"],
                                  seed=seed_of(f), group=group, pool=pool))
for f in files:
    n = f.rsplit("/", 1)[1][:-5]; s = seed_of(f)
    m = re.fullmatch(r"primary4k_eval_(\w+)", n)
    if m and m[1] in ("sft_only", "self_distill", "distilled", "sft_early"): add(f, "main:" + m[1])
    m = re.fullmatch(r"ext_eval_(\w+)", n)
    if m and m[1] in ("sft_only", "self_distill", "distilled") and s <= 4: add(f, "main:" + m[1])
    m = re.fullmatch(r"sweep_main_baseline_(sft_only|self_distill)", n)
    if m: add(f, "main:" + m[1])
    m = re.fullmatch(r"sweep_main_(lower_lr|lower_lr_1ep|sft_heavy|sft_vheavy|kd_heavy|baseline@n20|baseline@n40)_(sft_only|self_distill)", n)
    if m: add(f, f"sweep:{m[1]}:{m[2]}")
    m = re.fullmatch(r"pair2t_(\w+)", n)
    if m: add(f, "weak:" + m[1])
    m = re.fullmatch(r"pair4_(\w+)", n)
    if m: add(f, "olmo7:" + m[1])
    m = re.fullmatch(r"pair5_(\w+)", n)
    if m: add(f, "granite:" + m[1])
    m = re.fullmatch(r"sweep_main_kd_fp32_(distilled|self_distill)", n)
    if m: add(f, "fp32:" + m[1])
df = pd.DataFrame(rows)
df["template"] = df.task_id.str.rsplit("-", n=1).str[0] + np.where(df.pool.eq("ext"), "|ext", "")
long = df[df.chain_length.isin([3, 5])]
print("seeds per group (primary):", long[long.pool == "prim"].groupby("group").seed.nunique().to_dict())
print("\nchains 3+5 means, primary (%):")
pm = long[long.pool == "prim"].groupby(["group", "seed"]).success.mean().groupby("group").agg(["mean", "std", "count"]) * [100, 100, 1]
print(pm.round(1).to_string())

def boot(a, b, pool="prim", n=20000, seed=0):
    d = long[long.group.isin([a, b])]
    d = d if pool == "both" else d[d.pool == pool]
    piv = d.groupby(["template", "seed", "group"]).success.mean().unstack("group")
    if a not in piv or b not in piv: return None
    m = (piv[a] - piv[b]).dropna().unstack("seed")
    if m.shape[1] < 3: return None   # Round 8: contrasts need >= 3 shared seeds (2-seed results are descriptive)
    M = m.values; nt, ns = M.shape; rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        out[i] = np.nanmean(M[np.ix_(rng.integers(0, nt, nt), rng.integers(0, ns, ns))])
    lo, hi = np.percentile(out, [2.5, 97.5]) * 100; up = np.percentile(out, 95) * 100
    p = max(2 * min((out <= 0).mean(), (out >= 0).mean()), 1 / n)
    return np.nanmean(M) * 100, lo, hi, p, ns, up

C = [
 ("Main: Distilled - SFT", "main:distilled", "main:sft_only", "prim"),
 ("Main: Self - SFT (10 seeds)", "main:self_distill", "main:sft_only", "prim"),
 ("Main: Distilled - Self", "main:distilled", "main:self_distill", "prim"),
 ("Main pooled: Self - SFT (10 seeds)", "main:self_distill", "main:sft_only", "both"),
 ("Main pooled: Distilled - Self", "main:distilled", "main:self_distill", "both"),
 ("Main: Distilled - SFT lr5e-5", "main:distilled", "sweep:lower_lr:sft_only", "prim"),
 ("Main: Distilled - SFT lr5e-5 1ep", "main:distilled", "sweep:lower_lr_1ep:sft_only", "prim"),
 ("Main: Self - SFT lr5e-5", "main:self_distill", "sweep:lower_lr:sft_only", "prim"),
 ("Main: SFT lr5e-5 - SFT", "sweep:lower_lr:sft_only", "main:sft_only", "prim"),
 ("Main: SFT 1ep - SFT", "main:sft_early", "main:sft_only", "prim"),
 ("Dial: 0.2 - 0.5", "sweep:sft_heavy:self_distill", "main:self_distill", "prim"),
 ("Dial: 0.8 - 0.5", "sweep:kd_heavy:self_distill", "main:self_distill", "prim"),
 ("Dial: 0.05 - 0.5", "sweep:sft_vheavy:self_distill", "main:self_distill", "prim"),
 ("Dial: 0.05 - SFT", "sweep:sft_vheavy:self_distill", "main:sft_only", "prim"),
 ("Data n20: Self - SFT", "sweep:baseline@n20:self_distill", "sweep:baseline@n20:sft_only", "prim"),
 ("Data n40: Self - SFT", "sweep:baseline@n40:self_distill", "sweep:baseline@n40:sft_only", "prim"),
 ("Data SFT: n20 - n80", "sweep:baseline@n20:sft_only", "main:sft_only", "prim"),
 ("Data SFT: n40 - n80", "sweep:baseline@n40:sft_only", "main:sft_only", "prim"),
 ("Data Self: n20 - n80", "sweep:baseline@n20:self_distill", "main:self_distill", "prim"),
 ("Data Self: n40 - n80", "sweep:baseline@n40:self_distill", "main:self_distill", "prim"),
 ("Weak 1.7B: Self - SFT", "weak:self_distill_small", "weak:sft_only", "prim"),
 ("Weak 1.7B: Distilled-8B - SFT", "weak:distilled_8b", "weak:sft_only", "prim"),
 ("Weak 1.7B: Distilled-8B - Self", "weak:distilled_8b", "weak:self_distill_small", "prim"),
 ("OLMo-7B: Self - SFT", "olmo7:self_distill_olmo7", "olmo7:sft_only", "prim"),
 ("OLMo-7B: Distilled - SFT", "olmo7:distilled_olmo7", "olmo7:sft_only", "prim"),
 ("OLMo-7B: Distilled - Self", "olmo7:distilled_olmo7", "olmo7:self_distill_olmo7", "prim"),
 ("OLMo-7B: SFT-anchored - SFT", "olmo7:anchor_sft_olmo7", "olmo7:sft_only", "prim"),
 ("OLMo-7B: SFT-anchored - base-anchored", "olmo7:anchor_sft_olmo7", "olmo7:self_distill_olmo7", "prim"),
 ("OLMo-7B: SFT-anchored fp32 - SFT", "olmo7:anchor_sft_olmo7_fp32", "olmo7:sft_only", "prim"),
 ("OLMo-7B: SFT-anchored fp32 - fp16", "olmo7:anchor_sft_olmo7_fp32", "olmo7:anchor_sft_olmo7", "prim"),
 ("OLMo-7B: base-anchored fp32 - SFT", "olmo7:self_distill_olmo7_fp32", "olmo7:sft_only", "prim"),
 ("Granite: Self fp32 - SFT", "granite:self_distill_granite_fp32", "granite:sft_only", "prim"),
 ("Granite: Distilled fp32 - SFT", "granite:distilled_granite_fp32", "granite:sft_only", "prim"),
 ("Granite: Distilled fp32 - Self fp32", "granite:distilled_granite_fp32", "granite:self_distill_granite_fp32", "prim"),
 ("Granite: SFT-anchored fp32 - SFT", "granite:anchor_sft_granite_fp32", "granite:sft_only", "prim"),
 ("Granite: SFT-anchored fp32 - Self fp32", "granite:anchor_sft_granite_fp32", "granite:self_distill_granite_fp32", "prim"),
 ("Main fp32: Distilled - SFT", "fp32:distilled", "main:sft_only", "prim"),
 ("Main fp32: Self - SFT", "fp32:self_distill", "main:sft_only", "prim"),
 ("Main fp32 pooled: Distilled - SFT", "fp32:distilled", "main:sft_only", "both"),
 ("Main fp32: Distilled - SFT lr5e-5", "fp32:distilled", "sweep:lower_lr:sft_only", "prim"),
 ("OLMo-7B: SFT-anchored fp32 - base-anchored fp32", "olmo7:anchor_sft_olmo7_fp32", "olmo7:self_distill_olmo7_fp32", "prim"),
 ("Main fp32: Distilled fp32 - fp16", "fp32:distilled", "main:distilled", "prim"),
 ("Main fp32: Self fp32 - fp16", "fp32:self_distill", "main:self_distill", "prim"),
 ("OLMo-7B: SFT 6ep - SFT", "olmo7:sft_6ep", "olmo7:sft_only", "prim"),
 ("OLMo-7B: SFT-anchored fp32 - SFT 6ep", "olmo7:anchor_sft_olmo7_fp32", "olmo7:sft_6ep", "prim"),
 ("Granite: SFT 6ep - SFT", "granite:sft_6ep", "granite:sft_only", "prim"),
 ("Granite: SFT-anchored fp32 - SFT 6ep", "granite:anchor_sft_granite_fp32", "granite:sft_6ep", "prim"),
]
res = []
for name, a, b, pool in C:
    r = boot(a, b, pool)
    if r is None: print("SKIP", name); continue
    res.append((name, *r))
m = len(res); order = sorted(range(m), key=lambda k: res[k][4]); adj = [0]*m; run = 0
for rank, k in enumerate(order):
    run = max(run, min(1, (m - rank) * res[k][4])); adj[k] = run
print(f"\nHolm family m = {m}")
print(f"{'contrast':40s} {'diff':>6s} {'95% CI':>16s} {'p':>7s} {'p_holm':>7s} seeds  one-sided95up")
for k, (name, d, lo, hi, p, ns, up) in enumerate(res):
    print(f"{name:40s} {d:+6.1f} [{lo:+6.1f},{hi:+6.1f}] {p:7.4f} {adj[k]:7.4f} {ns:4d}   {up:+5.1f} {'*' if adj[k] < .05 else ''}")


# Across-variant association (descriptive): reference competence vs (variant - SFT), one precision per
# condition (fp32 where it exists). Spearman rho with an exact permutation p-value.
import itertools
pts = [(93.3, 17.6), (73.3, 6.1), (41.3, 0.4), (36.0, -8.9), (6.7, -53.3), (0.0, -29.3), (0.0, -18.2),
       (29.3, 4.9), (67.6, 7.6)]
from scipy.stats import spearmanr
x = [a for a, _ in pts]; y = [b for _, b in pts]
rho = spearmanr(x, y).statistic
perm = [spearmanr(x, list(q)).statistic for q in itertools.permutations(y)]
pval = sum(abs(r) >= abs(rho) - 1e-12 for r in perm) / len(perm)
print(f"Spearman rho (competence vs variant - SFT, n={len(pts)}): {rho:.3f}, exact permutation p = {pval:.4f}")
