"""Robustness statistics (CPU only, existing results): uncertainty of the competence association
(bootstrap over students, omitting each family or student), paired interaction of the Qwen3-4B precision
effects, fp16 vs fp32 on the primary and extended sets, and template-level sensitivity of the crossed
bootstrap. Data loading and the crossed bootstrap are taken verbatim from final_stats_r8.py, so every
number is on the same footing as the paper.

Run from docs/:  python camera_ready_stats.py > camera_ready_stats_out.txt
"""
import io
import itertools
import json

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy.stats import spearmanr

src = io.open("final_stats_r8.py", encoding="utf-8").read()
exec(src[: src.index("C = [")])  # defines df, long, boot(), REPO, DEST

N = 20000
prim = long[long.pool == "prim"]


def tmpl_seed(group, pool="prim"):
    """template x seed matrix of chains-3+5 success (template = resampling unit)."""
    d = long[(long.group == group)]
    d = d if pool == "both" else d[d.pool == pool]
    return d.groupby(["template", "seed"]).success.mean().unstack("seed")


# ---------------------------------------------------------------- reference competence (x values)
def ref_rows(stem):
    rows = json.load(open(hf_hub_download(REPO, f"runs/v2-seed0/results/stages/{stem}.json", local_dir=DEST),
                          encoding="utf-8"))
    d = pd.DataFrame(rows if isinstance(rows, list) else rows["rows"])
    d = d[(d.task_set != "unseen_tools_ext") & d.chain_length.isin([3, 5])].copy()
    d["template"] = d.task_id.str.rsplit("-", n=1).str[0]
    return d.groupby("template").success.mean().to_frame(0)  # one "seed" column


REF = {
    "qwen4b_base": ref_rows("primary4k_eval_base"), "qwen14b": ref_rows("teacher_eval_teacher"),
    "qwen17_base": ref_rows("pair2t_base"), "granite_base": ref_rows("pair5_base"),
    "granite8b": ref_rows("teacher_eval_teacher_granite8b"), "olmo7_base": ref_rows("pair4_base"),
    "olmo13": ref_rows("teacher_eval_teacher_olmo13"),
    "olmo7_sft": tmpl_seed("olmo7:sft_only"), "granite_sft": tmpl_seed("granite:sft_only"),
}

# The nine variants of Fig. 2 / Spearman (fp32 wherever it was run): (label, student, family,
# reference, variant group, SFT group)
V = [
    ("Qwen3-4B Distilled fp32", "qwen4b", "Qwen3", "qwen14b", "fp32:distilled", "main:sft_only"),
    ("Qwen3-4B Self fp32", "qwen4b", "Qwen3", "qwen4b_base", "fp32:self_distill", "main:sft_only"),
    ("Qwen3-1.7B Self", "qwen17", "Qwen3", "qwen17_base", "weak:self_distill_small", "weak:sft_only"),
    ("Granite Distilled fp32", "granite", "Granite", "granite8b", "granite:distilled_granite_fp32", "granite:sft_only"),
    ("Granite Self fp32", "granite", "Granite", "granite_base", "granite:self_distill_granite_fp32", "granite:sft_only"),
    ("Granite SFT-anchored fp32", "granite", "Granite", "granite_sft", "granite:anchor_sft_granite_fp32", "granite:sft_only"),
    ("OLMo-7B Self fp32", "olmo7", "OLMo-2", "olmo7_base", "olmo7:self_distill_olmo7_fp32", "olmo7:sft_only"),
    ("OLMo-7B Distilled fp16", "olmo7", "OLMo-2", "olmo13", "olmo7:distilled_olmo7", "olmo7:sft_only"),
    ("OLMo-7B SFT-anchored fp32", "olmo7", "OLMo-2", "olmo7_sft", "olmo7:anchor_sft_olmo7_fp32", "olmo7:sft_only"),
]

templates = sorted(prim.template.unique())
nt = len(templates)
DIFF, XM = {}, {}
for lab, stu, fam, ref, g, sft in V:
    a, b = tmpl_seed(g).reindex(templates), tmpl_seed(sft).reindex(templates)
    shared = [s for s in a.columns if s in b.columns]
    DIFF[lab] = (a[shared] - b[shared]).values          # nt x seeds
    XM[lab] = REF[ref].reindex(templates).values          # nt x (1 or seeds)


def point(lab):
    return np.nanmean(DIFF[lab]) * 100, np.nanmean(XM[lab]) * 100


def exact_perm_p(x, y):
    rho = spearmanr(x, y).statistic
    perm = [spearmanr(x, list(q)).statistic for q in itertools.permutations(y)]
    return rho, sum(abs(r) >= abs(rho) - 1e-12 for r in perm) / len(perm)


print("=" * 100)
print("R1.1 / R1.2 / R3.3 / R3.4: reference competence vs (variant - SFT), chains 3+5, primary set")
print("=" * 100)
pts = {lab: point(lab) for lab, *_ in V}
for lab, stu, fam, *_ in V:
    d, x = pts[lab]
    print(f"  {lab:28s} student={stu:8s} family={fam:8s} reference={x:5.1f}  variant-SFT={d:+6.1f}  seeds={DIFF[lab].shape[1]}")
labs = [v[0] for v in V]
rho, p = exact_perm_p([pts[l][1] for l in labs], [pts[l][0] for l in labs])
print(f"\nAll nine variants: rho = {rho:.3f}, exact permutation p = {p:.4f} (descriptive)")

print("\nLeave one family out (exact permutation p, descriptive):")
for fam in ("Qwen3", "Granite", "OLMo-2"):
    keep = [v[0] for v in V if v[2] != fam]
    r, pp = exact_perm_p([pts[l][1] for l in keep], [pts[l][0] for l in keep])
    print(f"  without {fam:8s} n={len(keep)}  rho = {r:+.3f}  p = {pp:.4f}")
print("Leave one student out:")
for stu in ("qwen4b", "qwen17", "granite", "olmo7"):
    keep = [v[0] for v in V if v[1] != stu]
    r, pp = exact_perm_p([pts[l][1] for l in keep], [pts[l][0] for l in keep])
    print(f"  without {stu:8s} n={len(keep)}  rho = {r:+.3f}  p = {pp:.4f}")
print("Within one family (n = 3 each; exact p cannot go below 1/6 two-sided... shown for direction):")
for fam in ("Qwen3", "Granite", "OLMo-2"):
    keep = [v[0] for v in V if v[2] == fam]
    r = spearmanr([pts[l][1] for l in keep], [pts[l][0] for l in keep]).statistic
    print(f"  {fam:8s} rho = {r:+.3f}")


def hier_boot(cluster=True, measure=True, n=N, seed=1):
    """Spearman rho under resampling of (a) students as clusters, (b) templates (shared across all
    variants and references, since every pair is evaluated on the same 121 tasks) and (c) seeds
    within each variant and within SFT-checkpoint references."""
    rng = np.random.default_rng(seed)
    students = sorted({v[1] for v in V})
    by_stu = {s: [v[0] for v in V if v[1] == s] for s in students}
    out = []
    for _ in range(n):
        chosen = [students[i] for i in rng.integers(0, len(students), len(students))] if cluster else students
        t = rng.integers(0, nt, nt) if measure else np.arange(nt)
        xs, ys = [], []
        for s in chosen:
            for lab in by_stu[s]:
                D, X = DIFF[lab], XM[lab]
                sd = rng.integers(0, D.shape[1], D.shape[1]) if measure else np.arange(D.shape[1])
                sx = rng.integers(0, X.shape[1], X.shape[1]) if measure else np.arange(X.shape[1])
                ys.append(np.nanmean(D[np.ix_(t, sd)]))
                xs.append(np.nanmean(X[np.ix_(t, sx)]))
        if len(set(np.round(xs, 9))) < 2 or len(set(np.round(ys, 9))) < 2:
            continue  # rho undefined (e.g. one student drawn four times with constant values)
        out.append(spearmanr(xs, ys).statistic)
    out = np.array(out)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return np.median(out), lo, hi, (out > 0).mean(), len(out)


print("\nBootstrap intervals for rho (95% percentile):")
for name, kw in [("templates + seeds only (measurement)", dict(cluster=False)),
                 ("students as clusters only", dict(measure=False)),
                 ("students as clusters + templates + seeds", dict())]:
    med, lo, hi, ppos, k = hier_boot(**kw)
    print(f"  {name:42s} median {med:+.3f}  [{lo:+.3f}, {hi:+.3f}]  P(rho>0) = {ppos:.3f}  (valid draws {k})")


print("\n" + "=" * 100)
print("R2.6 / R3.5 / R2.7: precision of the KD term, Qwen3-4B, seed-matched (seeds 0-4)")
print("=" * 100)


def crossed(M, n=N, seed=0):
    rng = np.random.default_rng(seed); nt_, ns_ = M.shape; out = np.empty(n)
    for i in range(n):
        out[i] = np.nanmean(M[np.ix_(rng.integers(0, nt_, nt_), rng.integers(0, ns_, ns_))])
    lo, hi = np.percentile(out, [2.5, 97.5]) * 100
    p = max(2 * min((out <= 0).mean(), (out >= 0).mean()), 1 / n)
    return np.nanmean(M) * 100, lo, hi, p


def mat(g, pool):
    d = long[long.group == g]
    d = d if pool == "both" else d[d.pool == pool]
    return d.groupby(["template", "seed"]).success.mean().unstack("seed")


def fmt(r): return f"{r[0]:+6.1f} [{r[1]:+6.1f}, {r[2]:+6.1f}]  p = {r[3]:.4f} (nominal)"


for pool in ("prim", "ext", "both"):
    Df32, Df16 = mat("fp32:distilled", pool), mat("main:distilled", pool)
    Sf32, Sf16 = mat("fp32:self_distill", pool), mat("main:self_distill", pool)
    SFT = mat("main:sft_only", pool)
    seeds = sorted(set(Df32.columns) & set(Df16.columns) & set(Sf32.columns) & set(Sf16.columns) & set(SFT.columns))
    idx = Df32.index
    g = lambda M: M.reindex(idx)[seeds].values
    print(f"\n[{ {'prim': 'primary 121', 'ext': 'extended 158', 'both': 'pooled 279'}[pool] }]  shared seeds {seeds}")
    print(f"  Distilled fp32 - fp16                   {fmt(crossed(g(Df32) - g(Df16)))}")
    print(f"  Self fp32 - fp16                        {fmt(crossed(g(Sf32) - g(Sf16)))}")
    print(f"  interaction (Dist change - Self change) {fmt(crossed((g(Df32) - g(Df16)) - (g(Sf32) - g(Sf16))))}")
    print(f"  Distilled fp16 - SFT                    {fmt(crossed(g(Df16) - g(SFT)))}")
    print(f"  Distilled fp32 - SFT                    {fmt(crossed(g(Df32) - g(SFT)))}")
    print(f"  Self fp16 - SFT                         {fmt(crossed(g(Sf16) - g(SFT)))}")
    print(f"  Self fp32 - SFT                         {fmt(crossed(g(Sf32) - g(SFT)))}")

# Precision effect across families: OLMo-7B SFT-anchored (fp32 - fp16, seeds 0-2) vs Qwen3-4B Distilled
# (fp32 - fp16, seeds 0-4). Different students, so the two effects are bootstrapped independently on
# shared templates and their difference is reported.
print("\nPrecision effect, OLMo-7B SFT-anchored vs Qwen3-4B Distilled (fp32 - fp16 each; independent seeds, shared templates):")
A = (mat("olmo7:anchor_sft_olmo7_fp32", "prim") - mat("olmo7:anchor_sft_olmo7", "prim")).reindex(templates)
B = (mat("fp32:distilled", "prim") - mat("main:distilled", "prim")).reindex(templates)
A, B = A.dropna(axis=1, how="all").values, B.dropna(axis=1, how="all").values
rng = np.random.default_rng(3); out = np.empty(N)
for i in range(N):
    t = rng.integers(0, nt, nt)
    out[i] = np.nanmean(A[np.ix_(t, rng.integers(0, A.shape[1], A.shape[1]))]) - \
             np.nanmean(B[np.ix_(t, rng.integers(0, B.shape[1], B.shape[1]))])
lo, hi = np.percentile(out, [2.5, 97.5]) * 100
print(f"  OLMo change {np.nanmean(A)*100:+.1f}, Qwen change {np.nanmean(B)*100:+.1f}; difference "
      f"{(np.nanmean(A)-np.nanmean(B))*100:+.1f} [{lo:+.1f}, {hi:+.1f}]  p = {max(2*min((out<=0).mean(),(out>=0).mean()),1/N):.4f} (nominal)")


print("\n" + "=" * 100)
print("R3.7: template-level sensitivity of the headline contrasts (primary set, chains 3+5)")
print("=" * 100)
tc = prim.groupby("template").task_id.nunique()
print(f"Primary set: {nt} chain-3/5 templates, tasks per template min {tc.min()} max {tc.max()} "
      f"(tasks from one template are averaged into one cell per seed before resampling)")
KEY = [
    ("Main: Distilled fp16 - SFT", "main:distilled", "main:sft_only"),
    ("Main: Distilled fp32 - SFT", "fp32:distilled", "main:sft_only"),
    ("Main: Distilled fp32 - fp16", "fp32:distilled", "main:distilled"),
    ("Granite: Self fp32 - SFT", "granite:self_distill_granite_fp32", "granite:sft_only"),
    ("Granite: SFT-anch fp32 - Self fp32", "granite:anchor_sft_granite_fp32", "granite:self_distill_granite_fp32"),
    ("OLMo-7B: Self fp32 - SFT", "olmo7:self_distill_olmo7_fp32", "olmo7:sft_only"),
    ("OLMo-7B: SFT-anch fp32 - Self fp32", "olmo7:anchor_sft_olmo7_fp32", "olmo7:self_distill_olmo7_fp32"),
    ("OLMo-7B: SFT-anch fp32 - fp16", "olmo7:anchor_sft_olmo7_fp32", "olmo7:anchor_sft_olmo7"),
]


def one_way(M, axis, n=N, seed=0):
    rng = np.random.default_rng(seed); nt_, ns_ = M.shape; out = np.empty(n)
    for i in range(n):
        if axis == "template":
            out[i] = np.nanmean(M[rng.integers(0, nt_, nt_), :])
        else:
            out[i] = np.nanmean(M[:, rng.integers(0, ns_, ns_)])
    return np.percentile(out, [2.5, 97.5]) * 100


def task_level(a, b, n=N, seed=0):
    """Naive bootstrap that resamples individual tasks and ignores templates (for comparison only)."""
    d = prim[prim.group.isin([a, b])]
    piv = d.groupby(["task_id", "seed", "group"]).success.mean().unstack("group")
    m = (piv[a] - piv[b]).dropna().unstack("seed").values
    rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        out[i] = np.nanmean(m[np.ix_(rng.integers(0, m.shape[0], m.shape[0]), rng.integers(0, m.shape[1], m.shape[1]))])
    return np.percentile(out, [2.5, 97.5]) * 100


print(f"{'contrast':36s} {'diff':>6s}  {'crossed (paper)':>17s}  {'templates only':>17s}  {'seeds only':>17s}  {'tasks x seeds':>17s}  leave-one-template-out range")
for name, a, b in KEY:
    A_, B_ = mat(a, "prim").reindex(templates), mat(b, "prim").reindex(templates)
    sh = [s for s in A_.columns if s in B_.columns]
    M = (A_[sh] - B_[sh]).values
    c = crossed(M); tl = one_way(M, "template"); sl = one_way(M, "seed"); kl = task_level(a, b)
    loo = [np.nanmean(np.delete(M, i, axis=0)) * 100 for i in range(M.shape[0])]
    f = lambda r: f"[{r[0]:+6.1f},{r[1]:+6.1f}]"
    print(f"{name:36s} {c[0]:+6.1f}  {f(c[1:3]):>17s}  {f(tl):>17s}  {f(sl):>17s}  {f(kl):>17s}  {min(loo):+.1f} .. {max(loo):+.1f}")
