"""Confirmation of the main-pair contrasts on the extended task set ALONE (158 tasks, 12 tools).

The extended set was never used to choose conditions, seeds or re-runs (every such decision looked at the
primary set), so it serves as a held-out confirmation. Same crossed bootstrap as
docs/final_stats_r8.py; Holm over this small family of confirmation contrasts only.
Run from docs/:  python ext_confirm.py
"""
import io

src = io.open("final_stats_r8.py", encoding="utf-8").read()
exec(src[: src.index("C = [")])  # data loading + boot(), without the main contrast family

C_EXT = [
    ("Ext: Distilled - SFT", "main:distilled", "main:sft_only"),
    ("Ext: Self - SFT (10 seeds)", "main:self_distill", "main:sft_only"),
    ("Ext: Distilled - Self", "main:distilled", "main:self_distill"),
    ("Ext: Distilled fp32 - SFT", "fp32:distilled", "main:sft_only"),
    ("Ext: Self fp32 - SFT", "fp32:self_distill", "main:sft_only"),
]
res = []
for name, a, b in C_EXT:
    r = boot(a, b, "ext")
    if r is None:
        print("SKIP", name)
        continue
    res.append((name, *r))
m = len(res)
order = sorted(range(m), key=lambda k: res[k][4])
adj, run = [0] * m, 0
for rank, k in enumerate(order):
    run = max(run, min(1, (m - rank) * res[k][4]))
    adj[k] = run
print(f"Extended set only, chains 3+5; Holm over m = {m}")
for k, (name, d, lo, hi, p, ns, up) in enumerate(res):
    print(f"{name:30s} {d:+6.1f} [{lo:+6.1f},{hi:+6.1f}] p={p:.4f} p_holm={adj[k]:.4f} seeds={ns} {'*' if adj[k] < .05 else ''}")
