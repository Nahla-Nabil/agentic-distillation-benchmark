"""Final audit (2026-12-20): recompute every table entry and in-text number of the camera-ready paper that
is NOT a bootstrap contrast (those come from final_stats_r8.py, Holm family 47, see final_audit_out.txt).
Raw data: NahlaNabil/adbench-run. Run from docs/ with the system Python (not the project .venv).
Output: final_audit_tables_out.txt."""
import json
import re

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "NahlaNabil/adbench-run"
CACHE = "C:/Users/nahla/AppData/Local/Temp/bootall4k"
FILES = [f for f in HfApi().list_repo_files(REPO) if f.endswith(".json") and "/stages/" in f
         and re.search(r"v2-seed[0-9]+/", f)]


def get(f):
    r = json.load(open(hf_hub_download(REPO, f, local_dir=CACHE), encoding="utf-8"))
    return r if isinstance(r, list) else r["rows"]


def seed_of(f):
    return int(re.search(r"v2-seed(\d+)/", f)[1])


def stem_files(stem):
    return sorted((f for f in FILES if f.rsplit("/", 1)[1][:-5] == stem), key=seed_of)


def rows_of(stem, task_sets=("unseen_tools", "unseen_tools_ctx4096"), seeds=None):
    out = []
    for f in stem_files(stem):
        s = seed_of(f)
        if seeds is not None and s not in seeds:
            continue
        for r in get(f):
            if r.get("task_set") in task_sets:
                out.append({**r, "seed": s})
    return pd.DataFrame(out)


def per_seed(d, chains):
    x = d[d.chain_length.isin(chains)]
    return x.groupby("seed").success.apply(lambda v: v.astype(float).mean() * 100)


def fmt(s):
    return f"{s.mean():.1f} ({s.std(ddof=1):.1f})" if len(s) > 1 else f"{s.mean():.1f}"


def line(label, d):
    print(f"  {label:34s} seeds={d.seed.nunique():2d}  chain1 {fmt(per_seed(d, [1])):12s} chains3+5 "
          f"{fmt(per_seed(d, [3, 5])):12s} overall {fmt(per_seed(d, [1, 3, 5]))}")


print("=" * 100, "\nTABLE II  main pair, primary set (4,096 ctx)")
main = {c: pd.concat([rows_of(f"primary4k_eval_{c}"), rows_of(f"sweep_main_baseline_{c}")], ignore_index=True)
        for c in ("sft_only", "self_distill")}
line("Base", rows_of("primary4k_eval_base"))
line("SFT", main["sft_only"])
line("SFT, one epoch", rows_of("primary4k_eval_sft_early"))
line("SFT, lr 5e-5", rows_of("sweep_main_lower_lr_sft_only"))
line("SFT, lr 5e-5, 1 ep", rows_of("sweep_main_lower_lr_1ep_sft_only"))
line("Self-distilled", main["self_distill"])
line("Distilled", rows_of("primary4k_eval_distilled"))
sft04 = main["sft_only"][main["sft_only"].seed <= 4]
line("SFT seeds 0-4 (footnote 66.7)", sft04)
self04 = main["self_distill"][main["self_distill"].seed <= 4]
line("Self seeds 0-4 (Fig. 3: 83.2)", self04)

print("=" * 100, "\nTABLE IV  chains 3+5 by student (and chain 1 where quoted)")
for lab, stem in [("Qwen3-4B base", "primary4k_eval_base"), ("Qwen3-14B teacher", "teacher_eval_teacher"),
                  ("Qwen3-1.7B base", "pair2t_base"), ("Qwen3-1.7B SFT", "pair2t_sft_only"),
                  ("Qwen3-1.7B Self", "pair2t_self_distill_small"), ("Qwen3-1.7B Distilled", "pair2t_distilled_8b"),
                  ("Granite base", "pair5_base"), ("Granite teacher 8B", "teacher_eval_teacher_granite8b"),
                  ("Granite SFT", "pair5_sft_only"), ("Granite Self fp32", "pair5_self_distill_granite_fp32"),
                  ("Granite SFT-anch fp32", "pair5_anchor_sft_granite_fp32"),
                  ("Granite Distilled fp32", "pair5_distilled_granite_fp32"), ("Granite SFT 6ep", "pair5_sft_6ep"),
                  ("OLMo-7B base", "pair4_base"), ("OLMo-13B teacher", "teacher_eval_teacher_olmo13"),
                  ("OLMo-7B SFT", "pair4_sft_only"), ("OLMo-7B Self fp16", "pair4_self_distill_olmo7"),
                  ("OLMo-7B Self fp32", "pair4_self_distill_olmo7_fp32"),
                  ("OLMo-7B SFT-anch fp16", "pair4_anchor_sft_olmo7"),
                  ("OLMo-7B SFT-anch fp32", "pair4_anchor_sft_olmo7_fp32"),
                  ("OLMo-7B Distilled fp16", "pair4_distilled_olmo7"), ("OLMo-7B SFT 6ep", "pair4_sft_6ep"),
                  ("OLMo-1B base", "pair3_base"), ("OLMo-1B SFT", "pair3_sft_only"),
                  ("OLMo-1B Self", "pair3_self_distill_olmo"), ("OLMo-1B Distilled", "pair3_distilled_olmo")]:
    d = rows_of(stem)
    if d.empty:
        print(f"  {lab:34s} NO ROWS"); continue
    line(lab, d)

print("=" * 100, "\nPER-SEED CHECKS quoted in the text (chains 3+5, primary)")


def seed_diff(a_stem, b_stem, label, a_extra=None, b_extra=None):
    a = per_seed(rows_of(a_stem) if a_extra is None else a_extra, [3, 5])
    b = per_seed(rows_of(b_stem) if b_extra is None else b_extra, [3, 5])
    common = sorted(set(a.index) & set(b.index))
    print(f"  {label:44s} per seed {[round(a[s] - b[s], 1) for s in common]}  (seeds {common})")


seed_diff("pair5_anchor_sft_granite_fp32", "pair5_sft_only", "Granite SFT-anch - SFT (+8.0, +9.3, +5.3)")
seed_diff("pair4_anchor_sft_olmo7_fp32", "pair4_sft_only", "OLMo SFT-anch fp32 - SFT (+5.3, +5.3, +4.0)")
seed_diff("sweep_main_kd_fp32_distilled", None, "Qwen Distilled fp32 - SFT (3 above/1 equal/1 below)",
          b_extra=main["sft_only"])
fp32d = rows_of("sweep_main_kd_fp32_distilled")
print(f"  Qwen Distilled fp32 mean chains3+5: {per_seed(fp32d, [3, 5]).mean():.1f} (84.3)")
ext_fp32 = rows_of("sweep_main_kd_fp32_distilled", task_sets=("unseen_tools_ext",))
print(f"  Qwen Distilled fp32, EXTENDED chains3+5: {per_seed(ext_fp32, [3, 5]).mean():.1f} (92.2)")
gt = rows_of("teacher_eval_teacher_granite8b")
print(f"  Granite teacher chain 1: {per_seed(gt, [1]).mean():.1f} (97.8)")

print("=" * 100, "\nTABLE VI  extended set chains 3+5, and BFCL")
ext = {"Base": rows_of("ext_eval_base", task_sets=("unseen_tools_ext",)),
       "SFT": pd.concat([rows_of("ext_eval_sft_only", ("unseen_tools_ext",)),
                         rows_of("sweep_main_baseline_sft_only", ("unseen_tools_ext",))]),
       "SFT, one epoch": rows_of("ext_eval_sft_early", ("unseen_tools_ext",)),
       "Self-distilled": pd.concat([rows_of("ext_eval_self_distill", ("unseen_tools_ext",)),
                                    rows_of("sweep_main_baseline_self_distill", ("unseen_tools_ext",))]),
       "Distilled": rows_of("ext_eval_distilled", ("unseen_tools_ext",))}
for k, d in ext.items():
    s = per_seed(d, [3, 5])
    print(f"  ext {k:16s} {fmt(s):12s} seeds={len(s)}")
for cat in ("simple", "multiple"):
    for c in ("base", "sft_only", "sft_early", "self_distill", "distilled"):
        fs = stem_files(f"bfcl_eval_{cat}_{c}")
        accs, mal = [], []
        for f in fs:
            r = pd.DataFrame(get(f))
            accs.append(r.success.astype(str).eq("True").mean() * 100)
            mal.append(r.error_type.astype(str).eq("MalformedCallError").mean() * 100)
        a = pd.Series(accs)
        print(f"  BFCL {cat:8s} {c:13s} n_seeds={len(fs)} acc {fmt(a) if len(a) else '-':12s} "
              f"malformed {np.mean(mal) if mal else float('nan'):.1f}  (items per seed {len(r) if fs else 0})")

print("=" * 100, "\nFAILURE TYPES on chains 3+5 (share of failed tasks whose last error is a missing/malformed call)")


def malformed_share(d, label):
    x = d[d.chain_length.isin([3, 5]) & ~d.success.astype(bool)]
    m = x.failure_error_type.eq("MalformedCallError").sum()
    print(f"  {label:34s} {m} of {len(x)} = {100 * m / max(len(x), 1):.1f}%")


malformed_share(main["sft_only"], "Main SFT (35.1%, 74 of 211)")
malformed_share(main["self_distill"], "Main Self (5.4%)")
malformed_share(rows_of("primary4k_eval_distilled"), "Main Distilled (none)")
malformed_share(rows_of("pair4_self_distill_olmo7"), "OLMo-7B Self fp16 (91.7%)")
malformed_share(rows_of("pair5_self_distill_granite_fp32"), "Granite Self fp32 (49.2%)")
malformed_share(rows_of("pair5_sft_only"), "Granite SFT (15.1%)")

print("=" * 100, "\nABLATIONS (2,048-token context, descriptive)")
for n, (sft, dis) in {2: ("ablation_n2_sft_only", "ablation_n2_distilled"),
                      4: ("ablation_n4_sft_only", "ablation_n4_distilled"),
                      8: ("eval_sft_only", "eval_distilled")}.items():
    for lab, stem in (("SFT", sft), ("Distilled", dis)):
        d = rows_of(stem, task_sets=("unseen_tools",), seeds=range(0, 5) if n == 8 else None)
        print(f"  tools={n} {lab:10s} seeds={d.seed.nunique()} chains3+5 {per_seed(d, [3, 5]).mean():.1f}  "
              f"overall {per_seed(d, [1, 3, 5]).mean():.1f}")
for stem in ("eval_sft_ls", "eval_sft_ls_fp32"):
    d = rows_of(stem, task_sets=("unseen_tools",))
    if not d.empty:
        s = d.seed.iloc[0]
        sft = rows_of("eval_sft_only", task_sets=("unseen_tools",), seeds=[s])
        print(f"  {stem} seed {s}: chains3+5 {per_seed(d, [3, 5]).mean():.1f}  vs SFT same seed "
              f"{per_seed(sft, [3, 5]).mean():.1f}  (paper: 49.3 vs 32.0)")
