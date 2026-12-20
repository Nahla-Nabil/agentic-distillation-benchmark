"""95% CIs for the single-run competence numbers (base models and teachers) on chains 3+5 of the
primary set, by bootstrapping task templates. Run from docs/."""
import json

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "NahlaNabil/adbench-run"
CACHE = "C:/Users/nahla/AppData/Local/Temp/bootall4k"
FILES = {
    "Qwen3-4B base": "primary4k_eval_base", "Qwen3-14B teacher": "teacher_eval_teacher",
    "Qwen3-1.7B base": "pair2t_base", "Granite-2B base": "pair5_base",
    "Granite-8B teacher": "teacher_eval_teacher_granite8b", "OLMo-7B base": "pair4_base",
    "OLMo-13B teacher": "teacher_eval_teacher_olmo13",
}
rng = np.random.default_rng(0)
for name, stem in FILES.items():
    rows = json.load(open(hf_hub_download(REPO, f"runs/v2-seed0/results/stages/{stem}.json", local_dir=CACHE),
                          encoding="utf-8"))
    d = pd.DataFrame(rows if isinstance(rows, list) else rows["rows"])
    d = d[d.task_set != "unseen_tools_ext"]
    d = d[d.chain_length.isin([3, 5])]
    d["template"] = d.task_id.str.rsplit("-", n=1).str[0]
    per = d.groupby("template").success.agg(["sum", "count"])
    s, c = per["sum"].values, per["count"].values
    boots = []
    for _ in range(20000):
        i = rng.integers(0, len(s), len(s))
        boots.append(s[i].sum() / c[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5]) * 100
    print(f"{name:20s} {100 * s.sum() / c.sum():5.1f} [{lo:5.1f}, {hi:5.1f}]  n={c.sum()} tasks, {len(s)} templates")
