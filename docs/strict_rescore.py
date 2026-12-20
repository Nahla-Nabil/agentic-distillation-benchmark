"""Strict offline re-scoring of the main pair, from the saved transcripts.

The harness counts a step as correct when the expected tool accepts and executes the arguments. Here a
task is "strict-correct" only if it succeeded AND every accepted call's argument values are grounded:
each number (also numbers inside strings, e.g. calculator expressions) appears in the user request or in
an earlier tool result (tolerance 0.01 absolute or 0.5% relative), and each text value appears in the
user request or an earlier tool result (unit names such as Celsius/F are allowed). This checks that the
model used the values it was given or had fetched, not that it computed them correctly.

Only primary4k_eval_* files (main pair, seeds 0-4, primary set at 4,096 tokens) keep full transcripts.
Run from docs/:  python strict_rescore.py
"""
import json
import re

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "NahlaNabil/adbench-run"
CACHE = "C:/Users/nahla/AppData/Local/Temp/bootall4k"
UNITS = {"c", "f", "k", "celsius", "fahrenheit", "kelvin"}
NUM = re.compile(r"-?\d+(?:\.\d+)?")
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def nums(text):
    return [float(x) for x in NUM.findall(str(text))]


def grounded_number(x, pool):
    return any(abs(x - y) <= max(0.01, 0.005 * abs(y)) for y in pool)


def values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from values(v)
    else:
        yield obj


def strict_ok(transcript):
    context_text = transcript[0]["content"].lower()
    context_nums = nums(transcript[0]["content"])
    for i, msg in enumerate(transcript):
        if msg["role"] != "assistant":
            continue
        reply = transcript[i + 1]["content"] if i + 1 < len(transcript) else ""
        accepted = not reply.startswith("ERROR")
        m = CALL.search(msg["content"])
        if m and accepted:
            try:
                call = json.loads(m.group(1))
            except json.JSONDecodeError:
                return False
            for v in values(call.get("arguments", {})):
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)):
                    if not grounded_number(float(v), context_nums):
                        return False
                    continue
                text = str(v).strip().lower()
                for x in nums(text):
                    if not grounded_number(x, context_nums):
                        return False
                words = re.sub(r"[^a-z ]", " ", text).split()
                if words and not NUM.search(text) and text not in UNITS and text not in context_text:
                    return False
        if accepted and i + 1 < len(transcript) and transcript[i + 1]["role"] == "tool":
            context_text += " " + reply.lower()
            context_nums += nums(reply)
    return True


rows = []
for seed in range(5):
    for cond in ("sft_only", "self_distill", "distilled"):
        f = f"runs/v2-seed{seed}/results/stages/primary4k_eval_{cond}.json"
        for r in json.load(open(hf_hub_download(REPO, f, local_dir=CACHE), encoding="utf-8")):
            if r["chain_length"] in (3, 5):
                rows.append(dict(cond=cond, seed=seed, template=r["task_id"].rsplit("-", 1)[0],
                                 success=r["success"],
                                 strict=bool(r["success"]) and strict_ok(r["transcript"])))
d = pd.DataFrame(rows)
print((d.groupby(["cond", "seed"])[["success", "strict"]].mean().unstack("seed") * 100).round(1).to_string())
print((d.groupby("cond")[["success", "strict"]].mean() * 100).round(1).to_string())


def boot(a, b, col, n=20000, rng=np.random.default_rng(0)):
    piv = d[d.cond.isin([a, b])].groupby(["template", "seed", "cond"])[col].mean().unstack("cond")
    M = (piv[a] - piv[b]).unstack("seed").values
    nt, ns = M.shape
    out = np.array([np.nanmean(M[np.ix_(rng.integers(0, nt, nt), rng.integers(0, ns, ns))]) for _ in range(n)])
    lo, hi = np.percentile(out, [2.5, 97.5]) * 100
    p = max(2 * min((out <= 0).mean(), (out >= 0).mean()), 1 / n)
    return np.nanmean(M) * 100, lo, hi, p


for col in ("success", "strict"):
    for a, b in (("distilled", "sft_only"), ("self_distill", "sft_only")):
        diff, lo, hi, p = boot(a, b, col)
        print(f"{col:8s} {a} - {b}: {diff:+.1f} [{lo:+.1f}, {hi:+.1f}] p={p:.4f}")
