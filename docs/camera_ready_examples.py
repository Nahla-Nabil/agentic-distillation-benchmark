"""Camera-ready R1.5 / R3.10: error taxonomy and short examples from the saved main-pair transcripts
(primary4k_eval_*, seeds 0-4, chains 3+5, conditions SFT / Self-distilled / Distilled at fp16).
R1.5: invalid calls (not JSON / no call / wrong tool) vs valid calls whose argument values are wrong.
R3.10: a task the harness scores as success (the expected tool accepted and executed the call, the
same notion as the simplified BFCL-style check) but the strict argument check rejects (an argument
value grounded neither in the request nor in an earlier tool result). Run from docs/."""
import collections
import json
import re

from huggingface_hub import hf_hub_download

exec(open("strict_rescore.py", encoding="utf-8").read().split("rows = []")[0])  # strict_ok, helpers

REPO, CACHE = "NahlaNabil/adbench-run", "C:/Users/nahla/AppData/Local/Temp/bootall4k"
CONDS = ("sft_only", "self_distill", "distilled")


def kind(msg):
    m = msg["content"]
    if m.startswith("ERROR: Simulated injected failure"):
        return None  # the harness's own injected fault, not a model error
    if m.startswith("ERROR: Tool call is not valid JSON"):
        return "invalid JSON"
    if m.startswith("ERROR: Model produced a final answer"):
        return "no call (final answer instead)"
    if m.startswith("ERROR: Expected tool"):
        return "wrong tool"
    if m.startswith("ERROR"):
        return "other rejected call: " + m[:60]
    return None


def ungrounded(transcript):
    """First accepted call whose argument value is not grounded (strict_ok's rule), with context."""
    ctx_text, ctx_nums = transcript[0]["content"].lower(), nums(transcript[0]["content"])
    for i, msg in enumerate(transcript):
        if msg["role"] != "assistant":
            continue
        reply = transcript[i + 1]["content"] if i + 1 < len(transcript) else ""
        m = CALL.search(msg["content"])
        if m and not reply.startswith("ERROR"):
            call = json.loads(m.group(1))
            for v in values(call.get("arguments", {})):
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not grounded_number(float(v), ctx_nums):
                    return i, call, v
                if isinstance(v, str):
                    t = v.strip().lower()
                    if any(not grounded_number(x, ctx_nums) for x in nums(t)):
                        return i, call, v
                    if re.sub(r"[^a-z ]", " ", t).split() and not NUM.search(t) and t not in UNITS and t not in ctx_text:
                        return i, call, v
        if not reply.startswith("ERROR") and i + 1 < len(transcript) and transcript[i + 1]["role"] == "tool":
            ctx_text += " " + reply.lower()
            ctx_nums += nums(reply)
    return None


tally = {c: collections.Counter() for c in CONDS}
examples, strict_cases, n_tasks = {}, [], collections.Counter()
for seed in range(5):
    for cond in CONDS:
        f = f"runs/v2-seed{seed}/results/stages/primary4k_eval_{cond}.json"
        for r in json.load(open(hf_hub_download(REPO, f, local_dir=CACHE), encoding="utf-8")):
            if r["chain_length"] not in (3, 5):
                continue
            n_tasks[cond] += 1
            tr = r["transcript"]
            for i, msg in enumerate(tr):
                if msg["role"] == "tool":
                    k = kind(msg)
                    if k:
                        tally[cond][("rejected call", k)] += 1
                        examples.setdefault(k, (cond, seed, r["task_id"], tr[0]["content"], tr[i - 1]["content"], msg["content"]))
            if r["success"]:
                if not strict_ok(tr):
                    tally[cond][("accepted, value not grounded", "task")] += 1
                    strict_cases.append((cond, seed, r, ungrounded(tr)))
            else:
                tally[cond][("task failed", "task")] += 1

print("Chains 3+5, seeds 0-4, tasks per condition:", dict(n_tasks))
for cond in CONDS:
    print(f"\n{cond}:")
    for (grp, k), v in sorted(tally[cond].items()):
        print(f"  {grp:30s} {k:40s} {v}")

print("\n=== R1.5 examples of invalid / rejected calls (model output -> harness reply) ===")
for k, (cond, seed, tid, user, call, reply) in examples.items():
    print(f"\n[{k}] {cond} seed {seed} {tid}\n  user: {user}\n  model: {call.strip()[:300]}\n  harness: {reply[:200]}")

print(f"\n=== R3.10: harness success but strict failure: {len(strict_cases)} tasks ===")
for cond, seed, r, hit in strict_cases[:3]:
    tr = r["transcript"]
    print(f"\n{cond} seed {seed} {r['task_id']}\n  user: {tr[0]['content']}")
    for m in tr[1:]:
        print(f"  {m['role']}: {m['content'].strip()[:220]}")
    if hit:
        print(f"  -> ungrounded argument value: {hit[2]!r} in {json.dumps(hit[1])}")
