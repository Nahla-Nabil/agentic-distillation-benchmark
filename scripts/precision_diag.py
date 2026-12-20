"""Precision diagnostic (replay of the first optimizer steps with the KD term in fp16 and in fp32).

Measurements only, no new results. For one teacher-student setting it replays the first
`--steps` optimizer steps of the real training run (same data, seed, LoRA init, optimizer,
learning-rate schedule and loss code as `adbench.training.train.run_training_loop`), twice:
once with the KD term in fp16 (the original runs) and once in fp32 (`training.kd.fp32`), both
from the identical initial adapter.

Logged:
  * dtypes, once: student/teacher logits, the `lm_head` output (forward hook) and whether
    autocast is enabled there, log-softmax / softmax / per-token KL / KD scalar in each precision
    path, the CE loss, adapter parameters, their gradients, AdamW `exp_avg`/`exp_avg_sq`, and the
    4-bit base layer class + compute dtype;
  * every optimizer step: SFT/KD/total loss of each micro-batch, non-finite KD values, adapter
    gradient norm and non-finite gradient entries, learning rate, step wall time (CUDA
    synchronised, training work only) and peak memory on each GPU;
  * every `--diag-every` steps, on the step's first micro-batch and the IDENTICAL logits, the KD
    term computed both ways: teacher probabilities that are 0 in fp16 but positive in fp32 and the
    fp32 probability mass they carry, -inf student log-probabilities, per-token KL terms equal to
    0, non-finite and negative per-position KL, |KD16 - KD32|, and the cosine between the fp16-path
    and fp32-path KD gradients with respect to the student logits and with respect to the adapter
    parameters (two extra forward/backward passes, excluded from the timing).

Needs Unsloth + two GPUs (teacher on GPU 1, as in training). `kd_logit_stats` is pure torch and
is unit-tested on CPU (tests/test_precision_diag.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

# setting -> (student key, fp16 condition, fp32 condition or None = toggle kd.fp32, needs SFT anchor)
SETTINGS = {
    "qwen4b_distilled": ("student", "distilled", None, False),
    "olmo7b_base_anchored": ("student_olmo7", "self_distill_olmo7", "self_distill_olmo7_fp32", False),
    "olmo7b_sft_anchored": ("student_olmo7", "anchor_sft_olmo7", "anchor_sft_olmo7_fp32", True),
}


# --------------------------------------------------------------------------
# Pure-torch statistics (CPU-testable)
# --------------------------------------------------------------------------

def kd_logit_stats(student_logits, teacher_logits, mask, temperature: float, chunk: int = 64) -> dict[str, Any]:
    """The KD term of losses.kd_divergence computed from the SAME logits in two precision paths:
    as given (fp16 on a T4) and after casting both tensors to fp32. Works on all positions (the
    training loss masks after computing per-position KL, so a non-finite value at a masked
    position would still reach the loss as NaN), in chunks of `chunk` positions to bound memory.

    student_logits, teacher_logits: (B, L, V); mask: (B, L) bool (completion tokens).
    Returns a dict of plain floats/ints."""
    import torch
    import torch.nn.functional as F

    T = float(temperature)
    V = student_logits.shape[-1]
    s_all = student_logits.detach().reshape(-1, V)
    t_all = teacher_logits.detach().reshape(-1, V)
    m_all = mask.reshape(-1).to(torch.bool)
    n_pos = int(m_all.numel())
    n_mask = int(m_all.sum())
    low = s_all.dtype

    acc = {k: 0.0 for k in (
        "p_zero_low", "p_zero_32", "p_underflow", "mass_underflow", "ls_neginf_low",
        "el_zero_low", "el_zero_32", "el_nonfinite_low", "kl_nonfinite_low_all", "kl_nonfinite_32_all",
        "kl_negative_low", "kl_negative_32", "kl_abs_diff_sum", "kl_abs_diff_max",
        "kd_num_low", "kd_num_32", "g_dot", "g_low_sq", "g_32_sq", "g_zero_where_32_nonzero", "g_32_nonzero",
    )}
    # Denominator exactly as kd_divergence: mask cast to the KL dtype, summed, clamped at 1.
    denom_low = m_all.to(low).sum().clamp(min=1.0)
    denom_32 = m_all.float().sum().clamp(min=1.0)

    for start in range(0, n_pos, chunk):
        s = s_all[start:start + chunk]
        t = t_all[start:start + chunk]
        m = m_all[start:start + chunk]
        out = {}
        for tag, cast in (("low", lambda x: x), ("32", lambda x: x.float())):
            leaf = cast(s).clone().requires_grad_(True)
            tc = cast(t)
            ls = F.log_softmax(leaf / T, dim=-1)
            p = F.softmax(tc / T, dim=-1)
            el = F.kl_div(ls, p, reduction="none", log_target=False)
            kl = el.sum(dim=-1) * (T ** 2)
            md = m.to(kl.dtype)
            num = (kl * md).sum()
            denom = denom_low if tag == "low" else denom_32
            (g,) = torch.autograd.grad(num / denom, leaf)
            out[tag] = dict(ls=ls.detach(), p=p, el=el.detach(), kl=kl.detach(), num=num.detach(), g=g.float())
            if start == 0:
                out[tag]["dtypes"] = {"log_softmax": str(ls.dtype), "softmax": str(p.dtype),
                                      "kl_elementwise": str(el.dtype), "kl_per_position": str(kl.dtype),
                                      "kd_scalar": str((num / denom).dtype)}
        lo, hi = out["low"], out["32"]
        mm = m.unsqueeze(-1)
        acc["p_zero_low"] += float(((lo["p"] == 0) & mm).sum())
        acc["p_zero_32"] += float(((hi["p"] == 0) & mm).sum())
        under = (lo["p"] == 0) & (hi["p"] > 0) & mm
        acc["p_underflow"] += float(under.sum())
        acc["mass_underflow"] += float((hi["p"] * under).sum())
        acc["ls_neginf_low"] += float((torch.isneginf(lo["ls"]) & mm).sum())
        acc["el_zero_low"] += float(((lo["el"] == 0) & mm).sum())
        acc["el_zero_32"] += float(((hi["el"] == 0) & mm).sum())
        acc["el_nonfinite_low"] += float((~torch.isfinite(lo["el"]) & mm).sum())
        acc["kl_nonfinite_low_all"] += float((~torch.isfinite(lo["kl"])).sum())
        acc["kl_nonfinite_32_all"] += float((~torch.isfinite(hi["kl"])).sum())
        acc["kl_negative_low"] += float(((lo["kl"] < 0) & m).sum())
        acc["kl_negative_32"] += float(((hi["kl"] < 0) & m).sum())
        d = (lo["kl"].float() - hi["kl"]).abs()[m]
        if d.numel():
            acc["kl_abs_diff_sum"] += float(d.sum())
            acc["kl_abs_diff_max"] = max(acc["kl_abs_diff_max"], float(d.max()))
        acc["kd_num_low"] += float(lo["num"])
        acc["kd_num_32"] += float(hi["num"])
        acc["g_dot"] += float((lo["g"] * hi["g"]).sum())
        acc["g_low_sq"] += float((lo["g"] ** 2).sum())
        acc["g_32_sq"] += float((hi["g"] ** 2).sum())
        nz = hi["g"] != 0
        acc["g_32_nonzero"] += float(nz.sum())
        acc["g_zero_where_32_nonzero"] += float(((lo["g"] == 0) & nz).sum())
        if start == 0:
            dtypes = {"low_path": lo["dtypes"], "fp32_path": hi["dtypes"]}

    entries = max(n_mask * V, 1)
    kd_low = acc["kd_num_low"] / float(denom_low)
    kd_32 = acc["kd_num_32"] / float(denom_32)
    return {
        "input_dtype": str(low), "positions": n_pos, "masked_positions": n_mask, "vocab": V,
        "dtypes": dtypes,
        "teacher_prob_zero_frac_low": acc["p_zero_low"] / entries,
        "teacher_prob_zero_frac_fp32": acc["p_zero_32"] / entries,
        "teacher_prob_underflow_frac": acc["p_underflow"] / entries,
        "teacher_mass_on_underflowed_per_position": acc["mass_underflow"] / max(n_mask, 1),
        "student_logprob_neginf_frac_low": acc["ls_neginf_low"] / entries,
        "kl_term_zero_frac_low": acc["el_zero_low"] / entries,
        "kl_term_zero_frac_fp32": acc["el_zero_32"] / entries,
        "kl_term_nonfinite_low": int(acc["el_nonfinite_low"]),
        "kl_position_nonfinite_low_allpos": int(acc["kl_nonfinite_low_all"]),
        "kl_position_nonfinite_fp32_allpos": int(acc["kl_nonfinite_32_all"]),
        "kl_position_negative_low": int(acc["kl_negative_low"]),
        "kl_position_negative_fp32": int(acc["kl_negative_32"]),
        "kl_position_absdiff_mean": acc["kl_abs_diff_sum"] / max(n_mask, 1),
        "kl_position_absdiff_max": acc["kl_abs_diff_max"],
        "kd_low": kd_low, "kd_fp32": kd_32,
        "kd_abs_diff": abs(kd_low - kd_32),
        "kd_rel_diff": abs(kd_low - kd_32) / max(abs(kd_32), 1e-12),
        "grad_logits_cosine": acc["g_dot"] / max(math.sqrt(acc["g_low_sq"] * acc["g_32_sq"]), 1e-30),
        "grad_logits_norm_ratio": math.sqrt(acc["g_low_sq"]) / max(math.sqrt(acc["g_32_sq"]), 1e-30),
        "grad_logits_zero_where_fp32_nonzero_frac": acc["g_zero_where_32_nonzero"] / max(acc["g_32_nonzero"], 1.0),
    }


def flat_cosine(a: list, b: list) -> dict[str, float]:
    """Cosine and norm ratio between two lists of same-shaped tensors (b is the reference)."""
    dot = sum(float((x.float() * y.float()).sum()) for x, y in zip(a, b))
    na = math.sqrt(sum(float((x.float() ** 2).sum()) for x in a))
    nb = math.sqrt(sum(float((y.float() ** 2).sum()) for y in b))
    return {"cosine": dot / max(na * nb, 1e-30), "norm_ratio": na / max(nb, 1e-30)}


# --------------------------------------------------------------------------
# GPU replay
# --------------------------------------------------------------------------

def _sync():
    import torch
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def _peak_reset():
    import torch
    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)


def _peaks():
    import torch
    return [torch.cuda.max_memory_allocated(d) / 2**20 for d in range(torch.cuda.device_count())]


def replay(student, teacher, examples, cfg, pad_token_id, n_steps, diag_every, label, log) -> dict[str, Any]:
    """`run_training_loop` for the first n_steps optimizer steps, instrumented. Same seeding,
    shuffle, batching, optimizer, scheduler (over the FULL run's step count) and loss code."""
    import torch
    from torch.optim import AdamW
    from transformers import get_scheduler

    from adbench.training.losses import combined_loss, kd_divergence
    from adbench.training.train import _pad_batch, compute_total_optimizer_steps

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    params = [p for p in student.parameters() if p.requires_grad]
    named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    bs = cfg.per_device_train_batch_size
    total_steps = compute_total_optimizer_steps(len(examples), bs, cfg.gradient_accumulation_steps, cfg.num_train_epochs)
    scheduler = get_scheduler(cfg.lr_scheduler_type, optimizer=optimizer,
                              num_warmup_steps=int(total_steps * cfg.warmup_ratio), num_training_steps=total_steps)
    T = cfg.kd.temperature
    teacher_device = next(teacher.parameters()).device
    device = next(student.parameters()).device

    # lm_head hook: output dtype and autocast state at the point the logits are produced.
    hook_seen = {}

    def lm_head_hook(_mod, _inp, out):
        if not hook_seen:
            hook_seen.update(dtype=str(out.dtype), autocast=bool(torch.is_autocast_enabled()))

    head = student.get_output_embeddings()
    handle = head.register_forward_hook(lm_head_hook) if head is not None else None

    def forward_logits(input_ids, attention_mask):
        out = student(input_ids=input_ids, attention_mask=attention_mask)
        return (out.logits if hasattr(out, "logits") else out)[:, :-1, :]

    def teacher_logits_of(input_ids, attention_mask):
        with torch.no_grad():
            out = teacher(input_ids=input_ids.to(teacher_device), attention_mask=attention_mask.to(teacher_device))
            return (out.logits if hasattr(out, "logits") else out)[:, :-1, :].to(device)

    steps_out: list[dict[str, Any]] = []
    dtypes: dict[str, Any] = {}
    step, accum = 0, 0
    optimizer.zero_grad()
    cur = {"micro": [], "time": 0.0}
    _peak_reset()
    done = False
    for epoch in range(int(cfg.num_train_epochs)):
        order = list(range(len(examples)))
        random.shuffle(order)
        for b0 in range(0, len(order) - bs + 1, bs):
            batch = _pad_batch([examples[i] for i in order[b0:b0 + bs]], pad_token_id)
            input_ids = torch.tensor(batch["input_ids"], device=device)
            attention_mask = torch.tensor(batch["attention_mask"], device=device)
            labels = torch.tensor(batch["labels"], device=device)
            shifted = labels[:, 1:]
            diag_step = (step + 1) == 1 or (step + 1) % diag_every == 0
            diag = None

            if accum == 0 and diag_step:
                # Extra passes on the step's first micro-batch, before its training backward (grads are zero).
                diag = {}
                try:
                    tl = teacher_logits_of(input_ids, attention_mask)
                    grads = {}
                    for tag, cast in (("low", lambda x: x), ("fp32", lambda x: x.float())):
                        sl = forward_logits(input_ids, attention_mask)
                        kd = kd_divergence(cast(sl), cast(tl), T, mask=shifted != -100)
                        kd.backward()
                        grads[tag] = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in params]
                        optimizer.zero_grad(set_to_none=True)
                    diag["grad_adapter_kd"] = flat_cosine(grads["low"], grads["fp32"])
                    del grads
                    with torch.no_grad():
                        sl = forward_logits(input_ids, attention_mask)
                    diag["logits"] = kd_logit_stats(sl, tl, shifted != -100, T)
                    del sl, tl
                except torch.cuda.OutOfMemoryError as e:  # a measurement; never lose the run over it
                    diag["error"] = f"OOM: {e}"[:300]
                    optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                _peak_reset()

            _sync()
            t0 = time.perf_counter()
            student_logits = forward_logits(input_ids, attention_mask)
            tlog = teacher_logits_of(input_ids, attention_mask) if cfg.kd.kd_weight > 0 else None
            loss, comp = combined_loss(student_logits, tlog, shifted.to(student_logits.device), cfg.kd)
            (loss / cfg.gradient_accumulation_steps).backward()
            _sync()
            cur["time"] += time.perf_counter() - t0
            if not dtypes:
                dtypes = {"student_logits": str(student_logits.dtype),
                          "teacher_logits": None if tlog is None else str(tlog.dtype),
                          "loss": str(loss.dtype), "lm_head_hook": dict(hook_seen),
                          "autocast_enabled_in_loop": bool(torch.is_autocast_enabled())}
            cur["micro"].append({k: comp[k] for k in ("sft_loss", "kd_loss", "total_loss")})
            if diag is not None:
                cur["diag"] = diag
            del student_logits, tlog, loss
            accum += 1

            if accum == cfg.gradient_accumulation_steps:
                grads = [p.grad for p in params if p.grad is not None]
                gnorm = math.sqrt(sum(float(g.float().pow(2).sum()) for g in grads))
                g_nonfinite = int(sum(int((~torch.isfinite(g)).sum()) for g in grads))
                _sync()
                t0 = time.perf_counter()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                _sync()
                cur["time"] += time.perf_counter() - t0
                accum = 0
                step += 1
                if step == 1:
                    st = optimizer.state[params[0]]
                    base = next((m for m in student.modules()
                                 if type(m).__module__.startswith("bitsandbytes") and "4bit" in type(m).__name__), None)
                    dtypes.update({
                        "adapter_param": sorted({str(p.dtype) for p in params}),
                        "adapter_grad": sorted({str(g.dtype) for g in grads}),
                        "adamw_exp_avg": str(st["exp_avg"].dtype), "adamw_exp_avg_sq": str(st["exp_avg_sq"].dtype),
                        "base_layer_class": type(base).__name__ if base is not None else None,
                        "base_compute_dtype": str(getattr(base, "compute_dtype", None)),
                        "n_adapter_tensors": len(params), "n_adapter_params": int(sum(p.numel() for p in params)),
                        "example_adapter_name": named[0][0],
                    })
                kds = [m["kd_loss"] for m in cur["micro"]]
                rec = {"step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0],
                       "micro": cur["micro"], "kd_mean": sum(kds) / len(kds),
                       "kd_nonfinite": sum(1 for v in kds if not math.isfinite(v)),
                       "grad_norm": gnorm, "grad_nonfinite": g_nonfinite,
                       "step_time_s": cur["time"], "peak_mib": _peaks(), "has_diag": "diag" in cur}
                if "diag" in cur:
                    rec["diag"] = cur["diag"]
                steps_out.append(rec)
                d = rec.get("diag", {}).get("logits", {})
                log(f"[{label}] step {step}/{n_steps} kd {rec['kd_mean']:.4f} gnorm {gnorm:.3f} "
                    f"t {cur['time']:.1f}s peak {['%.0f' % x for x in rec['peak_mib']]}"
                    + (f" | underflow {d.get('teacher_prob_underflow_frac', 0):.3g} kdrel {d.get('kd_rel_diff', 0):.3g} "
                       f"cos_logit {d.get('grad_logits_cosine', 0):.5f} cos_adapter "
                       f"{rec['diag'].get('grad_adapter_kd', {}).get('cosine', float('nan')):.5f}" if d else ""))
                cur = {"micro": [], "time": 0.0}
                _peak_reset()
                if step >= n_steps:
                    done = True
                    break
        if done:
            break
    if handle is not None:
        handle.remove()
    return {"dtypes": dtypes, "steps": steps_out, "total_steps_full_run": total_steps}


def summarize(steps: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [s for s in steps if not s["has_diag"]]
    diag = [s["diag"]["logits"] for s in steps if s.get("diag", {}).get("logits")]
    ad = [s["diag"]["grad_adapter_kd"] for s in steps if s.get("diag", {}).get("grad_adapter_kd")]

    def mean(xs):
        xs = [x for x in xs if x is not None and math.isfinite(x)]
        return sum(xs) / len(xs) if xs else None

    out = {
        "n_steps": len(steps),
        "kd_nonfinite_microbatches": sum(s["kd_nonfinite"] for s in steps),
        "grad_nonfinite_entries": sum(s["grad_nonfinite"] for s in steps),
        "step_time_s_mean_clean": mean([s["step_time_s"] for s in clean]),
        "peak_mib_max_clean": [max(s["peak_mib"][d] for s in clean) for d in range(len(clean[0]["peak_mib"]))] if clean else None,
        "kd_by_10": {s["step"]: s["kd_mean"] for s in steps if s["step"] % 10 == 0},
    }
    for k in ("teacher_prob_underflow_frac", "teacher_mass_on_underflowed_per_position", "teacher_prob_zero_frac_low",
              "teacher_prob_zero_frac_fp32", "kl_term_zero_frac_low", "kl_term_zero_frac_fp32", "kd_rel_diff",
              "kl_position_absdiff_mean", "grad_logits_cosine", "grad_logits_norm_ratio",
              "grad_logits_zero_where_fp32_nonzero_frac"):
        out[f"diag_mean_{k}"] = mean([d.get(k) for d in diag])
    for k in ("kl_position_nonfinite_low_allpos", "kl_position_negative_low", "kl_term_nonfinite_low"):
        out[f"diag_sum_{k}"] = sum(d.get(k, 0) for d in diag)
    out["diag_mean_grad_adapter_cosine"] = mean([a["cosine"] for a in ad])
    out["diag_min_grad_adapter_cosine"] = min((a["cosine"] for a in ad), default=None)
    out["diag_mean_grad_adapter_norm_ratio"] = mean([a["norm_ratio"] for a in ad])
    return out


def env_versions() -> dict[str, Any]:
    import platform

    import torch
    v = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "gpus": [torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())],
         "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else None}
    for mod in ("unsloth", "unsloth_zoo", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            v[mod] = f"unavailable: {type(e).__name__}"
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--diag-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="diagnostics")
    ap.add_argument("--work-dir", default="/kaggle/working/d1_work")
    args = ap.parse_args()

    os.environ["ADBENCH_SEED"] = str(args.seed)
    import unsloth  # noqa: F401  (must be imported before transformers/peft, as in training)
    import torch

    from adbench.data.prepare import read_jsonl
    from adbench.harness.tools import build_glaive_registry
    from adbench.training.train import (
        REPO_ROOT, format_training_example, free_gpu_memory, load_experiment_config, load_student, load_teacher,
        resolve_training_config, train_condition,
    )

    if torch.cuda.device_count() < 2:
        raise SystemExit(f"Needs 2 GPUs (teacher on GPU 1), found {torch.cuda.device_count()}.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"precision_{args.setting}_seed{args.seed}.json"
    t_start = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t_start:7.0f}s] {msg}", flush=True)

    student_key, cond16, cond32, needs_anchor = SETTINGS[args.setting]
    exp = load_experiment_config(REPO_ROOT / "configs" / "experiment.yaml")
    models = load_experiment_config(REPO_ROOT / "configs" / "models.yaml")
    cfg16 = resolve_training_config(exp, cond16)
    cfg32 = resolve_training_config(exp, cond32) if cond32 else replace(cfg16, kd=replace(cfg16.kd, fp32=True))
    if cfg32.kd.fp32 is not True or cfg16.kd.fp32 is not False:
        raise SystemExit("fp16/fp32 configs resolved wrongly.")
    a, b = asdict(cfg16), asdict(cfg32)
    diff = {k for k in a if a[k] != b[k] and k not in ("condition", "checkpoint_dir")}
    diff |= {f"kd.{k}" for k in a["kd"] if a["kd"][k] != b["kd"][k]}
    diff.discard("kd")
    if diff != {"kd.fp32"}:
        raise SystemExit(f"fp16 and fp32 configs differ in more than kd.fp32: {sorted(diff)}")

    result: dict[str, Any] = {
        "setting": args.setting, "seed": args.seed, "student_key": student_key, "conditions": [cond16, cond32 or f"{cond16}+kd_fp32"],
        "config": {k: v for k, v in a.items() if k not in ("checkpoint_dir",)}, "steps_requested": args.steps,
        "diag_every": args.diag_every, "env": env_versions(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result["config"]["checkpoint_dir"] = None

    train_path = REPO_ROOT / "data" / "splits" / "train.jsonl"
    work = Path(args.work_dir)
    if needs_anchor:
        anchor_dir = work / f"anchor_sft_seed{args.seed}"
        if not (anchor_dir / "adapter_config.json").exists():
            log("training the SFT anchor (full 3-epoch sft_only run, as third_pair_worker does)")
            t0 = time.time()
            train_condition("sft_only", exp, models, glaive_train_path=train_path,
                            checkpoint_dir_override=anchor_dir, student_key=student_key)
            result["anchor_sft_train_minutes"] = (time.time() - t0) / 60
            free_gpu_memory()
        teacher_key = cfg16.teacher_key
        models = {**models, teacher_key: {**models[teacher_key], "hf_id": str(anchor_dir)}}

    log(f"loading student {models[student_key]['hf_id']} (seed {cfg16.seed}) and teacher {models[cfg16.teacher_key]['hf_id']}")
    student, tokenizer = load_student(models, seed=cfg16.seed, student_key=student_key)
    teacher = load_teacher(models, cfg16.teacher_key)
    result["teacher_hf_id"] = models[cfg16.teacher_key]["hf_id"] if not needs_anchor else "student SFT checkpoint (seed-matched)"
    result["teacher_device"] = str(next(teacher.parameters()).device)
    records = read_jsonl(train_path)
    registry = build_glaive_registry()
    examples = [format_training_example(r, tokenizer, registry) for r in records]
    lens = sorted(len(e["input_ids"]) for e in examples)
    vocab = student.get_output_embeddings().weight.shape[0]
    result["data"] = {"n_examples": len(examples), "len_median": lens[len(lens) // 2], "len_max": lens[-1], "vocab": vocab,
                      "fp32_logit_tensor_mib_at_median_len": cfg16.per_device_train_batch_size * lens[len(lens) // 2] * vocab * 4 / 2**20}

    params = [p for p in student.parameters() if p.requires_grad]
    init = [p.detach().clone() for p in params]
    finals = {}
    for tag, cfg in (("fp16", cfg16), ("fp32", cfg32)):
        with torch.no_grad():
            for p, p0 in zip(params, init):
                p.copy_(p0)
        log(f"replay {tag}: {args.steps} optimizer steps")
        r = replay(student, teacher, examples, cfg, tokenizer.pad_token_id, args.steps, args.diag_every, f"{args.setting}/{tag}", log)
        r["summary"] = summarize(r["steps"])
        result[tag] = r
        finals[tag] = [p.detach().float().clone() for p in params]
        out_path.write_text(json.dumps(result, indent=1))  # after each replay, so a crash keeps the first
        log(f"replay {tag} done: {json.dumps(r['summary'])[:600]}")

    d16 = [f - i.float() for f, i in zip(finals["fp16"], init)]
    d32 = [f - i.float() for f, i in zip(finals["fp32"], init)]
    diff_norm = math.sqrt(sum(float(((x - y) ** 2).sum()) for x, y in zip(finals["fp16"], finals["fp32"])))
    upd32 = math.sqrt(sum(float((y ** 2).sum()) for y in d32))
    result["adapter_after_replay"] = {"update_cosine_fp16_vs_fp32": flat_cosine(d16, d32),
                                      "distance_fp16_fp32_over_fp32_update_norm": diff_norm / max(upd32, 1e-30)}
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result["wall_minutes"] = (time.time() - t_start) / 60
    out_path.write_text(json.dumps(result, indent=1))
    log(f"wrote {out_path}")
    del student, teacher
    free_gpu_memory()


if __name__ == "__main__":
    main()
