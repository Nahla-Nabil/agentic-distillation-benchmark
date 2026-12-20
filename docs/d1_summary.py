"""Summary of D1 (scripts/precision_diag.py, Kaggle kernel nahlanabil/d1-precision-diagnostics-finetune,
run 2026-12-13) from results/diagnostics/precision_*_seed0.json. Run from the repo root."""
import json

S = ("qwen4b_distilled", "olmo7b_base_anchored", "olmo7b_sft_anchored")
D = {s: json.load(open(f"results/diagnostics/precision_{s}_seed0.json")) for s in S}
e = D[S[0]]["env"]
print("env:", {k: e[k] for k in ("torch", "cuda", "unsloth", "unsloth_zoo", "transformers", "peft", "bitsandbytes", "gpus", "bf16_supported")})
print("dtypes (identical in all settings):", {k: v for k, v in D[S[0]]["fp16"]["dtypes"].items() if k not in ("loss", "n_adapter_tensors", "n_adapter_params", "example_adapter_name")})
print("loss scalar dtype: fp16 setting", D[S[0]]["fp16"]["dtypes"]["loss"], "| fp32 setting", D[S[0]]["fp32"]["dtypes"]["loss"])

print("\nsetting | traj | KD@10 -> KD@80 | nonfinite KD / grad | step s | peak MiB GPU0/GPU1 | underflow frac | mass lost/pos | kd16-kd32 mean")
for s in S:
    for t in ("fp16", "fp32"):
        r = D[s][t]; sm = r["summary"]; kb = sm["kd_by_10"]
        diags = [x["diag"]["logits"] for x in r["steps"] if x.get("diag", {}).get("logits")]
        dv = sum(d["kd_low"] - d["kd_fp32"] for d in diags) / len(diags)
        print(f"{s:21s} {t} | {kb['10']:.3f} -> {kb['80']:.3f} | {sm['kd_nonfinite_microbatches']} / {sm['grad_nonfinite_entries']} | "
              f"{sm['step_time_s_mean_clean']:.2f} | {sm['peak_mib_max_clean'][0]:.0f}/{sm['peak_mib_max_clean'][1]:.0f} | "
              f"{sm['diag_mean_teacher_prob_underflow_frac']:.3f} | {sm['diag_mean_teacher_mass_on_underflowed_per_position']:.1e} | {dv:+.4f}")

print("\nKD-gradient agreement (adapters) on identical logits, binned by the true (fp32) KD at that step; step 1 excluded")
for s in S:
    rows = [(x["diag"]["logits"]["kd_fp32"], x["diag"]["grad_adapter_kd"]) for t in ("fp16", "fp32")
            for x in D[s][t]["steps"] if x["step"] > 1 and x.get("diag", {}).get("logits")]
    for lo, hi in ((0, 0.05), (0.05, 0.3), (0.3, 99)):
        b = [a for k, a in rows if lo <= k < hi]
        if b:
            print(f"  {s:21s} KD in [{lo}, {hi}): n={len(b):2d} cosine mean {sum(a['cosine'] for a in b)/len(b):.3f} "
                  f"min {min(a['cosine'] for a in b):.3f}; norm ratio fp16/fp32 {min(a['norm_ratio'] for a in b):.2f}-{max(a['norm_ratio'] for a in b):.2f}")
for s in ("olmo7b_base_anchored",):
    a = D[s]["fp16"]["steps"][0]["diag"]["grad_adapter_kd"]
    print(f"  {s} step 1 (student = reference, true KD gradient 0): cosine {a['cosine']:+.3f}, fp16 norm {a['norm_ratio']:.1f}x fp32")

print("\nadapter update after 80 steps, fp16 vs fp32 replay (same init, same batches):")
for s in S:
    a = D[s]["adapter_after_replay"]
    print(f"  {s:21s} cosine {a['update_cosine_fp16_vs_fp32']['cosine']:.2f}, |fp16-fp32| / |fp32 update| {a['distance_fp16_fp32_over_fp32_update_norm']:.2f}")
print(f"\nOLMo-7B SFT anchor (240 steps, incl. model load): {D['olmo7b_sft_anchored']['anchor_sft_train_minutes']:.1f} min")
print("data:", {s: D[s]["data"] for s in S})
