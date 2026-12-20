<div align="center">

<img src="docs/img/headers/cover.svg" width="100%" alt="Reference-Model Competence and Numerical Precision Are Associated with Whether Knowledge Distillation Helps Small Tool-Using Language Models: Evidence from Five Teacher–Student Pairs. IEEE SCIBT 2027, Muscat, Oman. Arab Open University, Kingdom of Bahrain.">

# Agentic Distillation Benchmark

**When does knowledge distillation help small language models call tools in multi-step chains?**

[![Paper](https://img.shields.io/badge/📄_Paper-PDF-2a78d6)](paper/latex/main.pdf)
[![Supplementary](https://img.shields.io/badge/📎_Supplementary-PDF-e0569a)](paper/supplementary/supplementary.pdf)
[![SCIBT 2027](https://img.shields.io/badge/IEEE_SCIBT_2027-accepted-008300)](https://scibt2027.aou.edu.om/)

![Python](https://img.shields.io/badge/Python-3.12-2a78d6?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-e0569a?logo=pytorch&logoColor=white)
![Unsloth](https://img.shields.io/badge/Unsloth-QLoRA%204--bit-008300)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-184f95?logo=huggingface&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-2×%20T4-2a78d6?logo=kaggle&logoColor=white)
![Tests](https://img.shields.io/badge/tests-496%20passing-008300)
![License](https://img.shields.io/badge/license-MIT-e0569a)

*Five teacher–student pairs · three model families · 47 Holm-corrected contrasts*

[At a glance](#glance) · [Takeaways](#takeaways) · [Study design](#design) · [Results](#results) · [Additional analyses](#analyses) ·
[Stack](#stack) · [Repository](#repo) · [Scope](#scope) · [Authors and citation](#cite)

</div>

<a name="glance"></a>
<img src="docs/img/headers/glance.svg" width="100%" alt="At a glance">

Knowledge distillation (KD) is a common way to teach small models to use tools. This project asks
**where its advantage over supervised fine-tuning (SFT) comes from**: the teacher's knowledge, or
the distillation term holding the student close to a reference model. Then it asks **when that
advantage holds**.

> **Main finding.** Whether distillation helped followed the **competence of the reference model on
> the task**: a reference that already performs multi-step tool use protects the student, and one
> that cannot holds it back. **The numerical precision of the distillation term** also changed the
> result for one family.

The nine distillation variants behind the paper's competence analysis (chains of 3 and 5 calls,
KD term in fp32 where it was run):

| | Reference competence | Distillation − SFT (points) |
|---|:---:|:---:|
| 🔵 Qwen3-4B + Qwen3-14B teacher | 93.3 % | +17.6 in fp32 · **+26.7** in fp16 (adjusted *p* = .004) |
| 🔵 Qwen3-4B self-distilled | 73.3 % | +6.1 |
| 🌸 Granite-2B anchored to its own SFT checkpoint | 67.6 % | +7.6 (above SFT on all 3 seeds) |
| 🔵 Qwen3-1.7B self-distilled | 41.3 % | +0.4 |
| 🌸 Granite-2B + Granite-8B teacher | 36.0 % | −8.9 |
| 🟢 OLMo-2-7B anchored to its own SFT checkpoint | 29.3 % | +4.9 (above SFT on all 3 seeds) |
| 🌸 Granite-2B self-distilled | 6.7 % | **−53.3** (adjusted *p* = .002) |
| 🟢 OLMo-2-7B + OLMo-2-13B teacher | 0.0 % | −18.2 |
| 🟢 OLMo-2-7B self-distilled | 0.0 % | **−29.3** (adjusted *p* = .002) |

Across the nine variants the difference from SFT rose with the reference model's success
(descriptive Spearman ρ = 0.88; 0.75 to 0.94 with any one family left out). The cleanest evidence
holds the student fixed: anchoring OLMo-2-7B and Granite-2B to their own SFT checkpoints instead of
their base models raised success by **34.2** and **60.9** points (exploratory, adjusted *p* = .002).

<p align="center">
  <img src="docs/img/fig_competence.png" width="49%" alt="Effect of distillation against reference competence">
  <img src="docs/img/fig_precision.png" width="49%" alt="Same seeds with the KD term in fp16 and fp32">
</p>
<p align="center"><sub><b>Left:</b> each variant's difference from SFT (95 % CI) against the reference
model's own success (in brackets). <b>Right:</b> the same seeds trained with the KD term in fp16 (filled)
and fp32 (open); tick: SFT. With fp32, OLMo-2-7B anchored to a competent reference goes from 8.0 % to 34.2 %.</sub></p>

<a name="takeaways"></a>
<img src="docs/img/headers/takeaways.svg" width="100%" alt="Practical takeaways">

| | Takeaway | Evidence in the paper |
|:---:|---|---|
| 1️⃣ | **Score the reference model on the target task before distilling.** A teacher or anchor that cannot do the task holds the student back. | References at 0–7 % on long chains left students 18 to 53 points below SFT; a competent reference of the same model raised success by 34 to 61 points. |
| 2️⃣ | **On GPUs without bfloat16 (e.g. NVIDIA T4), compute the distillation term in fp32.** It is cheap. | The anchored OLMo-2-7B student reached 8.0 % with the term in fp16 and 34.2 % in fp32; the fp32 term cost 1–3 % step time and 1.0–1.4 GiB. |
| 3️⃣ | **Do not assume distillation beats SFT; compare against a well-tuned SFT.** | Six-epoch SFT was as good as the anchored students (differences −7.1 and +14.7, not significant). |
| 4️⃣ | **With a competent teacher, distillation also stabilises training across seeds.** | Qwen3-4B: seed-to-seed SD of 3.3 points for Distilled against 14.9 for SFT. |

<a name="design"></a>
<img src="docs/img/headers/design.svg" width="100%" alt="Study design">

```mermaid
flowchart LR
    D[("Glaive function-calling v2<br/>640 single-call examples<br/>8 training tools")]:::data
    D --> SFT["SFT<br/>cross-entropy"]:::sft
    D --> KD["Distilled<br/>0.5 CE + 0.5 KL<br/>larger teacher"]:::kd
    D --> SD["Self-distilled<br/>0.5 CE + 0.5 KL<br/>frozen copy of the student"]:::self
    D --> SA["SFT-anchored<br/>0.5 CE + 0.5 KL<br/>own SFT checkpoint"]:::self
    SFT & KD & SD & SA --> H{{"Multi-step harness<br/>chains of 1 / 3 / 5 calls<br/>tools never seen in training"}}:::eval
    H --> S["Crossed bootstrap<br/>seeds × templates<br/>Holm over 47 contrasts"]:::stats

    classDef data fill:#e8f1fc,stroke:#2a78d6,color:#0b0b0b
    classDef sft fill:#dfe8f5,stroke:#184f95,color:#0b0b0b
    classDef kd fill:#e3f3e3,stroke:#008300,color:#0b0b0b
    classDef self fill:#fbe6f0,stroke:#e0569a,color:#0b0b0b
    classDef eval fill:#fff6dc,stroke:#c98500,color:#0b0b0b
    classDef stats fill:#f1f0ec,stroke:#52514e,color:#0b0b0b
```

**Why self-distillation?** When the "teacher" is the student's own frozen copy, it carries no
knowledge from a stronger model, so whatever it adds over SFT comes from **anchoring alone**. The gap
between Distilled and Self-distilled bounds what the teacher's knowledge adds. **SFT-anchored** swaps
that frozen base for the student's own SFT checkpoint: the same model and size, but a competent reference.

#### Teacher–student pairs

| Family | Teacher | Student | Size ratio |
|---|---|---|:---:|
| 🔵 Qwen3 | Qwen3-14B | Qwen3-4B-Instruct-2507 (main pair) | 3.5× |
| 🔵 Qwen3 | Qwen3-8B | Qwen3-1.7B | 4.7× |
| 🌸 Granite 3.3 | Granite-3.3-8B-Instruct | Granite-3.3-2B-Instruct | 4× |
| 🟢 OLMo-2 | OLMo-2-13B-Instruct | OLMo-2-7B-Instruct | 1.9× |
| 🟢 OLMo-2 | OLMo-2-7B-Instruct | OLMo-2-1B-Instruct | 7× |

Every pair shares a tokenizer, checked to be identical (vocabulary, special tokens and token ids), as
logit-level KD requires. Every student is trained with 4-bit QLoRA (rank 16, all seven projections).

#### Evaluation harness

```mermaid
sequenceDiagram
    autonumber
    participant U as Task (template)
    participant M as Student model
    participant T as Tool registry
    U->>M: user request + tool schemas
    loop each step of a 1 / 3 / 5-call chain
        M->>T: <tool_call>{"name": ..., "arguments": ...}</tool_call>
        alt expected tool, executable arguments
            T-->>M: tool result (or an injected error, ~25 % of tasks)
        else wrong tool, malformed call, rejected arguments
            T-->>M: error message (up to 2 retries)
        end
    end
    M-->>U: task succeeds only if every step succeeds
```

- **Primary set:** 121 tasks over 6 unseen tools. **Primary endpoint: success on chains of 3 and 5.**
- **Extended set:** 158 tasks over 12 tools, used for no decision (confirmation). **BFCL** "simple" and "multiple" (100 each).
- No training tool, argument schema or multi-call chain appears in evaluation.
- Greedy decoding, 256 new tokens, 4,096-token context, reasoning mode disabled for hybrid Qwen3 models.

#### Statistics

- Crossed bootstrap over training seeds × task templates (20,000 resamples). Tasks are averaged within
  template and seed, so the template is the resampling unit.
- One Holm–Bonferroni family of **47 contrasts**; only contrasts with at least three shared seeds are
  tested. Intervals are nominal; later conditions are marked exploratory.
- Main pair: 10 seeds for SFT and Self-distilled, 5 for Distilled. Other experiments: 3 seeds.
- A prediction for the Granite teacher was committed (commit `1113432`, 5 October 2026; see [`docs/granite_prediction.md`](docs/granite_prediction.md)) **before** its run; its
  direction held, without significance.

<a name="results"></a>
<img src="docs/img/headers/results.svg" width="100%" alt="Results">

#### Main pair (Qwen3-14B → Qwen3-4B), chains 3+5 of the primary set

| Condition | Seeds | Success (%), mean (SD) |
|---|:---:|:---:|
| Base | 1 | 73.3 |
| SFT | 10 | 71.9 (14.9) · 66.7 on seeds 0–4 |
| SFT, one epoch / lr 5e-5 / both | 5 / 3 / 3 | 70.4 / 67.1 / 64.9 |
| Self-distilled, KD in fp16 / fp32 | 10 / 5 | 82.7 (3.7) / 72.8 (4.5) |
| **Distilled**, KD in fp16 / fp32 | 5 / 5 | **93.3 (3.3)** / 84.3 (4.4) |

- With the KD term in fp16, Distilled beat SFT by **+26.7** points (95 % CI [+10.1, +44.8], adjusted
  *p* = .004) and both lower-rate SFT recipes by +26.7 and +28.9 (adjusted *p* = .002). In fp32 the
  gain was +17.6 ([−0.8, +38.4], not significant).
- On the pooled task sets, self-distillation recovered an estimated **+8.9** points and the teacher
  added **+4.4** more (one-sided 95 % upper bound 8.2); neither part was significant after correction.
- On the extended set alone, Distilled exceeded SFT by +12.7 ([+2.2, +26.7], Holm-adjusted *p* = .016
  over five confirmation contrasts). Under a strict check that every argument value comes from the
  request or an earlier tool result, Distilled reached 86.4 % and SFT 64.3 %.

#### Across families

<p align="center"><img src="docs/img/fig_chains.png" width="95%" alt="Success by chain length per student"></p>
<p align="center"><sub>Success by chain length (mean over seeds): SFT (navy), Self-distilled (pink), Distilled (green). KD term in fp16 for Qwen3 and OLMo-2, in fp32 for Granite (its only setting).</sub></p>

- **Qwen3-1.7B:** the three objectives differed by at most 1.3 points.
- **Granite-2B (fp32):** self-distillation from a 6.7 % base fell 53.3 points below SFT; anchoring to the
  student's own SFT checkpoint reached 75.1 % against 67.6 % for SFT.
- **OLMo-2-1B:** every condition stayed at or below 0.4 % on long chains (the floor), so four of the
  five pairs inform the multi-step conclusion.
- **Compute-matched control:** six-epoch SFT (the student updates of SFT-anchored) reached 41.3 %
  (OLMo-2-7B) and 60.4 % (Granite); SFT-anchored differed from it by −7.1 and +14.7 points, neither
  significant. A competent anchor protects the student but does not beat SFT trained for as long.

#### Precision of the distillation term

On a T4 GPU (no bfloat16) the logits are fp16, and the KD term inherited that precision. Repeating
key runs with the term in fp32:

| Run (same seeds) | KD in fp16 | KD in fp32 | Change |
|---|:---:|:---:|:---:|
| 🟢 OLMo-2-7B, SFT-anchored | 8.0 % | **34.2 %** | +26.2 [+12.4, +41.3], adjusted *p* = .002 |
| 🟢 OLMo-2-7B, base-anchored | 4.0 % | 0.0 % | |
| 🔵 Qwen3-4B, Distilled | 93.3 % | 84.3 % | −9.1 [−19.2, −0.3] |
| 🔵 Qwen3-4B, Self-distilled | 83.2 % | 72.8 % | −10.4 [−24.0, +1.3] |

The two Qwen3-4B changes did not differ from each other (+1.3 [−13.6, +16.3]); the effect depended on
the condition, not on a family-wide shift. Why fp16 rounding harms one setting and not another remains open.

<a name="analyses"></a>
<img src="docs/img/headers/analyses.svg" width="100%" alt="Additional analyses">

Details of each analysis are in the [supplementary PDF](paper/supplementary/supplementary.pdf).

| Analysis | What it shows | Code |
|---|---|---|
| 🔁 **Precision replay** | The first 80 optimizer steps of three runs replayed with the KD term in fp16 and in fp32, from the same initial adapter and batches, in one fixed software environment. The OLMo-2-7B pattern reappeared (SFT-anchored KD loss 1.24 in fp16 vs 0.023 in fp32) with no non-finite value, so it is neither a library-version difference nor an overflow. The fp32 term cost 1–3 % step time and 1.0–1.4 GiB of memory | [`scripts/precision_diag.py`](scripts/precision_diag.py) |
| 📊 **Robustness of the competence association** | A bootstrap over students gives a median ρ of 0.81 [0.42, 0.98]; the direction holds with every family left out; no single task template moves a headline contrast by more than about 4 points | [`docs/camera_ready_stats.py`](docs/camera_ready_stats.py) |
| 📈 **Distillation-loss curves** | With the KD term in fp16 every OLMo-2-7B run's distillation loss rose during training; in fp32 it fell, on every seed | [`docs/camera_ready_curves.py`](docs/camera_ready_curves.py) |
| 🧩 **Failure types** | Most failures are a wrong tool for the step or a final answer given too early, not broken JSON; one transcript shows a call the harness accepts but a strict value check rejects | [`docs/camera_ready_examples.py`](docs/camera_ready_examples.py) |

<a name="stack"></a>
<img src="docs/img/headers/stack.svg" width="100%" alt="Tools and technologies">

| Area | Stack |
|---|---|
| **Models** | Qwen3 (1.7B, 4B, 8B, 14B) · IBM Granite 3.3 (2B, 8B) · AI2 OLMo-2 (1B, 7B, 13B) |
| **Fine-tuning** | [Unsloth](https://github.com/unslothai/unsloth) 4-bit QLoRA · LoRA r16/α16 on all 7 projections · PyTorch · Transformers · PEFT · bitsandbytes |
| **Losses** | Cross-entropy · temperature-softened KL distillation (T = 2) · optional fp32 KD term (`training.kd.fp32`) |
| **Data** | `glaiveai/glaive-function-calling-v2` via 🤗 Datasets · BFCL |
| **Compute** | 2× NVIDIA T4 (Kaggle); resumable two-GPU workers |
| **Statistics** | NumPy / pandas crossed bootstrap · Holm–Bonferroni correction · SciPy |
| **Figures and paper** | Matplotlib (colour-blind-checked palette) · LaTeX (IEEEtran) |
| **Quality** | 496 CPU-only unit tests (pytest) · every GPU path reviewed by reading |

<a name="repo"></a>
<img src="docs/img/headers/repo.svg" width="100%" alt="Repository and reproducing">

```
configs/          models.yaml (pairs, LoRA) · data.yaml · experiment.yaml (conditions, sweeps)
src/adbench/
  data/           Glaive filtering and split (prepare.py)
  harness/        tool registries, synthetic task generation, the run-a-task loop
  training/       train.py (every condition via --condition) · losses.py (SFT / KD, fp32 option)
  evaluation/     run_eval.py, metrics.py, bfcl.py and resumable two-GPU workers
  pipeline_state.py  resumable stages persisted to a Hugging Face repo
scripts/          precision_diag.py (precision replay)
notebooks/        Kaggle pipelines 09-25 (main pair, extended set, BFCL, ablations, pairs 2-5, precision replay)
paper/            latex/ (paper) · supplementary/ · figures/ (and their script)
results/          diagnostics/ (precision replay output)
docs/             statistics and analysis scripts with their outputs
tests/            496 unit tests, CPU only
```

**Local, CPU only** (harness, losses, configs, worker bookkeeping, statistics):
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m pytest tests -q
```

**GPU:** the notebooks run the training and evaluation on two NVIDIA T4 GPUs (Kaggle). Each stage is
resumable, so a stopped run continues instead of restarting.

**Statistics of record:** [`docs/final_stats_r8.py`](docs/final_stats_r8.py) (all 47 contrasts);
[`paper/figures/make_figures.py`](paper/figures/make_figures.py) rebuilds the figures.

<a name="scope"></a>
<img src="docs/img/headers/scope.svg" width="100%" alt="Scope and limits">

- Training data are single-call examples; multi-step ability is evaluated, not trained.
- Tasks are template-generated. The harness checks tool choice and that a call executes, not argument
  values; BFCL compares names and values with its reference answers; the strict value check covers the
  main pair only.
- The competence association is descriptive: nine variants from four students and three families.
- The fp32 repeats cover five seeds for Qwen3-4B and three for OLMo-2-7B and Granite; later conditions
  are exploratory.
- A label-smoothing control ran on two seeds with conflicting results and is reported as inconclusive.

<a name="cite"></a>
<img src="docs/img/headers/cite.svg" width="100%" alt="Authors, citation and license">

| Author | Role | Affiliation |
|---|---|---|
| **Nahla Nabil Skaik** | ✦ **First author and presenting author** | Faculty of Computer Studies, Arab Open University, Kingdom of Bahrain |
| Ghadeer Nabil Skaik | Co-author | Faculty of Computer Studies, Arab Open University, Kingdom of Bahrain |
| Hasan Ali Razzaqi | Co-author | Faculty of Computer Studies, Arab Open University, Kingdom of Bahrain |

**Conference:** 2027 International Conference on Smart Computing and Intelligent Business Technologies
(IEEE SCIBT 2027), Track 1: Artificial Intelligence & Computational Intelligence. Hosted by the Arab Open
University, Oman, in Muscat, 17–18 March 2027.

N. N. Skaik, G. N. Skaik and H. A. Razzaqi, "Reference-Model Competence and Numerical Precision Are
Associated with Whether Knowledge Distillation Helps Small Tool-Using Language Models: Evidence from
Five Teacher–Student Pairs," accepted at the IEEE International Conference on Smart Computing and
Intelligent Business Technologies (SCIBT 2027), Muscat, Oman, March 2027. Faculty of Computer Studies,
Arab Open University, Kingdom of Bahrain.

```bibtex
@inproceedings{skaik2027distillation,
  author    = {Skaik, Nahla Nabil and Skaik, Ghadeer Nabil and Razzaqi, Hasan Ali},
  title     = {Reference-Model Competence and Numerical Precision Are Associated with Whether
               Knowledge Distillation Helps Small Tool-Using Language Models: Evidence from
               Five Teacher--Student Pairs},
  booktitle = {Proc. IEEE Int. Conf. Smart Computing and Intelligent Business Technologies (SCIBT)},
  year      = {2027},
  note      = {Accepted, to appear}
}
```

Code is MIT-licensed (see [LICENSE](LICENSE)). The dataset is Apache-2.0 and is fetched at prep time,
not redistributed. Model weights are subject to their own licenses on Hugging Face.
