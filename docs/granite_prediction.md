# Prediction recorded before the Granite teacher runs

The paper states that its prediction for the third model family was committed before any distillation
run from that family's teacher started. The commit lives in the authors' development history
(this public repository was created from the final state, without that history):

- **Commit:** `11134320a77ff407546cbb00825dda56857e8b7d` (short `1113432`)
- **Date:** 5 October 2026, 14:13:36 +0300
- **Message:** "Contributions paragraph by type (knowledge, method, testable account); Granite prediction recorded before the run"

Text added by that commit to the experiment log, verbatim:

> **Pre-registered prediction (recorded 2026-10-05, before `distilled_granite_fp32` ran):** the
> Granite-3.3-8B teacher scores 36.0% on chains 3+5, below Granite-2B SFT (67.6%), so under the
> reference-competence account Granite Distilled (fp32) falls below Granite SFT.

**Outcome (paper, Table V):** Granite Distilled (fp32) − SFT = −8.9 points [−24.4, +6.2], not significant:
the predicted direction held, without significance.
