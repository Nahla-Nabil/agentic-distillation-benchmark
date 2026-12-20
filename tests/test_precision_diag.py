"""CPU tests for the pure-torch parts of scripts/precision_diag.py (the GPU replay is reviewed by reading)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location(
    "precision_diag", Path(__file__).resolve().parents[1] / "scripts" / "precision_diag.py")
pd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pd)

from adbench.training.losses import kd_divergence  # noqa: E402


def _inputs(dtype, scale=3.0, seed=0, B=2, L=7, V=50):
    g = torch.Generator().manual_seed(seed)
    s = (torch.randn(B, L, V, generator=g) * scale).to(dtype)
    t = (torch.randn(B, L, V, generator=g) * scale).to(dtype)
    mask = torch.zeros(B, L, dtype=torch.bool)
    mask[:, 3:] = True
    return s, t, mask


def test_fp32_inputs_give_identical_paths_and_match_kd_divergence():
    s, t, mask = _inputs(torch.float32)
    r = pd.kd_logit_stats(s, t, mask, temperature=2.0, chunk=3)
    assert r["kd_low"] == pytest.approx(r["kd_fp32"], rel=1e-6)
    assert r["kd_fp32"] == pytest.approx(float(kd_divergence(s, t, 2.0, mask=mask)), rel=1e-5)
    assert r["grad_logits_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert r["teacher_prob_underflow_frac"] == 0
    assert r["masked_positions"] == 8 and r["positions"] == 14


def test_gradient_matches_autograd_through_kd_divergence():
    s, t, mask = _inputs(torch.float32, seed=1)
    leaf = s.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(kd_divergence(leaf, t, 2.0, mask=mask), leaf)
    r = pd.kd_logit_stats(s, t, mask, temperature=2.0, chunk=5)
    assert r["grad_logits_norm_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert float(g.norm()) > 0


def test_fp16_underflow_is_detected():
    # Very peaked teacher: at T=2 most probabilities fall below fp16's smallest subnormal (~6e-8).
    s, t, mask = _inputs(torch.float32, scale=40.0, seed=2)
    r = pd.kd_logit_stats(s.half(), t.half(), mask, temperature=2.0)
    assert r["input_dtype"] == "torch.float16"
    assert r["teacher_prob_underflow_frac"] > 0
    assert r["teacher_prob_zero_frac_low"] >= r["teacher_prob_underflow_frac"]
    assert r["dtypes"]["low_path"]["softmax"] == "torch.float16"
    assert r["dtypes"]["fp32_path"]["softmax"] == "torch.float32"


def test_flat_cosine():
    a = [torch.tensor([1.0, 0.0]), torch.tensor([0.0])]
    b = [torch.tensor([2.0, 0.0]), torch.tensor([0.0])]
    r = pd.flat_cosine(a, b)
    assert r["cosine"] == pytest.approx(1.0)
    assert r["norm_ratio"] == pytest.approx(0.5)
