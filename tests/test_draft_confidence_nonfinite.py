"""
DraftConfidenceCalibrator with non-finite scores. A drafter that produces NaN logits yields a NaN
confidence; estimate() and add_label() used to raise in math.floor ("cannot convert float NaN to
integer") from inside Generator.iterate(), outside the per-job error containment, which latched
AsyncGenerator.error and failed every later request until restart.
"""
import math
import pytest
import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator

pytestmark = pytest.mark.nogpu


def _trained():
    cal = DraftConfidenceCalibrator(0.6, burn_in = 16.0, min_count = 4.0)
    for i in range(64):
        cal.add_label(3.5, i % 4 != 0)
        cal.add_label(0.5, i % 4 == 0)
    return cal


def test_estimate_nonfinite_is_zero():
    cal = _trained()
    for v in (math.nan, math.inf, -math.inf):
        assert cal.estimate(v) == 0.0
    assert cal.estimate(3.5) == 0.75
    assert cal.nonfinite == 3


def test_add_label_nonfinite_is_dropped():
    cal = _trained()
    total, bins = cal.total, {k: list(v) for k, v in cal.bins.items()}
    for v in (math.nan, math.inf, -math.inf):
        cal.add_label(v, True)
    assert cal.total == total and cal.bins == bins
    assert math.isfinite(cal.threshold())


def test_estimate_during_burn_in():
    cal = DraftConfidenceCalibrator(0.6)
    assert cal.estimate(1.0) == 1.0         # no statistics yet: drafting keeps full windows
    assert cal.estimate(math.nan) == 0.0    # except past a non-finite score


def test_block_draft_confidence():
    cal = DraftConfidenceCalibrator(0.6)
    for value in (math.nan, math.inf, -math.inf):
        assert cal.block_window(torch.tensor([[value, 3.5]])) == 0
        assert cal.block_window(torch.tensor([[3.5, value]])) == 1
        assert cal.block_window(torch.tensor([[value, 3.5], [3.5, 3.5]])) == 2
    assert _trained().block_window(torch.tensor([[3.5, 0.5]])) == 1
