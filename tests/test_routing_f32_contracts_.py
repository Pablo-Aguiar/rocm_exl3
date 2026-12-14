"""Contract checks for native v1.7.2 ext.routing_gemv_f32 operand rejections
that upstream tests/kernels/routing/test_routing_std_f32.py does not cover."""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@torch.inference_mode()
def test_routing_gemv_f32_rejections():
    dev = torch.device("cuda:0")
    hdim, E = 256, 32
    y = torch.zeros((2, hdim), dtype=torch.half, device=dev)
    gate_t = torch.zeros((E, hdim), dtype=torch.half, device=dev)
    scores = torch.empty((2, E), dtype=torch.float, device=dev)

    # Non-contiguous hidden, gate_t, and scores must be rejected
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.routing_gemv_f32(y.T, gate_t, scores)
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.routing_gemv_f32(y, gate_t.T, scores)
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.routing_gemv_f32(
            torch.zeros((E, hdim), dtype=torch.half, device=dev),
            gate_t,
            torch.zeros((E, E), dtype=torch.float, device=dev).T,
        )

    # Non-2D gate_t must be rejected
    with pytest.raises(RuntimeError, match="gate_t must be"):
        ext.routing_gemv_f32(y, gate_t.unsqueeze(0), scores)

    # Element-count mismatch between hidden and scores for the given gate_t must be rejected
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ext.routing_gemv_f32(
            torch.zeros((3, hdim), dtype=torch.half, device=dev),
            gate_t,
            scores,
        )
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ext.routing_gemv_f32(
            torch.zeros((2, hdim // 2), dtype=torch.half, device=dev),
            gate_t,
            scores,
        )

    # Odd hidden dimension must be rejected
    with pytest.raises(RuntimeError, match="even"):
        ext.routing_gemv_f32(
            torch.zeros((2, hdim + 1), dtype=torch.half, device=dev),
            torch.zeros((E, hdim + 1), dtype=torch.half, device=dev),
            scores,
        )
