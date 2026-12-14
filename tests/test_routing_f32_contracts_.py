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

    # Non-contiguous hidden, gate_t, and scores (with matching logical shapes) must be rejected
    y_nc = torch.zeros((2, hdim * 2), dtype=torch.half, device=dev)[:, ::2]
    gate_t_nc = torch.zeros((E, hdim * 2), dtype=torch.half, device=dev)[:, ::2]
    scores_nc = torch.zeros((2, E * 2), dtype=torch.float, device=dev)[:, ::2]
    assert not y_nc.is_contiguous() and not gate_t_nc.is_contiguous() and not scores_nc.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.routing_gemv_f32(y_nc, gate_t, scores)
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.routing_gemv_f32(y, gate_t_nc, scores)
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.routing_gemv_f32(y, gate_t, scores_nc)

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

    # Odd hidden dimension and 2-byte misaligned operands must be rejected
    with pytest.raises(RuntimeError, match="even"):
        ext.routing_gemv_f32(
            torch.zeros((2, hdim + 1), dtype=torch.half, device=dev),
            torch.zeros((E, hdim + 1), dtype=torch.half, device=dev),
            scores,
        )
    y_unaligned = torch.zeros((2 * hdim + 1,), dtype=torch.half, device=dev)[1:].view(2, hdim)
    gate_unaligned = torch.zeros((E * hdim + 1,), dtype=torch.half, device=dev)[1:].view(E, hdim)
    assert y_unaligned.is_contiguous() and (y_unaligned.data_ptr() & 3) != 0
    assert gate_unaligned.is_contiguous() and (gate_unaligned.data_ptr() & 3) != 0
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        ext.routing_gemv_f32(y_unaligned, gate_t, scores)
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        ext.routing_gemv_f32(y, gate_unaligned, scores)
