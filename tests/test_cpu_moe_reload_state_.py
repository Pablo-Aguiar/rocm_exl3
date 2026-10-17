"""
CPU MoE offload across unload() + load() of the same config (turboderp 677a1bda, 6584919d).

MoeCpuHost is kept on config.moe_cpu_hosts and reused by the next load. shutdown() must leave the
hand-off sequence state as a new host has it: the next worker starts from zeroed flags, and a
stale slot_last_seq makes the first submit wait for a sequence number that is never written (the
first forward after a reload did not return). cpu_unload() must drop the module's host reference,
or _autosplit_worst_case() asks the next worker for an old layer index (IndexError, or another
layer's sizes). No GPU, model or worker process needed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace as NS
from exllamav3.model.moe_cpu_host import MoeCpuHost
from exllamav3.modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU

SEQ_FIELDS = ("seq", "wseq", "next_slot", "next_wslot", "slot_last_seq", "wslot_prev_seq")


def _config():
    return NS(directory = "/nonexistent", infer_params = NS(moe_cpu_offload_assigned = {"text": 1}))


def _seq_state(host):
    return {f: getattr(host, f) for f in SEQ_FIELDS}


def test_shutdown_resets_handoff_sequence_state():
    config = _config()
    fresh = _seq_state(MoeCpuHost(config))
    host = MoeCpuHost(config)
    # State as an earlier worker leaves it after some traffic
    host.seq, host.wseq = 100, 50
    host.next_slot, host.next_wslot = 3, 1
    host.slot_last_seq[0], host.wslot_prev_seq[0] = 99, 49
    host.shutdown()
    assert _seq_state(host) == fresh
    assert not host.started


def test_shutdown_is_idempotent():
    host = MoeCpuHost(_config())
    host.shutdown()
    host.shutdown()
    assert _seq_state(host) == _seq_state(MoeCpuHost(_config()))


def test_cpu_unload_drops_host_reference():
    config = _config()
    host = MoeCpuHost(config)
    module = NS(cpu_split_first = None, cpu_offload = True, cpu_host = host, config = config,
                cpu_component = "text", cpu_layer_idx = 0)
    BlockSparseMLP_CPU.cpu_unload(module)
    assert module.cpu_offload is False
    assert module.cpu_host is None
    assert config.infer_params.moe_cpu_offload_assigned["text"] == 0
    # A second unload (module never reloaded) is a no-op
    BlockSparseMLP_CPU.cpu_unload(module)
    assert module.cpu_host is None
