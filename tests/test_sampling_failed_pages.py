"""
Pages of a job whose sampling fails in Generator.iterate_gen (L-020) are returned to their state at the start of
the round before they are released, on the CPU.

The real iterate_gen and the real PageTable/Sequence/Job page code run over stub jobs and a stub model. The round
writes its input window into the pages and may hash a page it completes; the failed job then skips
reject_remainder and the draft-cache updates. Released unchanged, a page past the start would hold draft K/V
with no link to the page before it (a root outside the job's cache_salt), and a page completed in the round
would stay published under its content hash. Covered: a window crossing a page boundary (salted job, unsalted
reader), a page hashed in the round, a shared prompt page and a page swapped for a referenced twin, on the
single-token path and the speculative path (batched and serial readback). No GPU or model needed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from types import SimpleNamespace

import pytest
import torch

import exllamav3.generator.generator as gen_mod
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import PageTable, Sequence, cache_salt_hash, is_content_hash, tensor_hash_checksum

pytestmark = pytest.mark.nogpu

VOCAB = 8
NUM_PAGES = 16


class Injected(ValueError):
    pass


class PagedJob:
    """
    A job over real Sequences and pages: the page writes (get_input_ids_list) and page hashing
    (hash_completed_page) are Job's own. Samples `token` at every position; fails in `fail_in`
    ("receive_logits" or "receive_sample") on its fail_at-th call
    """

    get_input_ids_list = Job.get_input_ids_list
    hash_completed_page = Job.hash_completed_page
    is_prefill_done = Job.is_prefill_done
    get_max_seq_len = Job.get_max_seq_len

    def __init__(self, gen, name, prompt, token, salt = None, fail_in = None, fail_at = 1, error = None):
        self.generator = gen
        self.pagetable = gen.pagetable
        self.identifier = name
        self.serial_number = len(gen.active_jobs)
        self.token = token
        self.fail_in = fail_in
        self.fail_at = fail_at
        self.error = error if error is not None else Injected(f"{name}: injected")
        self.calls = {}
        self.filters = []
        self.logit_masks = []
        self.filter_futures = []
        self.new_tokens = 0
        self.min_new_tokens = 0
        self.checkpoint = None
        self.forced_ids = None
        self.checkpoint_rewound = False
        self.sampler = SimpleNamespace(reqs_past_ids = False)
        self.rng = random.Random(0)
        self.time_first_token = 0.0
        self.embeddings = []
        self.alt_rope_offset = 0
        self.recurrent_state = None
        self.accepted_draft_tokens = 0
        self.rejected_draft_tokens = 0
        self.draft_stats = []

        ids = torch.tensor([prompt], dtype = torch.long)
        seq = Sequence(ids, ids.clone(), salt_hash = cache_salt_hash(salt))
        seq.prepare(False, 600)
        seq.allocate_pages(self.pagetable, None, set(seq.page_hashes))
        self.sequences = [seq]
        self._prefill(seq)
        gen.active_jobs.append(self)

    def _prefill(self, seq):
        # Job.prefill's page bookkeeping, without the forward pass: fill every page up to the last prompt
        # token, link it, then give the full pages built here their content hash
        end = len(seq.sequence_ids) - 1
        for pi in range(seq.kv_position // PAGE_SIZE, (end + PAGE_SIZE - 1) // PAGE_SIZE + 1):
            page = seq.allocated_pages[pi]
            if page.kv_position == PAGE_SIZE:
                continue
            page.kv_position = min(max(end - pi * PAGE_SIZE, 0), PAGE_SIZE)
            page.prev_hash = None if pi == 0 else seq.allocated_pages[pi - 1].phash
            page.salt_hash = seq.salt_hash if pi == 0 else None
            a, b = pi * PAGE_SIZE, min(pi * PAGE_SIZE + PAGE_SIZE, end)
            if b > a:
                page.sequence[:, :b - a].copy_(seq.sequence_ids.torch_slice(a, b))
            page.can_revert = False
            if page.kv_position == PAGE_SIZE and pi < len(seq.page_hashes) and page.phash != seq.page_hashes[pi]:
                self.hash_completed_page(seq, pi)
        seq.kv_position = end

    def pipeline_flush(self):
        pass

    def _step(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.fail_in == name and self.calls[name] == self.fail_at:
            raise self.error

    def prepare_logit_mask(self):
        self.filter_futures.clear()
        self.logit_masks.clear()

    def prepare_sampling_past_ids(self):
        pass

    def receive_logits(self, logits):
        self._step("receive_logits")
        self.rng.randint(0, (1 << 32) - 1)
        return torch.tensor([[self.token]]), None, None, None

    def receive_sample(self, logits, next_token, next_k_tokens, next_k_probs, next_prob, results):
        # Job.receive_sample's page bookkeeping: append the token, hash the page it completes. "after_sample" fails
        # once that is done, as the stream output (stop strings, decoding) after it can
        self._step("receive_sample")
        token = next_token.view(1, 1).cpu()
        for seq in self.sequences:
            seq.sequence_ids.append(token)
            before = seq.kv_position // PAGE_SIZE
            seq.kv_position += 1
            if seq.kv_position // PAGE_SIZE > before:
                self.hash_completed_page(seq, before)
        self._step("after_sample")
        self.new_tokens += 1
        return False, token.view(1), False

    def deallocate_pages(self):
        for seq in self.sequences:
            if seq.allocated_pages is not None:
                self.pagetable.deallocate_pages(seq.allocated_pages)
                seq.allocated_pages = []

    def commit_recurrent_checkpoint(self):
        pass


def stage_decode(arena, max_pages, seq_bi, seq_kvp, seq_rope, batch_ids, dec_ids, dec_pages, dec_offsets):
    # The native staging of single-token decode rows: input token to batch_ids and to its cache page
    for i, (ids, page_seq, offset) in enumerate(zip(dec_ids, dec_pages, dec_offsets)):
        token = ids[0, seq_kvp[i]]
        page_seq[0, offset] = token
        batch_ids[i, 0] = token


def make_generator(monkeypatch):
    monkeypatch.setattr(gen_mod, "ext", SimpleNamespace(generator_stage_decode = stage_decode))
    gen = Generator.__new__(Generator)
    gen.active_jobs = []
    gen.pending_jobs = []
    gen.cache = SimpleNamespace(max_num_tokens = NUM_PAGES * PAGE_SIZE, copy_page = lambda *a: None)
    gen.draft_cache = None
    gen.draft_model = None
    gen.dflash_draft = False
    gen.mtp_draft = False
    gen.draft_recurrent = False
    gen.draft_calibrator = None
    gen._draft_conf_round = None
    gen.target_recurrent = False
    gen.recurrent_cache = None
    gen.sparse_head = None
    gen.prev_ids = None
    gen.record_draft_stats = False
    gen.pipeline = None
    gen.filter_pool = SimpleNamespace(submit = lambda fn: pytest.fail("no background filters here"))
    gen.sample_pinned = torch.empty((32, 1), dtype = torch.long)
    gen.draft_sample_pinned = torch.empty((32, 8), dtype = torch.long)
    gen.pagetable = PageTable(gen, gen.cache)

    def forward(input_ids, params):
        return torch.zeros((input_ids.shape[0], input_ids.shape[1], VOCAB))

    gen.model = SimpleNamespace(caps = {}, forward = forward, prefetch_tokens = lambda t: None)

    def stage_arena(rows, width, with_positions):
        return None, (torch.zeros((rows, width), dtype = torch.int32), torch.zeros(rows, dtype = torch.int32), None)

    gen._stage_arena = stage_arena
    gen._upload_arena = lambda *a: None
    gen._staging = lambda name, rows, width = None, dtype = torch.int32: torch.empty((rows, width), dtype = dtype)
    gen._sync_verify_pass = lambda device: None
    gen.on_queue_drained = lambda: None
    return gen


def run_round(gen, W, batched, monkeypatch):
    """One iterate_gen round; every row drafts its own token, so a job that doesn't fail accepts the window"""
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", not batched)
    draft = None
    if W > 1:
        draft = torch.tensor([[job.token] * (W - 1) for job in gen.active_jobs], dtype = torch.long)
    results = []
    gen.iterate_gen(results, draft)
    return results


def failed(results, job):
    return [r for r in results if r["job"] is job and r["stage"] == "error"]


def roots_matching(pagetable, tokens, salt_hash = None):
    """The pages Job.prefill's partial-page lookup at a sequence root would copy K/V from"""
    found = []
    for page in pagetable.all_pages:
        if page.prev_hash is not None or page.salt_hash != salt_hash:
            continue
        n = min(page.kv_position, len(tokens))
        m = 0
        while m < n and int(page.sequence[0, m]) == tokens[m]:
            m += 1
        if m > 1:
            found.append(page)
    return found


def published(pagetable, h):
    return h in pagetable.referenced_pages or h in pagetable.unreferenced_pages


MODES = [
    pytest.param(1, True, "receive_logits", 1, id = "single-logits"),
    pytest.param(1, True, "receive_sample", 1, id = "single-sample"),
    pytest.param(4, True, "receive_logits", 1, id = "batched-first"),
    pytest.param(4, False, "receive_logits", 1, id = "serial-first"),
    pytest.param(4, True, "receive_sample", 1, id = "batched-sample-first"),
    pytest.param(4, False, "receive_logits", 2, id = "serial-mid"),
]


def advance(gen, job, target, monkeypatch):
    """Successful speculative rounds (W <= 4, all accepted) until job reaches position target"""
    while job.sequences[0].kv_position < target:
        assert not run_round(gen, min(4, target - job.sequences[0].kv_position), True, monkeypatch)
    assert job.sequences[0].kv_position == target


@pytest.mark.parametrize("W, batched, fail_in, fail_at", MODES)
def test_window_across_page_boundary(monkeypatch, W, batched, fail_in, fail_at):
    """
    A salted job one token before a page boundary it reached by generating fails. The page after it was never
    linked (prefill links the pages up to the one after the prompt's last; a page is linked later only when the
    page before it completes), so with the window written into it, it would read as an unsalted root another
    tenant can copy from. The page holding the start keeps its K/V up to the start and loses this round's
    tokens
    """
    gen = make_generator(monkeypatch)
    # The prompt ends on a page boundary, so prefill leaves page 2 unlinked
    prompt = [1 + i % 5 for i in range(PAGE_SIZE + 1)]
    a = PagedJob(gen, "a", prompt, token = 7, salt = "tenant-a")
    ok = PagedJob(gen, "ok", prompt[:PAGE_SIZE - 5], token = 6)
    seq = a.sequences[0]
    advance(gen, a, 2 * PAGE_SIZE - 1, monkeypatch)
    page1, page2 = seq.allocated_pages[1:3]
    assert page1.kv_position == PAGE_SIZE - 1 and page2.prev_hash is None and page2.salt_hash is None
    a.fail_in, a.fail_at, a.calls = fail_in, fail_at, {}

    results = run_round(gen, W, batched, monkeypatch)

    assert len(failed(results, a)) == 1 and a not in gen.active_jobs
    assert ok in gen.active_jobs and not failed(results, ok)
    # Back to the round's start: the K/V before it is kept, the page past it is empty
    assert page1.ref_count == 0 and page1.kv_position == PAGE_SIZE - 1 and not is_content_hash(page1.phash)
    assert page2.kv_position == 0 and page2.prev_hash is None and page2.salt_hash is None
    # No root page offers the generated or drafted tokens, to an unsalted reader or to the job's own tenant
    assert roots_matching(gen.pagetable, [7, 7, 7]) == []
    assert roots_matching(gen.pagetable, [7, 7, 7], seq.salt_hash) == []
    gen.pagetable.validate_pagetable(gen.active_jobs)


@pytest.mark.parametrize("batched", [True, False], ids = ["batched", "serial"])
def test_page_hashed_in_round_is_withdrawn(monkeypatch, batched):
    """
    The window completes a page (hash_completed_page publishes its content hash), then the job fails at the
    next position: the page must not stay findable under that hash, nor the page after it linked to it
    """
    W = 4
    gen = make_generator(monkeypatch)
    prompt = [1 + i % 3 for i in range(PAGE_SIZE - 1)]
    a = PagedJob(gen, "a", prompt, token = 5, salt = "tenant-a", fail_in = "receive_sample", fail_at = 3)
    seq = a.sequences[0]
    page0, page1 = seq.allocated_pages[:2]
    assert seq.kv_position == PAGE_SIZE - 2
    full = torch.tensor([prompt + [5]], dtype = torch.long)
    h = tensor_hash_checksum(full, None, seq.salt_hash)

    results = run_round(gen, W, batched, monkeypatch)

    assert len(failed(results, a)) == 1
    assert not published(gen.pagetable, h)
    assert page0.kv_position == PAGE_SIZE - 2 and not is_content_hash(page0.phash)
    assert page1.kv_position == 0 and page1.prev_hash is None
    gen.pagetable.validate_pagetable(gen.active_jobs)


@pytest.mark.parametrize("batched", [True, False], ids = ["batched", "serial"])
def test_shared_prefix_and_swapped_twin_are_kept(monkeypatch, batched):
    """
    Two jobs share a prompt page, and both complete the same next page in the round: the second one to hash
    it switches to the first one's page. The second then fails. The shared prompt page and the twin stay
    published and referenced by the survivor; the failed job's own copy of the twin is truncated to the start
    """
    W = 4
    gen = make_generator(monkeypatch)
    prompt = [1 + i % 7 for i in range(2 * PAGE_SIZE - 1)]
    b = PagedJob(gen, "b", prompt, token = 3)
    a = PagedJob(gen, "a", prompt, token = 3, fail_in = "receive_sample", fail_at = 3)
    sa, sb = a.sequences[0], b.sequences[0]
    shared = sa.allocated_pages[0]
    assert shared is sb.allocated_pages[0] and shared.ref_count == 2 and is_content_hash(shared.phash)
    own1 = sa.allocated_pages[1]
    assert sa.kv_position == 2 * PAGE_SIZE - 2

    results = run_round(gen, W, batched, monkeypatch)

    assert len(failed(results, a)) == 1 and not failed(results, b)
    # The shared prompt page is untouched; the survivor is its only reference now
    assert shared.ref_count == 1 and shared.kv_position == PAGE_SIZE and is_content_hash(shared.phash)
    assert published(gen.pagetable, shared.phash)
    # The twin the failed job switched to is the survivor's page, complete and published
    twin = sb.allocated_pages[1]
    assert twin is not own1 and twin.ref_count == 1
    assert twin.kv_position == PAGE_SIZE and is_content_hash(twin.phash) and twin.prev_hash == shared.phash
    # The failed job's own copy, released when it switched, is cut back to the round's start
    assert own1.ref_count == 0 and own1.kv_position == PAGE_SIZE - 2 and not is_content_hash(own1.phash)
    gen.pagetable.validate_pagetable(gen.active_jobs)


ORDERS = [
    pytest.param(("fail", "ok"), id = "failed-first"),
    pytest.param(("fail", "fail"), id = "both-fail"),
    pytest.param(("ok", "fail"), id = "survivor-first"),
]
COMPLETING = [
    pytest.param(4, True, "receive_sample", 3, id = "batched"),
    pytest.param(4, False, "receive_sample", 3, id = "serial"),
    pytest.param(1, True, "after_sample", 1, id = "single"),
]


@pytest.mark.parametrize("W, batched, fail_in, fail_at", COMPLETING)
@pytest.mark.parametrize("order", ORDERS)
def test_page_completed_by_failed_job_is_not_adopted(monkeypatch, order, W, batched, fail_in, fail_at):
    """
    Two jobs complete the same page in one round, in batch order. A job that fails after hashing it must take the
    hash back before the next job hashes its own copy: otherwise that job switches to the failed job's page, whose
    draft cache the failed job never updated (the MTP prefill and DFlash writes skip it), and keeps it published.
    The other way round, a survivor's page that the failed job switched to stays as it is. When both fail, neither
    copy stays published
    """
    gen = make_generator(monkeypatch)
    # W = 4 starts two tokens before the boundary and completes the page at the second position; W = 1 starts on
    # the page's last position and completes it with its only token
    prompt = [1 + i % 7 for i in range(2 * PAGE_SIZE - (1 if W > 1 else 0))]
    jobs = [
        PagedJob(gen, f"j{n}", prompt, token = 3, **({"fail_in": fail_in, "fail_at": fail_at} if o == "fail" else {}))
        for n, o in enumerate(order)
    ]
    seqs = [job.sequences[0] for job in jobs]
    start = seqs[0].kv_position
    offset = start % PAGE_SIZE
    shared = seqs[0].allocated_pages[0]
    assert all(s.allocated_pages[0] is shared for s in seqs)
    own = [s.allocated_pages[1] for s in seqs]
    assert own[0] is not own[1]
    full = torch.tensor([prompt[PAGE_SIZE:2 * PAGE_SIZE] + [3] * (2 * PAGE_SIZE - len(prompt))], dtype = torch.long)
    h = tensor_hash_checksum(full, shared.phash, None)

    results = run_round(gen, W, batched, monkeypatch)

    for job, o in zip(jobs, order):
        assert (len(failed(results, job)) == 1) == (o == "fail")
        assert (job in gen.active_jobs) == (o == "ok")
    assert shared.kv_position == PAGE_SIZE and is_content_hash(shared.phash) and published(gen.pagetable, shared.phash)
    # The page left published under h: the survivor's own copy when it hashed after the failed job (not the
    # failed job's page), the first job's copy when the failed job switched to it, none when both fail
    kept = {("fail", "ok"): own[1], ("ok", "fail"): own[0], ("fail", "fail"): None}[order]
    if kept is None:
        assert not published(gen.pagetable, h)
    else:
        survivor = seqs[order.index("ok")]
        assert survivor.allocated_pages[1] is kept
        assert kept.ref_count == 1 and kept.kv_position == PAGE_SIZE and kept.phash == h
        assert gen.pagetable.referenced_pages[h] is kept and kept.prev_hash == shared.phash
    for n, page in enumerate(own):
        if page is not kept:
            # A failed job's copy, and a copy dropped for a twin, are cut back to the round's start
            assert page.ref_count == 0 and page.kv_position == offset and not is_content_hash(page.phash), n
    gen.pagetable.validate_pagetable(gen.active_jobs)


def test_window_over_two_pages_swapped_for_twins(monkeypatch):
    """
    A window longer than a page completes two pages, and the failed job switches both to the survivor's twins:
    both of its own copies are cut back, the first to the round's start and the second to empty
    """
    W = PAGE_SIZE + 4
    gen = make_generator(monkeypatch)
    gen.draft_sample_pinned = torch.empty((32, W), dtype = torch.long)
    prompt = [1 + i % 7 for i in range(2 * PAGE_SIZE - 1)]
    b = PagedJob(gen, "b", prompt, token = 3)
    a = PagedJob(gen, "a", prompt, token = 3, fail_in = "receive_sample", fail_at = W - 1)
    sa, sb = a.sequences[0], b.sequences[0]
    own1, own2 = sa.allocated_pages[1:3]

    results = run_round(gen, W, False, monkeypatch)

    assert len(failed(results, a)) == 1 and not failed(results, b)
    twin1, twin2 = sb.allocated_pages[1:3]
    assert twin1 is not own1 and twin2 is not own2
    for twin in (twin1, twin2):
        assert twin.ref_count == 1 and twin.kv_position == PAGE_SIZE and is_content_hash(twin.phash)
    assert own1.ref_count == 0 and own1.kv_position == PAGE_SIZE - 2 and not is_content_hash(own1.phash)
    assert own2.ref_count == 0 and own2.kv_position == 0 and not is_content_hash(own2.phash)
    gen.pagetable.validate_pagetable(gen.active_jobs)


def test_device_error_in_implicit_context_escapes(monkeypatch):
    """A sampler that fails while handling a device error (no explicit from) doesn't make it local either"""
    gen = make_generator(monkeypatch)
    try:
        try:
            raise RuntimeError("HIP error: an illegal memory access")
        except RuntimeError:
            raise ValueError("sampler failed")
    except ValueError as e:
        error = e
    assert error.__cause__ is None
    PagedJob(gen, "a", [1] * 10, token = 2, fail_in = "receive_logits", error = error)
    with pytest.raises(ValueError):
        run_round(gen, 1, True, monkeypatch)


def test_suppressed_context_is_not_followed():
    try:
        try:
            raise RuntimeError("HIP error: an illegal memory access")
        except RuntimeError:
            raise ValueError("filter failed") from None
    except ValueError as e:
        assert gen_mod._is_job_local_error(e)


@pytest.mark.parametrize("cause", ["HIP error: an illegal memory access", "CUDA error: device-side assert"])
def test_wrapped_device_error_escapes(monkeypatch, cause):
    """A device error a sampler wraps (raise ... from e) stays fatal, it is not contained to the job"""
    gen = make_generator(monkeypatch)
    try:
        raise ValueError("sampler failed") from RuntimeError(cause)
    except ValueError as e:
        error = e
    PagedJob(gen, "a", [1] * 10, token = 2, fail_in = "receive_logits", error = error)
    with pytest.raises(ValueError):
        run_round(gen, 1, True, monkeypatch)


def test_local_error_with_local_cause_is_contained():
    try:
        raise ValueError("filter failed") from KeyError("x")
    except ValueError as e:
        assert gen_mod._is_job_local_error(e)
