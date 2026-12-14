"""
CPU tests for banned strings across a requeue (AUD-23).

A requeue makes everything sampled so far the next segment's prompt, which nothing rewinds into. A banned string
whose tokens straddle the requeue point must still be suppressed: an open hold (a partial match or a split
character) defers the requeue while the next forward pass fits the segment's pages, and is suppressed whole when
it doesn't. The jobs are driven like Generator.iterate_gen does, through real requeues (prepare_for_requeue), with
and without a draft window, and every forward pass writes its cache positions into the allocated pages, so a write
past the segment's budget fails. Checked: the text, IDs and metadata streamed, the prompt each requeue publishes,
the pages hashed, counters, filter state and termination. Without banned strings, requeue points and allocation
are as before. The hold reserve is no larger than what the job can still generate past the requeue point.

A page completed by a token that the banned-string check may still rewind is published only once the token is kept,
even when an earlier pending split-character hold settles on the same step, so the rewind never truncates a page
another job shares nor clears a cached page with the same hash.
"""

from __future__ import annotations

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.filter import Filter
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import is_content_hash, tensor_hash_checksum
from test_terminal_strings import _make_vocab_and_gen

pytestmark = pytest.mark.nogpu


class _RecordingFilter(Filter):
    """Never completes; its state is the list of tokens it accepted (rewound by journal replay)"""

    def __init__(self, tokenizer):
        super().__init__(tokenizer = tokenizer, trigger_token = None, prefix_str = None, eos_after_completed = False)
        self.accepted = []

    def reset(self):
        self.accepted = []

    def accept_token(self, token: int):
        self.accepted.append(token)

    def is_completed(self) -> bool:
        return False

    def get_next_logit_mask(self) -> torch.Tensor:
        return torch.zeros((1, self.vocab_size), dtype = torch.half)

    def use_background_worker(self) -> bool:
        return False


def _start_segment(job):
    job.activate()
    job.allocate_pages()
    while not job.is_prefill_done():
        job.prefill([])
    job.time_first_prefill = job.time_enqueue
    job.time_first_token = job.time_first_prefill


def _write(seq, ids: list[int]):
    """A forward pass writes its inputs at kv_position on; past the allocated pages it raises IndexError"""
    pos = seq.kv_position
    for t in ids:
        page = seq.allocated_pages[pos // PAGE_SIZE]
        assert page.ref_count == 1 and page.kv_position == pos % PAGE_SIZE
        page.sequence[0, page.kv_position] = t
        page.kv_position += 1
        page.can_revert = False
        pos += 1


def _reject_remainder(job, num_rejected: int):
    # As Generator.iterate_gen.reject_remainder
    job.rejected_draft_tokens += num_rejected
    for seq in job.sequences:
        r = num_rejected
        while r:
            pos = seq.kv_position + r
            page = seq.allocated_pages[(pos - 1) // PAGE_SIZE]
            rp = min(page.kv_position, r)
            page.kv_position -= rp
            r -= rp


def _sample_meta(gen, job, t: int):
    V = gen.padded_vocab_size
    logits = torch.full((1, 1, V), float(t), dtype = torch.float) if job.return_logits else None
    next_prob = torch.tensor([[float(t) / max(1, V)]], dtype = torch.float) if job.return_probs else None
    k = job.return_top_tokens
    if k > 0:
        next_k_tokens = torch.tensor([[[(t + j) % V for j in range(k)]]], dtype = torch.long)
        next_k_probs = torch.full((1, 1, k), 1.0 / k, dtype = torch.float)
    else:
        next_k_tokens = None
        next_k_probs = None
    return logits, next_k_tokens, next_k_probs, next_prob


def _run(gen, job, plan, alt: int, banned = (), draft: int = 0, max_passes: int = 2000):
    """
    Drive job to EOS. plan(kept) is the model's next token after the kept generated tokens; a token excluded by the
    checkpoint (explored after a rewind) is replaced with alt. With draft > 0 a perfect drafter proposes the plan's
    continuation. Returns the stream events and a record of each requeue
    """
    tok = gen.tokenizer
    serial = job.serial_number
    prompt0 = len(job.sequences[0].input_ids)
    events, requeues = [], []
    passes = 0

    def sample(kept, first):
        t = plan(kept)
        c = job.checkpoint
        if first and c is not None and c["offset"] == 0 and t in c["explored_tokens"]:
            t = alt
        return t

    while True:
        passes += 1
        assert passes < max_passes, "no progress"
        seq = job.sequences[0]
        assert job.is_prefill_done()
        kept = seq.sequence_ids.torch()[0, prompt0:].tolist()
        drafts = []
        for _ in range(draft):
            drafts.append(plan(kept + drafts))
        # The pass writes the last accepted token and the draft window: it must fit the segment
        last = int(seq.sequence_ids.torch()[0, -1])
        _write(seq, [last] + drafts)

        W = draft + 1
        rq = eos = False
        for i in range(W):
            kept = seq.sequence_ids.torch()[0, prompt0:].tolist()
            t = sample(kept, i == 0)
            logits, next_k_tokens, next_k_probs, next_prob = _sample_meta(gen, job, t)
            r_before = len(events)
            eos, _, rq = job.receive_sample(
                logits, torch.tensor([[t]]), next_k_tokens, next_k_probs, next_prob, events
            )
            assert len(events) == r_before + 1 and events[-1]["serial"] == serial
            if rq:
                _reject_remainder(job, W - 1 - i)
                break
            if eos:
                break
            if job.checkpoint_rewound:
                job.checkpoint_rewound = False
                job.rejected_draft_tokens += W - 1 - i
                break
            if i < W - 1:
                if drafts[i] != t:
                    _reject_remainder(job, W - 1 - i)
                    break
                job.accepted_draft_tokens += 1

        if eos:
            return events, requeues

        if rq:
            assert job.checkpoint is None, "a requeue left a hold open"
            seq = job.sequences[0]
            ids = seq.sequence_ids.torch()
            # Every complete page is published, and none has a banned string in its tokens
            for page in seq.allocated_pages:
                assert page.kv_position < PAGE_SIZE or is_content_hash(page.phash)
                if is_content_hash(page.phash):
                    content = tok.decode(page.sequence[0, :page.kv_position], False).lower()
                    assert not any(b in content for b in banned)
            job.deallocate_pages()
            job = job.prepare_for_requeue()
            assert job.serial_number == serial
            # The published prompt is the kept sequence
            assert torch.equal(job.sequences[0].input_ids.torch(), ids)
            generated = tok.decode(ids[0, prompt0:], False).lower()
            assert not any(b in generated for b in banned)
            requeues.append({"at": ids.shape[-1] - prompt0, "kv": ids.shape[-1] - 1})
            _start_segment(job)


def _check_stream(gen, events, banned, max_new, text = None, allow_replacement = False):
    tok = gen.tokenizer
    r = events[-1]
    assert r["eos"] and r["eos_reason"] == "max_new_tokens"
    stream = "".join(e.get("text", "") for e in events)
    ids = torch.cat([e["token_ids"] for e in events if "token_ids" in e], dim = -1)[0].tolist()
    assert stream == r["full_completion"] == tok.decode(torch.tensor(ids), False)
    assert len(ids) == r["new_tokens"] == max_new
    if not allow_replacement:
        assert "\ufffd" not in stream
    assert not any(b in stream.lower() for b in banned)
    if text is not None:
        assert stream == text
    return stream, ids


VOCAB = dict(
    x = b"x", F = b"F", I = b"I", M = b"M", y = b"y", z = b"z", f = b"f",
    c3 = b"\xc3", a9 = b"\xa9", a8 = b"\xa8", Mc3 = b"M\xc3", FIM = b"FIM",
    ff = b"\xff", a9c3 = b"\xa9\xc3", f0 = b"\xf0", x9f = b"\x9f", x98 = b"\x98",
    okc3 = b"ok\xc3", e_acute = "\u00e9".encode("utf-8"), stop = b"<STOP>",
)


def _gen(max_pages = 8, draft = 0, mtp = False):
    gen, tok = _make_vocab_and_gen(VOCAB, max_pages = max_pages)
    gen.max_draft_tokens = draft
    gen.mtp_draft = mtp
    return gen, tok


def _script(tok, names, tail = "y"):
    script = [tok[n] for n in names]

    def plan(kept):
        # After a substitution the model goes on with the tail, so a resample never rebuilds the banned string
        if tok["z"] in kept or len(kept) >= len(script):
            return tok[tail]
        return script[len(kept)]
    return plan


def _job(gen, n, **kw):
    gen._serial += 1
    job = Job(input_ids = torch.zeros((1, n), dtype = torch.long), **kw)
    job.prepare_for_queue(gen, gen._serial)
    _start_segment(job)
    return job


# The requeue point lands on each token of the banned string, and before and after it (prompts of 250-255 with a
# budget of 2 put the page boundary past the 7th to 2nd generated token: F, I and M are the 2nd to 4th)
PROMPTS = [250, 251, 252, 253, 254, 255]


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("n", PROMPTS)
def test_banned_string_across_requeue_is_suppressed(n, draft):
    gen, tok = _gen(draft = draft)
    flt = _RecordingFilter(gen.tokenizer)
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2, banned_strings = ["FIM"], filters = [flt])
    events, requeues = _run(gen, job, _script(tok, "x F I M".split()), tok["z"], banned = ["fim"], draft = draft)
    stream, ids = _check_stream(gen, events, ["fim"], 8)
    # The resample after the rewind takes the alternative; nothing of the banned string is left
    assert stream == "xzyyyyyy"
    assert any(e.get("suppressed_text") == "FIM" for e in events)
    assert requeues, "the job never requeued"
    assert flt.accepted == ids


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("n", PROMPTS)
def test_partial_match_across_requeue_is_kept_whole(n, draft):
    # A hold that turns out clean goes out complete, with no suppression, and the job then requeues right there
    gen, tok = _gen(draft = draft)
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2, banned_strings = ["FIM"])
    events, requeues = _run(gen, job, _script(tok, "x F I x".split()), tok["z"], banned = ["fim"], draft = draft)
    _check_stream(gen, events, ["fim"], 8, text = "xFIxyyyy")
    assert not any("suppressed_text" in e for e in events)
    assert requeues
    if n in (254, 255):
        # The hold opened on F/FI before or at the requeue point and resolved on the 4th token ("x")
        assert requeues[0]["at"] == 4


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("n", PROMPTS)
@pytest.mark.parametrize("names, banned, text", [
    ("x c3 a9".split(), "\u00e9", "xzyyyyyy"),        # a banned split character
    ("x f c3 a9".split(), "f\u00e9", "xzyyyyyy"),     # a banned string ending in one
    ("x c3 a8".split(), "\u00e9", "x\u00e8yyyyy"),    # a split character that is not banned
])
def test_split_characters_across_requeue(n, draft, names, banned, text):
    gen, tok = _gen(draft = draft)
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2, banned_strings = [banned])
    events, requeues = _run(gen, job, _script(tok, names), tok["z"], banned = [banned], draft = draft)
    _check_stream(gen, events, [banned], 8, text = text)
    assert requeues
    if names == ["x", "c3", "a8"] and n == 255:
        # The split-char hold deferred the requeue on token 2 (c3) until token 3 (a8) completed cleanly
        assert requeues[0]["at"] == 3


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("n", PROMPTS)
def test_without_banned_strings_requeue_points_are_unchanged(n, draft):
    # Requeues land exactly at the aligned page boundary, with the same allocation as before (no hold reserve)
    gen, tok = _gen(draft = draft)
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2)
    assert job.rq_headroom == draft
    pages = (n + job.max_rq_tokens + draft + PAGE_SIZE - 1) // PAGE_SIZE
    assert len(job.sequences[0].allocated_pages) == pages
    events, requeues = _run(gen, job, _script(tok, "x F I M".split()), tok["z"], draft = draft)
    _check_stream(gen, events, [], 8, text = "xFIMyyyy")
    assert requeues and all(rq["kv"] % PAGE_SIZE == 0 for rq in requeues)


@pytest.mark.parametrize("n", PROMPTS)
def test_without_banned_strings_requeue_matches_the_budget(n, monkeypatch):
    # The exact requeue token: the first past the aligned budget, for each segment
    gen, tok = _gen()
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2)
    budgets = [job.max_rq_tokens]
    orig = Job.prepare_for_queue

    def spy(self, *a, **kw):
        orig(self, *a, **kw)
        budgets.append(self.max_rq_tokens)
    monkeypatch.setattr(Job, "prepare_for_queue", spy)
    events, requeues = _run(gen, job, _script(tok, "x F I M".split()), tok["z"])
    assert requeues
    done = 0
    for rq, budget in zip(requeues, budgets):
        assert rq["at"] - done == budget + 1
        done = rq["at"]


def test_hold_reserve_fits_the_cache_end():
    # The reserve only takes what the cache has left: a job that fits without banned strings fits with them, with
    # the same budget (and one that doesn't fit is refused either way)
    fitted = 0
    for n in range(2 * PAGE_SIZE - 40, 2 * PAGE_SIZE):
        for draft in (0, 3):
            gen, _ = _gen(max_pages = 2, draft = draft)
            try:
                plain = _job(gen, n, max_new_tokens = 30, max_rq_tokens = 8)
            except AssertionError:
                with pytest.raises(AssertionError, match = "cannot be enqueued"):
                    _job(gen, n, max_new_tokens = 30, max_rq_tokens = 8, banned_strings = ["FIM"])
                continue
            fitted += 1
            plain.deallocate_pages()
            banned = _job(gen, n, max_new_tokens = 30, max_rq_tokens = 8, banned_strings = ["FIM"])
            assert banned.max_rq_tokens == plain.max_rq_tokens
            assert banned.max_new_tokens == plain.max_new_tokens
            assert n + banned.max_rq_tokens + banned.rq_headroom <= gen.max_total_tokens
            banned.deallocate_pages()
            assert not gen.pagetable.referenced_pages
    assert fitted > 40


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("n", PROMPTS)
def test_no_reserve_suppresses_the_open_hold(n, draft):
    # Banned strings set after the job was queued get no reserve: an open hold at the requeue point can't be kept
    # past the segment's pages, so it is suppressed instead of published, and generation goes on
    gen, tok = _gen(draft = draft)
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2)
    job.set_banned_strings(["FIM"])
    events, requeues = _run(gen, job, _script(tok, "x F I M".split()), tok["z"], banned = ["fim"], draft = draft)
    _check_stream(gen, events, ["fim"], 8, text = "xzyyyyyy")
    assert requeues
    suppressed = [e["suppressed_text"] for e in events if "suppressed_text" in e]
    if draft == 0:
        # The segment ends at the boundary: a hold open there is suppressed as it stands (F, FI); a requeue point
        # past M finds the match rewound inside the segment
        assert suppressed == [{255: "F", 254: "FI"}.get(n, "FIM")]


def test_split_char_no_reserve_fallback_clears_pending():
    # Without reserve (set_banned_strings mid-segment), a split UTF-8 byte on the requeue boundary has no room for
    # the next pass: hold() must rewind it and clear pending rather than leaving the hold open past the segment
    gen, tok = _gen(draft = 0)
    job = _job(gen, 255, max_new_tokens = 8, max_rq_tokens = 2)
    job.set_banned_strings(["\u00e9"])
    events, requeues = _run(gen, job, _script(tok, "x c3 a9".split()), tok["z"], banned = ["\u00e9"], draft = 0)
    _check_stream(gen, events, ["\u00e9"], 8, text = "xzyyyyyy")
    assert requeues
    assert [e["suppressed_text"] for e in events if "suppressed_text" in e] == ["\ufffd"]


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("reserve", [True, False])
def test_endless_hold_terminates(draft, reserve):
    # "FFFF..." keeps a partial match of "FIM" open forever: the hold outlives any reserve. Without room for the
    # next pass the whole hold is rewound (emitting none of the partial-match "F"s), the resample at its start
    # excludes F, and the job makes strict progress to requeue and max_new_tokens without exceeding its pages
    gen, tok = _gen(draft = draft)
    kw = dict(max_new_tokens = 300, max_rq_tokens = 2)
    if reserve:
        job = _job(gen, 250, banned_strings = ["FIM"], **kw)
    else:
        job = _job(gen, 250, **kw)
        job.set_banned_strings(["FIM"])

    def plan(kept):
        return tok["F"] if not kept or kept[-1] != tok["z"] else tok["y"]
    events, requeues = _run(gen, job, plan, tok["z"], banned = ["fim"], draft = draft, max_passes = 5000)
    stream, _ = _check_stream(gen, events, ["fim"], 300)
    assert requeues
    suppressed = [e["suppressed_text"] for e in events if "suppressed_text" in e]
    assert suppressed and all(set(s) == {"F"} for s in suppressed)
    # Segment 1 never emitted an unprotected trailing "F" before requeuing
    assert stream.startswith("zy")


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("reserve", [True, False])
def test_endless_hold_fallback_cannot_leak_on_adversarial_resample(draft, reserve):
    # Regression (rev23/rev23b/pag23 P0): after an endless "F" hold runs out of segment room, resampling "I" then
    # "M" must NEVER complete the banned string "FIM" in the stream or requeued prompt
    gen, tok = _gen(draft = draft)
    kw = dict(max_new_tokens = 300, max_rq_tokens = 2)
    if reserve:
        job = _job(gen, 250, banned_strings = ["FIM"], **kw)
    else:
        job = _job(gen, 250, **kw)
        job.set_banned_strings(["FIM"])

    def plan(kept):
        if tok["I"] in kept:
            return tok["M"] if kept[-1] == tok["I"] else tok["y"]
        return tok["F"]

    events, requeues = _run(gen, job, plan, tok["I"], banned = ["fim"], draft = draft, max_passes = 2000)
    stream, _ = _check_stream(gen, events, ["fim"], 300)
    assert requeues
    assert stream.startswith("IM")


def test_partial_overlap_fallback_cannot_leak():
    # Regression (rev23b P0): "x F I F" hits the page boundary with no reserve; rewinding only the trailing "F"
    # would emit "FI" and let a resampled "M" leak "FIM"
    gen, tok = _gen(draft = 0)
    job = _job(gen, 253, max_new_tokens = 8, max_rq_tokens = 2)
    job.set_banned_strings(["FIM"])
    script = [tok["x"], tok["F"], tok["I"], tok["F"]]

    def plan(kept):
        if tok["M"] in kept or len(kept) >= len(script):
            return tok["y"]
        return script[len(kept)]

    events, requeues = _run(gen, job, plan, tok["M"], banned = ["fim"], draft = 0)
    stream, _ = _check_stream(gen, events, ["fim"], 8)
    assert requeues
    assert stream == "xMyyyyyy"


@pytest.mark.parametrize("names, alt_name, banned", [
    ("x F I c3".split(), "M", "FIM"),
    ("x f c3".split(), "e_acute", "f\u00e9"),
])
def test_split_char_after_partial_match_fallback_cannot_leak(names, alt_name, banned):
    # Regression (rev23/rev23b/pag23 P0): a split UTF-8 byte ending a partial banned match hits no room;
    # the whole hold (including the ASCII prefix) must rewind so resampling the completing token cannot leak
    gen, tok = _gen(draft = 0)
    n = PAGE_SIZE - (len(names) - 1)
    job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2)
    job.set_banned_strings([banned])
    script = [tok[name] for name in names]

    def plan(kept):
        if tok[alt_name] in kept or len(kept) >= len(script):
            return tok["y"]
        return script[len(kept)]

    events, requeues = _run(gen, job, plan, tok[alt_name], banned = [banned.lower()], draft = 0)
    _check_stream(gen, events, [banned.lower()], 8)
    assert requeues


def test_split_char_fallback_suppressed_text_matches_decoded_tokens():
    # Regression (rev23b P1): when hold() rewinds a split UTF-8 sequence because the segment has no room,
    # suppressed_text must reflect the repaired decode of suppressed_tokens, not the raw un-repaired held_text
    # Case 1: [b"\xc3", b"\xa9\xc3"] decodes to "\u00e9\ufffd", raw pieces are "\ufffd\ufffd"
    gen, tok = _gen(draft = 0)
    job = _job(gen, 255, max_new_tokens = 8, max_rq_tokens = 2)
    job.set_banned_strings(["x"])
    r0 = _step(job, tok["c3"])
    assert "suppressed_text" not in r0 and "requeue" not in r0
    r1 = _step(job, tok["a9c3"])
    expected = gen.tokenizer.decode(r1["suppressed_tokens"], False)[0]
    assert expected == "\u00e9\ufffd"
    assert r1["suppressed_text"] == expected
    assert r1["suppressed_tokens"].tolist() == [[tok["c3"], tok["a9c3"]]]

    # Case 2: forced incomplete UTF-8 prefix [f0, x9f, x98] (raw "\ufffd\ufffd\ufffd", repaired "\ufffd")
    # followed by normal token b"ok\xc3" hitting the page boundary with no room
    gen2, tok2 = _gen(draft = 0)
    job2 = _job(gen2, 253, max_new_tokens = 8, max_rq_tokens = 2)
    job2.set_banned_strings(["x"])
    job2.constrain_output_now(torch.tensor([[tok2["f0"], tok2["x9f"], tok2["x98"]]], dtype = torch.long))
    for _ in range(3):
        t = job2._pop_forced_token(torch.device("cpu")).item()
        _step(job2, t)
    r = _step(job2, tok2["okc3"])
    assert r["text"] == "\ufffd"
    assert r["token_ids"].tolist() == [[tok2["f0"], tok2["x9f"], tok2["x98"]]]
    assert r["suppressed_tokens"].tolist() == [[tok2["okc3"]]]
    assert r["suppressed_text"] == gen2.tokenizer.decode(r["suppressed_tokens"], False)[0] == "ok\ufffd"


def test_stop_string_across_requeue_is_unchanged():
    # Stop strings are matched on held text carried over a requeue, as before
    for n in PROMPTS:
        gen, tok = _gen()
        job = _job(gen, n, max_new_tokens = 8, max_rq_tokens = 2, stop_conditions = ["FIM"])
        events, requeues = _run(gen, job, _script(tok, "x F I M".split()), tok["z"])
        r = events[-1]
        assert r["eos_reason"] == "stop_string" and r["full_completion"] == "x"
        if n in (254, 255):
            assert requeues


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("reserve", [True, False])
def test_full_match_under_a_split_character_hold(draft, reserve):
    # "M\xc3" completes "FIM" and opens a split character in one token, so the banned check waits for the
    # character: whether the hold is kept past the boundary or cut there, the whole match is suppressed
    gen, tok = _gen(draft = draft)
    if reserve:
        job = _job(gen, 253, max_new_tokens = 8, max_rq_tokens = 2, banned_strings = ["FIM"])
    else:
        job = _job(gen, 253, max_new_tokens = 8, max_rq_tokens = 2)
        job.set_banned_strings(["FIM"])
    events, requeues = _run(gen, job, _script(tok, "x F I Mc3 a9".split()), tok["z"], banned = ["fim"], draft = draft)
    _check_stream(gen, events, ["fim"], 8, text = "xzyyyyyy")
    suppressed = [e["suppressed_text"] for e in events if "suppressed_text" in e]
    assert len(suppressed) == 1 and suppressed[0].startswith("FIM")
    assert requeues


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("max_new, banned, expect", [
    (6, "FIM", 0),           # max_rq_tokens 6: the requeue is never due
    (7, "FIM", 0),           # the token past the budget is the last one: no pass follows it
    (9, "FIM", 2),           # two more passes past the requeue point
    (40, "FIM", 12),         # the full reserve
    (40, "FIMxyzFIMxyz", 33),   # what is left: 40 - 7 tokens
])
def test_hold_reserve_is_bounded_by_the_remaining_generation(draft, max_new, banned, expect):
    gen, _ = _gen(draft = draft)
    job = _job(gen, 250, max_new_tokens = max_new, max_rq_tokens = 2, banned_strings = [banned])
    assert job.max_rq_tokens == 6
    assert job.rq_headroom == draft + expect


@pytest.mark.parametrize("draft", [0, 2])
@pytest.mark.parametrize("n", PROMPTS)
def test_hold_until_the_last_token_fits_the_bounded_reserve(n, draft):
    # A hold opened at the requeue point and still open on the terminal token stays within the pages
    gen, tok = _gen(draft = draft)
    job = _job(gen, n, max_new_tokens = 9, max_rq_tokens = 2, banned_strings = ["FIFIFIFIFIFIM"])
    events, requeues = _run(gen, job, _script(tok, "x F I F I F I F I".split()), tok["z"], draft = draft)
    _check_stream(gen, events, ["fififififim"], 9, text = "xFIFIFIFI")
    assert not any("suppressed_text" in e for e in events)


def test_requeue_with_metadata_and_second_segment_rewind():
    # Exercises return_probs, return_top_tokens, return_logits, Filter journal replay, and banned matches straddling
    # both the 1st and 2nd requeues (including a rewind inside an already-requeued segment)
    gen, tok = _gen(draft = 0)
    flt = _RecordingFilter(gen.tokenizer)
    job = _job(
        gen, 254,
        max_new_tokens = 262,
        max_rq_tokens = 2,
        banned_strings = ["FIM"],
        filters = [flt],
        return_probs = True,
        return_top_tokens = 2,
        return_logits = True,
    )
    # Trigger a match across requeue 1 (at pos 1..3) and again across requeue 2 (around pos 256..258)
    def plan(kept):
        k = len(kept)
        if k == 0:
            return tok["x"]
        if k in (1, 257) and kept[-1] != tok["z"]:
            return tok["F"]
        if kept[-1] == tok["F"]:
            return tok["I"]
        if kept[-1] == tok["I"]:
            return tok["M"]
        return tok["y"]

    events, requeues = _run(gen, job, plan, tok["z"], banned = ["fim"], draft = 0)
    stream, ids = _check_stream(gen, events, ["fim"], 262)
    assert len(requeues) >= 2
    assert flt.accepted == ids
    suppressed = [e["suppressed_text"] for e in events if "suppressed_text" in e]
    assert suppressed == ["FIM", "FIM"]
    probs = torch.cat([e["token_probs"] for e in events if "token_probs" in e], dim = -1)
    top_t = torch.cat([e["top_k_tokens"] for e in events if "top_k_tokens" in e], dim = 1)
    top_p = torch.cat([e["top_k_probs"] for e in events if "top_k_probs" in e], dim = 1)
    logits = torch.cat([e["logits"] for e in events if "logits" in e], dim = 1)
    assert probs.shape == (1, 262)
    assert top_t.shape == (1, 262, 2) and top_p.shape == (1, 262, 2)
    assert logits.shape == (1, 262, gen.padded_vocab_size)
    # Verify per-token alignment of metadata with the kept (non-suppressed) tokens
    assert top_t[0, :, 0].tolist() == ids
    assert logits[0, :, 0].tolist() == [float(t) for t in ids]


@pytest.mark.parametrize("n", PROMPTS)
def test_mtp_draft_requeue_with_banned_string(n):
    # MTP shifts the requeue boundary by mtp_lag=1 (rq_margin == -1); banned matches straddling it are still caught
    gen, tok = _gen(draft = 2, mtp = True)
    job = _job(gen, n, max_new_tokens = 10, max_rq_tokens = 2, banned_strings = ["FIM"])
    assert job.rq_margin == -1
    events, requeues = _run(gen, job, _script(tok, "x F I M".split()), tok["z"], banned = ["fim"], draft = 2)
    _check_stream(gen, events, ["fim"], 10, text = "xzyyyyyyyy")
    assert requeues


# Two jobs with the same 255-token prompt each complete their first page on their second token; the job with banned
# strings samples the whole banned string there. "A" has no banned strings

def _step(job, token, with_meta: bool = False):
    seq = job.sequences[0]
    _write(seq, [int(seq.sequence_ids.torch()[0, -1])])
    events = []
    if with_meta:
        logits, kt, kp, prob = _sample_meta(job.generator, job, token)
    else:
        logits = kt = kp = prob = None
    job.receive_sample(logits, torch.tensor([[token]]), kt, kp, prob, events)
    return events[-1]


@pytest.mark.parametrize("rq", [None, 2])
@pytest.mark.parametrize("ban_first", [False, True])
def test_rewound_page_is_never_shared(rq, ban_first):
    gen, tok = _gen()
    a = _job(gen, 255, max_new_tokens = 8, max_rq_tokens = rq)
    b = _job(gen, 255, max_new_tokens = 8, max_rq_tokens = rq, banned_strings = ["FIM"])
    order = [(b, tok["FIM"]), (a, tok["y"])] if ban_first else [(a, tok["y"]), (b, tok["FIM"])]
    for job, _ in order:
        _step(job, tok["x"])
    for job, t in order:
        r = _step(job, t)
    page_a = a.sequences[0].allocated_pages[0]
    page_b = b.sequences[0].allocated_pages[0]
    # A's page is complete, published and only A's; B's page was rewound in place
    assert page_a is not page_b
    assert page_a.kv_position == PAGE_SIZE and is_content_hash(page_a.phash) and page_a.ref_count == 1
    assert page_b.kv_position == PAGE_SIZE - 1 and not is_content_hash(page_b.phash) and page_b.ref_count == 1
    assert b.checkpoint["offset"] == 0 and b.checkpoint["explored_tokens"] == [tok["FIM"]]
    assert not b.checkpoint["deferred_pages"]
    b.checkpoint_rewound = False
    # Kept, the resample completes the same page content: B now shares A's page, as before
    r = _step(b, tok["y"])
    assert r.get("text") == "y" and b.checkpoint is None
    assert b.sequences[0].allocated_pages[0] is page_a and page_a.ref_count == 2
    assert page_a.kv_position == PAGE_SIZE


@pytest.mark.parametrize("rq", [None, 2])
@pytest.mark.parametrize("mode", ["full", "terminal", "partial"])
def test_settled_pending_hold_does_not_corrupt_shared_page(rq, mode):
    # Regression (pag23 P0): step 0 puts B into a pending split-char hold (b"\xff" -> U+FFFD at kv=255). On step 1
    # both jobs complete page 0 (kv=256); settle_checkpoint() runs before check_banned and calls unset_checkpoint().
    # The page completed by step 1's unchecked token must stay in unchecked_pages (not deferred_pages) so B does not
    # adopt A's published page before check_banned rewinds it.
    gen, tok = _gen()
    a = _job(gen, 255, max_new_tokens = 8, max_rq_tokens = rq)
    b_max = 2 if mode == "terminal" else 8
    b = _job(gen, 255, max_new_tokens = b_max, max_rq_tokens = rq, banned_strings = ["FIM"])

    # Step 0: invalid UTF-8 byte -> kv goes 254 -> 255, B opens pending=True checkpoint (offset=1)
    _step(a, tok["ff"])
    _step(b, tok["ff"])
    assert b.checkpoint is not None and b.checkpoint.get("pending") is True

    # Step 1: A completes page 0 with "y" (published); B completes page 0 with a banned/partial token
    _step(a, tok["y"])
    page_a = a.sequences[0].allocated_pages[0]
    hash_a = page_a.phash
    assert page_a.kv_position == PAGE_SIZE and is_content_hash(hash_a) and page_a.ref_count == 1

    if mode == "partial":
        _step(b, tok["F"])
        # Partial match holds page 0 in deferred_pages (still private); completing FIM rewinds page 0 in place
        assert b.sequences[0].allocated_pages[0] is not page_a
        assert page_a.kv_position == PAGE_SIZE and page_a.phash == hash_a and page_a.ref_count == 1
        _step(b, tok["I"])
        r = _step(b, tok["M"])
        assert r["suppressed_text"] == "FIM"
    else:
        r = _step(b, tok["FIM"])
        assert r["suppressed_text"] == "FIM"
        if mode == "terminal":
            assert r["eos"] and r["eos_reason"] == "max_new_tokens"

    # A's page must remain intact and unshared; B's page was rewound in place
    assert page_a.kv_position == PAGE_SIZE and page_a.phash == hash_a and page_a.ref_count == 1
    page_b = b.sequences[0].allocated_pages[0]
    assert page_b is not page_a
    assert page_b.kv_position == PAGE_SIZE - 1 and not is_content_hash(page_b.phash) and page_b.ref_count == 1


def test_stop_token_hashes_deferred_before_unchecked_page():
    # Regression (pag23): if an open hold defers page 0 and a stop_token completes page 1 (in unchecked_pages),
    # emit() must publish deferred page 0 BEFORE unchecked page 1 so page 1 hashes over page 0's final content hash
    gen, tok = _gen(max_pages = 8)
    job = _job(
        gen, PAGE_SIZE,
        max_new_tokens = PAGE_SIZE + 5,
        banned_strings = ["FIM"],
        stop_conditions = [tok["stop"]],
    )
    # Token 0 completes page 0 (kv 255 -> 256) and opens a partial-match hold deferring page 0
    _step(job, tok["F"])
    page0 = job.sequences[0].allocated_pages[0]
    assert not is_content_hash(page0.phash)
    assert job.checkpoint["deferred_pages"] == [(job.sequences[0], 0)]
    # Fill page 1 up to kv = 511 while keeping the hold open
    for _ in range(PAGE_SIZE - 1):
        _step(job, tok["F"])
    # Next token is stop_token, completing page 1 (kv 511 -> 512) in unchecked_pages
    r = _step(job, tok["stop"])
    assert r["eos"] and r["eos_reason"] == "stop_token"
    seq = job.sequences[0]
    p0 = seq.allocated_pages[0]
    p1 = seq.allocated_pages[1]
    assert is_content_hash(p0.phash) and is_content_hash(p1.phash)
    p0_ids = seq.sequence_ids.torch_slice(0, PAGE_SIZE)
    p1_ids = seq.sequence_ids.torch_slice(PAGE_SIZE, 2 * PAGE_SIZE)
    assert p0.phash == tensor_hash_checksum(p0_ids, None, None)
    assert p1.phash == tensor_hash_checksum(p1_ids, p0.phash, None)


def test_settle_checkpoint_partial_advance_hashes_finalized_page():
    # Regression (rev23b/pag23 P2): when settle_checkpoint() advances a pending hold past a completed page
    # (j < last) and the remaining hold is subsequently rewound, the finalized page keeps its content hash
    gen, tok = _gen(max_pages = 4)
    job = _job(gen, PAGE_SIZE, max_new_tokens = 8, banned_strings = ["\u00e9"])
    # Token 0 (b"\xff") completes page 0 (kv 255 -> 256) and opens a pending hold with page 0 deferred
    _step(job, tok["ff"])
    page0 = job.sequences[0].allocated_pages[0]
    assert page0.kv_position == PAGE_SIZE and not is_content_hash(page0.phash)
    # Token 1 (b"\xff") stays in pending hold on page 1
    _step(job, tok["ff"])
    # Token 2 (b"\xc3") stays in pending hold
    _step(job, tok["c3"])
    # Token 3 (b"\xa9") repairs "\ufffd\ufffd\u00e9": settle_checkpoint() advances past [ff, ff] (j=2 < last=3),
    # hashing page 0 before check_banned rewinds [c3, a9]
    r = _step(job, tok["a9"])
    assert r["suppressed_text"] == "\u00e9"
    assert r["text"] == "\ufffd\ufffd"
    page0 = job.sequences[0].allocated_pages[0]
    assert page0.kv_position == PAGE_SIZE and is_content_hash(page0.phash)


@pytest.mark.parametrize("ban_first", [False, True])
def test_kept_page_is_shared_at_once(ban_first):
    # Control: a clean token publishes its page within the same call, and the second job adopts the first one's
    gen, tok = _gen()
    a = _job(gen, 255, max_new_tokens = 8)
    b = _job(gen, 255, max_new_tokens = 8, banned_strings = ["FIM"])
    order = [b, a] if ban_first else [a, b]
    for job in order:
        _step(job, tok["x"])
    for job in order:
        _step(job, tok["y"])
    first, second = order
    page = first.sequences[0].allocated_pages[0]
    assert second.sequences[0].allocated_pages[0] is page and page.ref_count == 2
    assert page.kv_position == PAGE_SIZE and is_content_hash(page.phash)


def test_rewind_leaves_a_cached_page_alone():
    # A finished job left its page cached under the hash B's page would get: B's rewound token must not clear it
    gen, tok = _gen()
    c = _job(gen, 255, max_new_tokens = 8)
    _step(c, tok["x"])
    _step(c, tok["y"])
    cached = c.sequences[0].allocated_pages[0]
    h = cached.phash
    assert is_content_hash(h)
    c.deallocate_pages()
    assert gen.pagetable.unreferenced_pages.get(h) is cached
    b = _job(gen, 255, max_new_tokens = 8, banned_strings = ["FIM"])
    assert b.sequences[0].allocated_pages[0] is not cached
    _step(b, tok["x"])
    r = _step(b, tok["FIM"])
    assert r["suppressed_text"] == "FIM"
    assert gen.pagetable.unreferenced_pages.get(h) is cached and cached.phash == h
    assert cached.kv_position == PAGE_SIZE


def test_banned_rewind_preserves_partial_stop_prefix_and_metadata():
    # Regression (Astra P1-1): if a partial stop-string prefix ("F" for stop_string "FIM") is held
    # before a banned token ("x") triggers a non-terminal rewind, "F" must stay held (with its token
    # and prob metadata) rather than being emitted prematurely, so resampling "I", "M" still stops
    # cleanly on "FIM" across a requeue boundary (and a repeated banned resample still preserves "F").
    gen, tok = _gen(max_pages = 4)
    V = gen.padded_vocab_size
    job = _job(
        gen, 255,
        max_new_tokens = 6,
        max_rq_tokens = 2,
        banned_strings = ["x", "y"],
        stop_conditions = ["FIM"],
        return_probs = True,
    )
    # Token 1: "F" held as partial prefix of stop string "FIM"
    r1 = _step(job, tok["F"], with_meta = True)
    assert r1.get("text", "") == "" and not r1["eos"] and job.held_text == "F"
    # Token 2: "x" matches banned_strings and rewinds; "F" must NOT be emitted
    r2 = _step(job, tok["x"], with_meta = True)
    assert r2["suppressed_text"] == "x" and r2.get("text", "") == "" and not r2["eos"]
    assert job.held_text == "F" and len(job.held_tokens) == 1 and len(job.held_probs) == 1
    assert job.checkpoint is not None and job.checkpoint["offset"] == 0
    assert tok["x"] in job.checkpoint["explored_tokens"]
    # Second banned resample ("y") at the same position: set_checkpoint() re-snapshots "F", still held
    r2b = _step(job, tok["y"], with_meta = True)
    assert r2b["suppressed_text"] == "y" and r2b.get("text", "") == "" and not r2b["eos"]
    assert job.held_text == "F" and len(job.held_tokens) == 1 and len(job.held_probs) == 1
    assert set(job.checkpoint["explored_tokens"]) == {tok["x"], tok["y"]}
    # Resampled Token 2: "I" -> held as "FI" and triggers requeue carrying held_text="FI"
    r3 = _step(job, tok["I"], with_meta = True)
    assert r3.get("text", "") == "" and not r3["eos"] and r3.get("requeue")
    assert job.held_text == "FI" and len(job.held_tokens) == 2 and len(job.held_probs) == 2
    job.deallocate_pages()
    job = job.prepare_for_requeue()
    job.allocate_pages()
    job.time_first_prefill = job.time_first_token = job.time_enqueue
    job.sequences[0].prefill_complete = True
    job.sequences[0].kv_position = len(job.sequences[0].input_ids)
    for page in job.sequences[0].allocated_pages:
        page.kv_position = min(PAGE_SIZE, max(0, job.sequences[0].kv_position - job.sequences[0].allocated_pages.index(page) * PAGE_SIZE))
    assert job.held_text == "FI" and len(job.held_tokens) == 2 and len(job.held_probs) == 2
    # Token 3: "M" completes stop string "FIM" cleanly with empty completion
    r4 = _step(job, tok["M"], with_meta = True)
    assert r4["eos"] and r4["eos_reason"] == "stop_string" and r4["eos_triggering_string"] == "FIM"
    assert r4["full_completion"] == "" and r4.get("text", "") == ""

    # End-to-end _run reproduction matching Astra's exact sequence: F -> x (banned) -> I -> M -> y, y
    gen2, tok2 = _gen(max_pages = 4)
    job2 = _job(gen2, 255, max_new_tokens = 5, max_rq_tokens = 2, banned_strings = ["x"], stop_conditions = ["FIM"])
    plan = lambda kept: [tok2["F"], tok2["x"], tok2["M"], tok2["y"], tok2["y"]][len(kept)]
    events, requeues = _run(gen2, job2, plan, alt = tok2["I"], banned = ("x",))
    last = events[-1]
    assert last["eos"] and last["eos_reason"] == "stop_string" and last["eos_triggering_string"] == "FIM"
    assert last["full_completion"] == "" and "".join(e.get("text", "") for e in events) == ""


def test_fallback_rewind_without_reserve_preserves_partial_stop_prefix():
    # Regression (Astra P1-1 fallback path): when a partial banned hold at the requeue boundary has no
    # room past the segment (hold() fallback rewind), a prior partial stop-string prefix ("F" for "FIM")
    # must stay held with its metadata intact so a clean continuation flushes both or completes "FIM".
    gen, tok = _gen(max_pages = 2)
    V = gen.padded_vocab_size
    job = _job(
        gen, 255,
        max_new_tokens = 6,
        max_rq_tokens = 2,
        banned_strings = ["xy"],
        stop_conditions = ["FIM"],
        return_probs = True,
    )
    # Force no room past the requeue boundary by keeping only 1 allocated page (cap=256)
    job.sequences[0].allocated_pages = job.sequences[0].allocated_pages[:1]
    r1 = _step(job, tok["F"], with_meta = True)
    assert r1.get("text", "") == "" and job.held_text == "F"
    # "x" is a partial prefix of "xy" at requeue_due with no room -> fallback rewind must keep "F" held
    r2 = _step(job, tok["x"], with_meta = True)
    assert r2["suppressed_text"] == "x" and r2.get("text", "") == "" and not r2["eos"]
    assert job.held_text == "F" and len(job.held_tokens) == 1 and len(job.held_probs) == 1
    # Clean non-stop token ("y") after rewind flushes BOTH "F" and "y" with both probs intact
    r3 = _step(job, tok["y"], with_meta = True)
    assert r3["text"] == "Fy"
    assert list(r3["token_probs"].squeeze(0).tolist()) == pytest.approx([tok["F"] / V, tok["y"] / V])
    assert r3.get("requeue")
