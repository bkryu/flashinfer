# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The ranged batch-invariant attention class behind ``batch_invariant=True`` on
``BatchPrefillWithCausalBidirectionalRangesWrapper``: a query token sees its causal keys and one key range of its request.
Bitwise tests (a token without a range has the causal class's bits; a token's bits depend on its own row alone), an fp32
reference for the mask itself, the device-free checks of the term, the planner and the receipt, and the typed refusals."""

import copy
import importlib.util
import math
import os

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.attention.batch_invariant.wrappers import ATTENTION_ARCHS

_base_spec = importlib.util.spec_from_file_location(
    "_bi_attention_base",
    os.path.join(os.path.dirname(__file__), "test_batch_invariant_attention.py"),
)
assert _base_spec is not None and _base_spec.loader is not None
_base = importlib.util.module_from_spec(_base_spec)
_base_spec.loader.exec_module(_base)
Problem, bits, workspace = _base.Problem, _base.bits, _base.workspace

needs_device = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not bi.is_supported_device(torch.device("cuda"), ATTENTION_ARCHS),
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)

RANGES_WRAPPER = "BatchPrefillWithCausalBidirectionalRangesWrapper"
FINGERPRINTS = {
    64: "attn-bf16-d64-br-79871238fea8278a",
    128: "attn-bf16-d128-br-d9243bef6256a86d",
    256: "attn-bf16-d256-br-22d7e4213307d326",
}


# ------------------------------------------------------------------------------------------------------ problems
def span_rows(pr, spans):
    """The wrapper's range tensor for ``pr``: ``spans[r]`` lists request ``r``'s disjoint inclusive ``(start, end)`` spans in
    absolute key positions; a query token inside a span gets that span's row, every other token ``(-1, -1)``."""
    rows = []
    for ql, kl, sp in zip(pr.q_lens, pr.kv_lens, spans, strict=True):
        for i in range(ql):
            p = kl - ql + i
            hit = [se for se in sp if se[0] <= p <= se[1]]
            rows.append(list(hit[0]) if hit else [-1, -1])
    return torch.tensor(rows, dtype=torch.int32, device=pr.device).reshape(-1, 2)


def make_wrapper(pr, layout="NHD", ws=None, **plan_kw):
    w = flashinfer.BatchPrefillWithCausalBidirectionalRangesWrapper(
        ws if ws is not None else workspace(pr.device),
        layout,
        head_dim_qk=pr.D,
        head_dim_vo=pr.D,
        batch_invariant=True,
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        **plan_kw,
    )
    return w


def run_ranges(
    pr, ranges, causal_window=-1, range_window=-1, layout="NHD", ws=None, **run_kw
):
    return make_wrapper(pr, layout, ws).run(
        pr.q,
        pr.cache(layout),
        ranges,
        causal_window_left=causal_window,
        range_window_left=range_window,
        **run_kw,
    )


def run_causal(pr, window_left=-1, layout="NHD"):
    return _base.run_paged_prefill(pr, layout, window_left)


def reference(pr, ranges, causal_window=-1, range_window=-1):
    """fp32 attention under the wrapper's mask, ``(causal AND causal window) OR (in range AND range window)``: the yardstick
    for the mask and the accuracy (never for bits)."""
    outs = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        v = pr.v_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        pos = torch.arange(kl - ql, kl, device=pr.device)[:, None]
        key = torch.arange(kl, device=pr.device)[None, :]
        mask = key <= pos
        if causal_window >= 0:
            mask &= pos - key <= causal_window
        r = ranges[tok_q : tok_q + ql].to(torch.int64)
        in_range = (key >= r[:, :1]) & (key <= r[:, 1:])
        if range_window > 0:
            in_range &= pos - key < range_window
        mask |= in_range
        s = s.masked_fill(~mask[None], float("-inf"))
        outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), v))
        tok_q += ql
        tok_kv += kl
    return torch.cat(outs)


def close(out, ref):
    err = (out.float() - ref).abs().max().item()
    return err < 2e-2 + 1e-2 * ref.abs().max().item()


def offsets(pr):
    return [0] + torch.cumsum(torch.tensor(pr.q_lens), 0).tolist()


# ------------------------------------------------------------------------------------------------------ device-free
@pytest.mark.parametrize("D", [64, 128, 256])
def test_receipt_of_the_ranged_class(D):
    """The ranged class has its own receipt per head dim, next to the causal one (which does not move)."""
    from flashinfer.attention.batch_invariant import spec

    fp = bi.fingerprint(RANGES_WRAPPER, head_dim=D)
    assert fp == FINGERPRINTS[D]
    causal = bi.fingerprint(
        "BatchPrefillWithPagedKVCacheWrapper", head_dim=D, causal=True
    )
    assert causal == spec.FINGERPRINTS[D] and fp != causal
    assert bi.class_name(RANGES_WRAPPER) == "attention.bf16"
    with pytest.raises(TypeError):
        bi.fingerprint(RANGES_WRAPPER, head_dim=D, batch=8)
    with pytest.raises(
        TypeError
    ):  # the wrapper has one mask mode: its receipt takes no `causal`
        bi.fingerprint(RANGES_WRAPPER, head_dim=D, causal=False)


def test_a_row_without_a_range_has_the_causal_term():
    """The ranged row with no range, an empty range or a range inside its causal keys is the causal row, node for node (the
    same digest); a range that adds a key changes the term."""
    from flashinfer.attention.batch_invariant.spec import AttentionSpec, RowSpec
    from flashinfer.batch_invariant.fp_interface.term import fingerprint

    spec = AttentionSpec(64, T=16, C=32)
    for p, win in ((40, -1), (40, 20), (7, -1), (100, 0)):
        causal = fingerprint(spec.output(RowSpec(p=p, window_left=win), 0))
        lo = 0 if win < 0 else max(0, p - win)
        for same in ((0, 0), (9, 9), (50, 3), (lo, p + 1), (p, p + 1)):
            row = RowSpec(p=p, window_left=win, brange=same)
            assert fingerprint(spec.output(row, 0)) == causal, (p, win, same)
        for other in ((p + 1, p + 2), (p - 3, p + 40), (0, 200)):
            row = RowSpec(p=p, window_left=win, brange=other)
            assert fingerprint(spec.output(row, 0)) != causal, (p, win, other)
    # a row inside its range with no window sees a prefix: the causal row at the range's last key, for the same query row
    a = spec.output(RowSpec(p=20, brange=(10, 71)), 1)
    b = spec.output(RowSpec(p=70), 1)
    assert fingerprint(a) == fingerprint(b)
    # a range behind the window leaves tiles and a chunk without a key between the two parts
    holed = RowSpec(p=100, window_left=3, brange=(5, 20))
    assert [k for k in range(101) if holed.visible(k)] == list(range(5, 20)) + list(
        range(97, 101)
    )
    from flashinfer.attention.batch_invariant.spec import present_chunks, chunk_len

    C = chunk_len(64)
    wide = RowSpec(p=4 * C + 5, window_left=2, brange=(C - 1, C + 1))
    assert present_chunks(wide, 64) == [0, 1, 4]


def test_planner_takes_the_hull_of_the_visible_keys():
    """A row block's tiles and chunks cover its tokens' causal keys and ranges; without a range the plan is the causal one."""
    from flashinfer.attention.batch_invariant import plan as P

    qo, kv_indptr, last = [0, 300, 1000], [0, 44, 144], [12, 16]  # kv 700 and 1600
    kw = dict(Hq=2, Hkv=2, D=128, page=16, sm_count=148)
    none = [[0, 0]] * 1000
    causal = P.build_plan(qo, kv_indptr, last, **kw)
    kw["mask_mode"] = "key_ranges"
    with pytest.raises(AssertionError):  # the mode plans with the ranges
        P.build_plan(qo, kv_indptr, last, **kw)

    def but_field_15(desc):
        # the causal mode's page count (F_NPAGES), the ranged class's first visible key (F_KEY_LO): 0 here, no window
        assert P.F_KEY_LO == P.F_NPAGES == P.DESC_FIELDS - 1
        return [d[: P.F_KEY_LO] for d in desc]

    no_range = P.build_plan(qo, kv_indptr, last, ranges=none, **kw).desc
    assert but_field_15(no_range) == but_field_15(causal.desc)
    assert all(d[P.F_KEY_LO] == 0 for d in no_range)
    import numpy as np

    zeros = P.build_plan(
        qo, kv_indptr, last, ranges=np.zeros((1000, 2), np.int32), **kw
    ).desc
    assert zeros == no_range
    ranges = [list(r) for r in none]
    for i in range(
        300, 364
    ):  # request 1, tokens 0..63 (positions 900..963): keys [1000, 1500)
        ranges[i] = [1000, 1500]
    for i in range(
        0, 4
    ):  # request 0, tokens 0..3 (positions 400..403) under a window: keys [10, 20) behind it
        ranges[i] = [10, 20]
    plan = P.build_plan(
        qo,
        kv_indptr,
        last,
        window_left=100,
        split_policy="fused",
        ranges=ranges,
        **kw,
    )
    by_block = {(d[P.F_REQ], d[P.F_QTOK0]): d for d in plan.desc if d[P.F_KVHEAD] == 0}
    assert by_block[(1, 0)][P.F_TILE_HI] == -(-1500 // 128)
    assert by_block[(1, 0)][P.F_CHUNK_HI] == -(-1500 // 512)
    assert by_block[(1, 0)][P.F_TILE_LO] == (900 - 100) // 128
    assert by_block[(1, 128)][P.F_TILE_HI] == -(-(900 + 256) // 128)
    assert by_block[(0, 0)][P.F_TILE_LO] == 0 and by_block[(0, 0)][P.F_CHUNK_LO] == 0
    assert by_block[(0, 128)][P.F_TILE_LO] == (400 + 128 - 100) // 128
    as_array = P.build_plan(
        qo,
        kv_indptr,
        last,
        window_left=100,
        split_policy="fused",
        ranges=np.array(ranges, dtype=np.int32),
        **kw,
    )
    assert as_array.desc == plan.desc
    # a range past the request's keys is an input error whatever the interpreter's optimisation level
    with pytest.raises(ValueError, match="outside the request's keys"):
        bad = [list(r) for r in none]
        bad[0] = [0, 701]  # past the request's keys
        P.build_plan(qo, kv_indptr, last, ranges=bad, **kw)
    with pytest.raises(ValueError, match="outside the request's keys"):
        P.build_plan(qo, kv_indptr, last, ranges=np.array(bad, dtype=np.int32), **kw)


def test_planner_gives_each_unit_the_first_key_its_rows_see():
    """Field 15 under the two modes whose keys are data (``F_KEY_LO``; ``F_NPAGES`` under the others, the Swaps body's): the
    first key any row of the unit's row block sees, below which the row body zeroes the V rows of the unit's first tile (a NaN
    the caller left there would reach P V as +0 * NaN). Key ranges: the first row's window start or a smaller range start of the
    block; key sets: the smallest first visible key of the block's rows (``KeySets.key_first``, ``build_plan``'s ``key_first``),
    the request's key count for a block without a visible key; 0 when no bound is known: no window, no summary, and the host
    arrays of the fixed launches' planner, which reads nothing of the sets back (the launch writes the field on the device)."""
    import numpy as np

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    qo, kv_indptr, last = [0, 300, 1000], [0, 44, 144], [12, 16]  # kv 700 and 1600
    kv_lens = [700, 1600]
    kw = dict(Hq=2, Hkv=2, D=128, page=16, sm_count=148, split_policy="split")
    for mode in ("causal", "non_causal"):
        window = 100 if mode == "causal" else -1
        plan = P.build_plan(
            qo, kv_indptr, last, window_left=window, mask_mode=mode, **kw
        )
        assert all(
            d[P.F_NPAGES] == kv_indptr[d[P.F_REQ] + 1] - kv_indptr[d[P.F_REQ]]
            for d in plan.desc
        )
    ranges = [[0, 0]] * 1000
    # request 0, block 0: a range behind the window; block 1: one below its window and one inside it; request 1, block 0: a
    # range ahead of the tokens
    ranges[0:4] = [[10, 20]] * 4
    ranges[200:202] = [[350, 360], [500, 520]]
    ranges[300:364] = [[1000, 1500]] * 64
    for window in (100, -1):
        plan = P.build_plan(
            qo,
            kv_indptr,
            last,
            window_left=window,
            mask_mode="key_ranges",
            ranges=ranges,
            **kw,
        )
        assert len(plan.desc) > len({(d[0], d[1], d[3]) for d in plan.desc})  # split
        for d in plan.desc:
            b, tok0, ntok = d[P.F_REQ], d[P.F_QTOK0], d[P.F_ROWS]
            p0 = kv_lens[b] - (qo[b + 1] - qo[b]) + tok0
            seg = ranges[qo[b] + tok0 : qo[b] + tok0 + ntok]
            want = max(0, p0 - window) if window >= 0 else 0
            want = min([want] + [a for a, e in seg if a < e])
            assert d[P.F_KEY_LO] == want, (window, b, tok0)
        if window >= 0:
            got = {(d[P.F_REQ], d[P.F_QTOK0]): d[P.F_KEY_LO] for d in plan.desc}
            assert got[(0, 0)] == 10 and got[(0, 128)] == 350
            assert got[(1, 0)] == 900 - 100 and got[(0, 256)] == 400 + 256 - 100
    # key sets: 70 tokens over 1500 keys, row blocks of 32 tokens
    m = torch.zeros(70, 1500, dtype=torch.bool)
    m[0, 700:705] = True
    m[31, 1200] = True
    m[40, 3] = True
    m[41, 129] = True
    ks = engine.pack_key_sets([70], [1500], m.reshape(-1))
    packed = _base._packed([m], "cpu")
    assert engine.pack_key_sets([70], [1500], None, packed).key_first == ks.key_first
    assert ks.key_first[0] == 700 and ks.key_first[31] == 1200
    assert ks.key_first[40] == 3 and ks.key_first[41] == 129
    assert ks.key_first[1] == 1500  # no visible key: kv_len
    assert engine.pack_key_sets([2, 1], [0, 5], torch.ones(5)).key_first == [0, 0, 0]
    kws = dict(Hq=32, Hkv=8, D=128, page=1, split_policy="fused", mask_mode="key_set")
    tiles = (ks.tile_first, ks.tile_last)
    full = P.build_plan(
        [0, 70], [0, 1500], [1], key_tiles=tiles, key_first=ks.key_first, **kws
    )
    got = {d[P.F_QTOK0]: d[P.F_KEY_LO] for d in full.desc}
    assert got == {0: 700, 32: 3, 64: 1500}  # block 2 has no visible key: kv_len
    for plan in (
        P.build_plan([0, 70], [0, 1500], [1], key_tiles=tiles, **kws),
        P.build_plan([0, 70], [0, 1500], [1], **kws),
    ):
        assert all(d[P.F_KEY_LO] == 0 for d in plan.desc)
    with pytest.raises(AssertionError, match="key_first is read with key_tiles"):
        P.build_plan([0, 70], [0, 1500], [1], key_first=ks.key_first, **kws)
    # the array planner (fixed launches): no summary, and the same-shape shortcut keeps the 0
    arr = dict(mask_mode="key_set", vis_rows=np.array([3]))
    first = P.build_array_plan(np.array([70]), np.array([1500]), 32, 8, 128, **arr)
    nxt = P.build_array_plan(
        np.array([70]), np.array([1501]), 32, 8, 128, previous=first, **arr
    )
    assert nxt.shape is first.shape
    for plan in (first, nxt):
        assert all(d[P.F_KEY_LO] == 0 for d in plan.desc)
        assert all(r[P.F_KEY_LO] == 0 for r in P.pair_units_array(plan.desc_array))


def test_descriptor_table_carries_the_ranges():
    """The requests' range blocks follow the unit rows: per request its tokens' pairs in token order, eight per table row, every
    request from a table row; a unit's F_VIS is the table row of its request's block."""
    import numpy as np
    import torch

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.plan import (
        DESC_FIELDS,
        F_REQ,
        F_VIS,
        RANGE_ROW_TOKENS,
    )

    qo = [0, 11, 11, 19]  # requests of 11, 0 and 8 tokens
    ranges = np.array([[i, i + 5] for i in range(19)], dtype=np.int32)
    vis = engine.pack_key_ranges(ranges, qo)
    assert vis.row_start == [0, 2, 2] and vis.rows == 3
    assert vis.words.numel() == 3 * DESC_FIELDS
    units = torch.full((4, DESC_FIELDS), 7, dtype=torch.int32)
    units[:, F_REQ] = torch.tensor([0, 2, 0, 2])
    table = engine.append_row_visibility(units.clone(), vis).tolist()
    assert [r[F_VIS] for r in table[:4]] == [4, 6, 4, 6]
    assert all(
        r[f] == 7
        for r in table[:4]
        for f in range(DESC_FIELDS)
        if f not in (F_REQ, F_VIS)
    )
    assert len(table) == 4 + 3
    for b in (0, 2):
        for i in range(qo[b + 1] - qo[b]):
            row = table[4 + vis.row_start[b] + i // RANGE_ROW_TOKENS]
            col = 2 * (i % RANGE_ROW_TOKENS)
            assert row[col : col + 2] == ranges[qo[b] + i].tolist()
    # the padding behind a request's last token is zero (no range)
    assert table[4 + 1][2 * 3 :] == [0] * (DESC_FIELDS - 6)
    # the key-set mode's blocks go through the same append
    ks = engine.pack_key_sets([2, 0, 1], [130, 5, 40], torch.ones(2 * 130 + 40))
    t2 = engine.append_row_visibility(units.clone(), ks)
    assert t2[:4, F_VIS].tolist() == [4 + ks.row_start[b] for b in (0, 2, 0, 2)]
    assert t2.shape[0] == 4 + ks.rows


def test_kernel_identity_carries_the_mask_mode():
    from flashinfer.attention.batch_invariant.blocks.compile import kernel_name
    from flashinfer.attention.batch_invariant.fixup import get_fixup  # noqa: F401
    from flashinfer.attention.batch_invariant.spec import MASK_MODES

    args = (128, 4, 16, 4, 1, False, False, True, 228 << 10)
    causal = kernel_name(*args)
    assert kernel_name(*args, mask_mode="causal") == causal
    assert kernel_name(*args, mask_mode="non_causal") == causal + "_nc"
    assert kernel_name(*args, mask_mode="key_ranges") == causal + "_br"
    assert kernel_name(*args, mask_mode="key_set") == causal + "_mk"
    assert set(MASK_MODES) == {"causal", "non_causal", "key_ranges", "key_set"}
    with pytest.raises(
        TypeError
    ):  # the mode is keyword-only: it cannot land in another flag's position
        kernel_name(*args, "key_ranges")
    with pytest.raises(ValueError):
        kernel_name(*args, mask_mode="ranged")


def test_one_dataflow_over_the_visible_set():
    """What a row sees is the only difference between the mask modes: a key-range row, the key-set row with the same visible
    set (over the hull or a longer request) and, when the range adds no key, the causal row are ONE term object; the three
    receipts are the published digests."""
    import random

    from flashinfer.attention.batch_invariant import spec
    from flashinfer.attention.batch_invariant.spec import AttentionSpec, RowSpec

    assert spec.MASK_MODES == ("causal", "non_causal", "key_ranges", "key_set")
    S = AttentionSpec(64, T=16, C=32)
    rng = random.Random(3)
    rows = [spec.ranged_sample_row(16, 32)]
    for _ in range(40):
        p = rng.randrange(0, 150)
        a = rng.randrange(0, 180)
        rows.append(
            RowSpec(
                p=p,
                window_left=rng.choice([-1, 0, 3, 40]),
                row=rng.randrange(4),
                brange=(a, a + rng.choice([0, 1, 7, 33, 90])),
            )
        )
    for r in rows:
        assert r.mask_mode == "key_ranges"
        ks = r.as_key_set()
        assert ks.mask_mode == "key_set" and ks.key_set() == r.key_set()
        longer = r.as_key_set(r.L + 77)
        causal = RowSpec(p=r.p, window_left=r.window_left, row=r.row)
        for d in (0, 3):
            t = S.output(r, d)
            assert S.output(ks, d) is t and S.output(longer, d) is t
            assert (S.output(causal, d) is t) == (r.key_set() == causal.key_set())
        # the empty range is the causal row, and the causal row is the key-set row of its causal range
        none = RowSpec(p=r.p, window_left=r.window_left, row=r.row, brange=(5, 5))
        assert S.output(none, 1) is S.output(causal, 1)
        assert S.output(causal.as_key_set(r.p + 9), 1) is S.output(causal, 1)
    with pytest.raises(AssertionError):  # a row states its keys one way
        RowSpec(p=3, kv_len=8, keys=frozenset({1}), brange=(0, 2))
    for D in (64, 128, 256):
        assert spec.spec_fingerprint(D) == spec.FINGERPRINTS[D]
        assert spec.spec_fingerprint(D, mask_mode="key_ranges") == FINGERPRINTS[D]
        assert (
            spec.spec_fingerprint(D, mask_mode="key_set") == spec.MASK_FINGERPRINTS[D]
        )
        with pytest.raises(TypeError):  # keyword-only
            spec.spec_fingerprint(D, -1, "key_ranges")
    with pytest.raises(ValueError):
        spec.spec_fingerprint(64, mask_mode="ranged")


NON_CAUSAL_FINGERPRINTS = {
    64: "attn-bf16-d64-nc-5c64fc377eb66759",
    128: "attn-bf16-d128-nc-421e018610a7f93c",
    256: "attn-bf16-d256-nc-603c24eeb8691c0a",
}


def test_non_causal_is_one_value_of_the_mode_switch():
    """The non-causal class is the fourth declared value of the one switch, under the names it was published with: the
    ``_nc`` objects and the ``nc-`` receipts. ``causal`` stays the callers' spelling of the two position-derived modes and
    names the same class as ``mask_mode``; its keys are not data (no row-visibility block, present chunks from the request's
    length), so it keeps the Swaps body, which the two data modes do not have."""
    from flashinfer.attention.batch_invariant import plan as P
    from flashinfer.attention.batch_invariant import spec
    from flashinfer.attention.batch_invariant.swaps.compile import (
        kernel_name as swaps_name,
    )
    from flashinfer.attention.batch_invariant.swaps.operands import SWAPS_MASK_MODES

    assert spec.mask_mode_of_causal(True) == "causal"
    assert spec.mask_mode_of_causal(False) == "non_causal"
    assert P.MASK_SUFFIX["non_causal"] == "_nc" and P.MASK_SUFFIX["causal"] == ""
    assert not P.keys_are_data("causal") and not P.keys_are_data("non_causal")
    assert P.keys_are_data("key_ranges") and P.keys_are_data("key_set")
    assert SWAPS_MASK_MODES == ("causal", "non_causal")
    args = (128, 4, 16, 8, False, 228 << 10, True)
    assert swaps_name(*args, mask_mode="non_causal") == swaps_name(*args) + "_nc"
    assert swaps_name(*args, mask_mode="causal") == swaps_name(*args)
    for mode in ("key_ranges", "key_set", "ranged"):
        with pytest.raises(ValueError):
            swaps_name(*args, mask_mode=mode)
    with pytest.raises(TypeError):  # keyword-only, as on the row body
        swaps_name(*args, "non_causal")
    for D in (64, 128, 256):
        nc = spec.spec_fingerprint(D, mask_mode="non_causal")
        assert nc == NON_CAUSAL_FINGERPRINTS[D]
        assert nc == spec.spec_fingerprint(D, causal=False)
        assert nc == spec.spec_fingerprint(D, -1, False)
        assert spec.spec_fingerprint(D, causal=True) == spec.FINGERPRINTS[D]
        for op in (
            "BatchPrefillWithPagedKVCacheWrapper",
            "BatchPrefillWithRaggedKVCacheWrapper",
        ):
            assert bi.fingerprint(op, head_dim=D, causal=False) == nc
        with pytest.raises(ValueError):  # the mode is stated once
            spec.spec_fingerprint(D, causal=False, mask_mode="non_causal")
        with pytest.raises(ValueError):  # no window in the non-causal class
            spec.spec_fingerprint(D, 4, mask_mode="non_causal")
    receipts = {spec.spec_fingerprint(128, mask_mode=mode) for mode in spec.MASK_MODES}
    assert len(receipts) == 4


def test_non_causal_row_is_the_row_of_the_same_visible_set_in_every_mode():
    """A non-causal row sees ``[0, kv_len)``. The causal row at the request's last position, the key-set row of an all-ones
    mask and the key-range row whose range is ``[0, kv_len)`` (whatever its window) have the same visible set, hence are ONE
    term object; a row that sees one key less is another term."""
    import random

    from flashinfer.attention.batch_invariant.spec import AttentionSpec, RowSpec

    rng = random.Random(11)
    for D, T, C in ((64, 16, 32), (128, 16, 32), (256, 16, 32), (64, 32, 64)):
        S = AttentionSpec(D, T=T, C=C)
        for _ in range(12):
            kv_len = rng.choice([1, 15, 16, 17, 31, 32, 33, 64, 77, 130])
            p = rng.randrange(kv_len)
            rid = rng.randrange(4)
            nc = RowSpec(p=p, row=rid, causal=False, kv_len=kv_len)
            assert nc.mask_mode == "non_causal"
            assert nc.key_set() == frozenset(range(kv_len))
            last = RowSpec(p=kv_len - 1, row=rid)
            ones = RowSpec(p=0, row=rid, kv_len=kv_len, keys=frozenset(range(kv_len)))
            whole = [
                RowSpec(p=p, window_left=w, row=rid, brange=(0, kv_len))
                for w in (-1, 0, 5)
            ]
            assert ones.mask_mode == "key_set" and whole[0].mask_mode == "key_ranges"
            for d in (0, 2):
                t = S.output(nc, d)
                assert S.output(last, d) is t and S.output(ones, d) is t
                assert S.output(nc.as_key_set(), d) is t
                assert all(S.output(r, d) is t for r in whole)
                if kv_len > 1:
                    fewer = RowSpec(
                        p=0, row=rid, kv_len=kv_len, keys=frozenset(range(kv_len - 1))
                    )
                    assert S.output(fewer, d) is not t
    with pytest.raises(
        AssertionError
    ):  # a non-causal row takes no key set, no range and no window
        RowSpec(p=3, causal=False, kv_len=8, keys=frozenset({1}))
    with pytest.raises(AssertionError):
        RowSpec(p=3, causal=False, kv_len=8, brange=(0, 2))
    with pytest.raises(AssertionError):
        RowSpec(p=3, window_left=2, causal=False, kv_len=8)


def test_planner_gives_the_non_causal_mode_the_request_key_range():
    """``build_plan`` under the four modes: the non-causal row blocks span the request's whole key range, as the key-set blocks
    without a summary and the key-range blocks whose every token's range is the whole request do -- the same tiles and chunks
    -- and only the two position-derived modes may take the Swaps body."""
    from flashinfer.attention.batch_invariant import plan as P

    qo, kv, last = [0, 700, 703], [0, 90, 96], [16, 5]
    kw = dict(split_policy="fused")
    geo = lambda plan: [  # noqa: E731
        (
            d[P.F_REQ],
            d[P.F_QTOK0],
            d[P.F_TILE_LO],
            d[P.F_TILE_HI],
            d[P.F_CHUNK_LO],
            d[P.F_CHUNK_HI],
        )
        for d in plan.desc
    ]
    nc = P.build_plan(qo, kv, last, 32, 8, 128, 16, mask_mode="non_causal", **kw)
    ks = P.build_plan(qo, kv, last, 32, 8, 128, 16, mask_mode="key_set", **kw)
    kv_lens = P.kv_lengths(kv, last, 16)
    ranges = [(0, kv_lens[0])] * 700 + [(0, kv_lens[1])] * 3
    kr = P.build_plan(
        qo, kv, last, 32, 8, 128, 16, mask_mode="key_ranges", ranges=ranges, **kw
    )
    causal = P.build_plan(qo, kv, last, 32, 8, 128, 16, **kw)
    assert geo(nc) == geo(ks) == geo(kr) != geo(causal)
    # keyword-only: the mode cannot be bound by position (a positional string would land in another parameter)
    import inspect

    for fn in (P.build_plan, P.build_array_plan):
        assert inspect.signature(fn).parameters["mask_mode"].kind is (
            inspect.Parameter.KEYWORD_ONLY
        )
    with pytest.raises(AssertionError):  # no window in the non-causal class
        P.build_plan(qo, kv, last, 32, 8, 128, 16, 4, mask_mode="non_causal")
    P.build_plan(qo, kv, last, 32, 8, 128, 16, mask_mode="non_causal", small_swap=True)
    for mode, extra in (("key_set", {}), ("key_ranges", dict(ranges=ranges))):
        with pytest.raises(AssertionError):
            P.build_plan(
                qo, kv, last, 32, 8, 128, 16, mask_mode=mode, small_swap=True, **extra
            )


def test_workspace_size_follows_the_mapped_mode():
    """The sizing call maps its arguments onto the mode as ``plan()`` does: a masked plan is sized as the explicit-key-set
    class whatever ``causal`` says (every request's whole key range, like the non-causal class), an unmasked one as the causal
    or the non-causal class, and the ranges wrapper's as the ranged class whatever ``causal`` says (the upper bound over its
    ranges: every token's whole request)."""
    from flashinfer.attention.batch_invariant.spec import chunk_len

    L = 2 * chunk_len(128)
    i32 = _base._i32
    request = (i32([0, L]), i32([0, L // 16]), i32([16]), 2, 2, 128, 16)
    paged = _base._host_delegate("prefill")
    causal = paged.workspace_bytes(*request, causal=True)
    non_causal = paged.workspace_bytes(*request, causal=False)
    assert 0 < causal < non_causal
    for flag in (True, False):
        assert paged.workspace_bytes(*request, causal=flag, masked=True) == non_causal
    # a masked plan may hold more query tokens than keys and takes a window; an unmasked non-causal one takes no window
    assert paged.workspace_bytes(*request, 5, causal=False, masked=True) >= 0
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        paged.workspace_bytes(*request, 5, causal=False)
    more = (i32([0, 40]), i32([0, 1]), i32([9]), 2, 2, 128, 16)
    assert paged.workspace_bytes(*more, causal=True, masked=True) == 0
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        paged.workspace_bytes(*more, causal=True)
    ranged = _base._host_delegate("ranges")
    assert (
        ranged.workspace_bytes(*request, causal=False)
        == ranged.workspace_bytes(*request, causal=True)
        == non_causal
    )
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # the ranged rows are bottom-right aligned
        ranged.workspace_bytes(*more, causal=False)


def test_engine_takes_one_mask_mode_per_plan():
    from flashinfer.attention.batch_invariant import engine

    qo = torch.tensor([0, 4])
    kv = torch.tensor([0, 1])
    last = torch.tensor([16])
    ks = engine.pack_key_sets([4], [16], torch.ones(64))
    # two inputs that are each valid on their own: the refusal is the one of stating two modes
    ranges = torch.zeros(4, 2, dtype=torch.int32)
    engine.plan_attention(qo, kv, last, 8, 8, 128, 16, device="cpu", ranges=ranges)
    engine.plan_attention(qo, kv, last, 8, 8, 128, 16, device="cpu", key_sets=ks)
    with pytest.raises(ValueError, match="not both"):
        engine.plan_attention(
            qo, kv, last, 8, 8, 128, 16, device="cpu", key_sets=ks, ranges=ranges
        )
    with pytest.raises(ValueError):  # the key_ranges mode is sized with the ranges
        engine.workspace_bytes(qo, kv, last, 8, 8, 128, 16, mask_mode="key_ranges")
    with pytest.raises(ValueError):
        engine.workspace_bytes(
            qo, kv, last, 8, 8, 128, 16, ranges=torch.zeros(4, 2, dtype=torch.int32)
        )


# ------------------------------------------------------------------------------------------------------ on the device
SPANS = [
    [(100, 139), (600, 1100)],  # inside a tile; across tiles and the first chunk end
    [(1600, 2200), (2300, 2301)],  # partly before the scheduled tokens
    [],
    [(0, 2047)],  # the whole request
]


def span_problem(D, Hq=32, Hkv=8, page=16, seed=21):
    return Problem(
        [1200, 800, 64, 2048], [1200, 2400, 3000, 2048], Hq, Hkv, D, page, seed=seed
    )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("Hq,Hkv", [(32, 8), (8, 8)])
def test_matches_reference(D, Hq, Hkv):
    pr = span_problem(D, Hq, Hkv)
    ranges = span_rows(pr, SPANS)
    assert close(run_ranges(pr, ranges), reference(pr, ranges))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_random_ranges_match_reference(D):
    """Arbitrary rows (the wrapper does not require a token to lie inside its range): ranges ahead of, behind and around the
    token, negative starts, ends past the request, inverted rows, with and without the two windows."""
    pr = Problem([700, 257, 33], [1500, 257, 2100], 16, 4, D, 16, seed=22)
    g = torch.Generator().manual_seed(5)
    rows = []
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        start = torch.randint(-50, kl + 50, (ql,), generator=g)
        length = torch.randint(-20, 900, (ql,), generator=g)
        keep = torch.rand(ql, generator=g) < 0.7
        rows.append(
            torch.where(
                keep[:, None],
                torch.stack((start, start + length), dim=1),
                torch.full((ql, 2), -1),
            )
        )
    ranges = torch.cat(rows).to(torch.int32).to(pr.device)
    for cw, rw in ((-1, -1), (300, 0), (0, 64), (700, 200)):
        out = run_ranges(pr, ranges, cw, rw)
        assert close(out, reference(pr, ranges, cw, rw)), (cw, rw)


def visible_masks(pr, ranges, causal_window=-1, range_window=-1):
    """The wrapper's mask of every request as ``(q_len, kv_len)`` bool tensors (host): ``(causal AND causal window) OR (in
    range AND range window)`` -- each row's visible set, the custom mask that states the same rows to the prefill wrappers."""
    out = []
    tok = 0
    host = ranges.to("cpu", torch.int64)
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        pos = torch.arange(kl - ql, kl)[:, None]
        key = torch.arange(kl)[None, :]
        mask = key <= pos
        if causal_window >= 0:
            mask &= pos - key <= causal_window
        r = host[tok : tok + ql]
        in_range = (key >= r[:, :1]) & (key <= r[:, 1:])
        if range_window > 0:
            in_range &= pos - key < range_window
        out.append(mask | in_range)
        tok += ql
    return out


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_key_range_rows_equal_the_key_set_rows_with_the_same_visible_set(D):
    """The cross-check of the two modes whose keys are data: the ranges wrapper and the paged / ragged prefill wrappers with the
    custom mask of the same visible sets give every token the same bits -- spans around the tokens, random rows ahead of and
    behind them, with and without the two windows; with no range at all both are the causal class."""
    pr = span_problem(D)
    cases = [(span_rows(pr, SPANS), -1, -1), (span_rows(pr, SPANS), 300, 0)]
    g = torch.Generator().manual_seed(11)
    rows = []
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        start = torch.randint(-50, kl + 50, (ql,), generator=g)
        length = torch.randint(-20, 900, (ql,), generator=g)
        keep = torch.rand(ql, generator=g) < 0.6
        rows.append(
            torch.where(
                keep[:, None],
                torch.stack((start, start + length), dim=1),
                torch.full((ql, 2), -1),
            )
        )
    rnd = torch.cat(rows).to(torch.int32).to(pr.device)
    cases += [(rnd, -1, -1), (rnd, 500, 100)]
    for ranges, cw, rw in cases:
        ranged = bits(run_ranges(pr, ranges, cw, rw))
        masks = visible_masks(pr, ranges, cw, rw)
        assert torch.equal(bits(_base.run_masked(pr, masks)), ranged), (cw, rw)
        assert torch.equal(bits(_base.run_masked(pr, masks, "ragged")), ranged), (
            cw,
            rw,
        )
    none = torch.full((sum(pr.q_lens), 2), -1, dtype=torch.int32, device=pr.device)
    causal = bits(run_causal(pr))
    assert torch.equal(bits(run_ranges(pr, none)), causal)
    assert torch.equal(bits(_base.run_masked(pr, visible_masks(pr, none))), causal)
    win = bits(run_causal(pr, 300))
    assert torch.equal(bits(run_ranges(pr, none, 300, 0)), win)
    assert torch.equal(bits(_base.run_masked(pr, visible_masks(pr, none, 300))), win)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_rows_without_a_range_have_the_causal_class_bits(D):
    """No range anywhere: the causal batch-invariant wrapper's bits, with and without a window. In a batch with spans, every
    token outside the spans (a whole request, or the tokens between two spans) keeps those bits."""
    pr = span_problem(D)
    none = torch.full((sum(pr.q_lens), 2), -1, dtype=torch.int32, device=pr.device)
    causal = run_causal(pr)
    assert torch.equal(bits(run_ranges(pr, none)), bits(causal))
    assert torch.equal(bits(run_ranges(pr, none, 600)), bits(run_causal(pr, 600)))
    assert torch.equal(bits(run_ranges(pr, none, 0, 77)), bits(run_causal(pr, 0)))
    ranges = span_rows(pr, SPANS)
    out = run_ranges(pr, ranges)
    plain = (ranges[:, 0] < 0).nonzero().flatten()
    assert 0 < plain.numel() < ranges.shape[0]
    assert torch.equal(bits(out[plain]), bits(causal[plain]))
    spanned = (ranges[:, 0] >= 0).nonzero().flatten()
    assert not torch.equal(bits(out[spanned]), bits(causal[spanned]))


# ------------------------------------------------------------------------------------------------------ stale pages before the first visible key
# The row body zeroes the V rows of a unit's first tile below the first key any of its rows sees (#10228): a page the caller freed
# there may hold NaN, which a masked key's +0 weight would carry into P V. Under key ranges and key sets that key is the
# planner's (plan.F_KEY_LO): a row may see keys before its position.
NAN_Q, NAN_KV, NAN_WIN = [8, 1, 300], [1000, 1201, 2000], 127


def nan_problem(D, q_lens=NAN_Q, kv_lens=NAN_KV):
    return Problem(q_lens, kv_lens, 32, 8, D, 16, seed=43)


def window_starts(pr, window):
    """Per request the first token's window start: every row of the request sees no causal key before it."""
    return [kl - ql - window for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True)]


def no_ranges(pr):
    return torch.full((sum(pr.q_lens), 2), -1, dtype=torch.int32, device=pr.device)


def set_keys(pr, keys, k=None, v=None):
    """``pr`` with the keys ``keys[r]`` of request ``r`` (absolute positions) set to ``k`` / ``v`` in every head and dim (``None``:
    unchanged), in the paged pool and in the ragged copy the references read."""
    out = copy.copy(pr)
    k_nhd, v_nhd, k_rag, v_rag = (
        t.clone() for t in (pr.k_nhd, pr.v_nhd, pr.k_rag, pr.v_rag)
    )
    idx, ptr = pr.kv_indices.tolist(), pr.kv_indptr.tolist()
    for r, ks in enumerate(keys):
        for key in ks:
            page, slot = idx[ptr[r] + key // pr.page], key % pr.page
            tok = sum(pr.kv_lens[:r]) + key
            if k is not None:
                k_nhd[page, slot] = k
                k_rag[tok] = k
            if v is not None:
                v_nhd[page, slot] = v
                v_rag[tok] = v
    out.k_nhd, out.v_nhd, out.k_rag, out.v_rag = k_nhd, v_nhd, k_rag, v_rag
    return out


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_nan_pages_before_the_window_without_a_range(D):
    """#10195's input through the ranges wrapper with no range: every page wholly before the first token's window holds NaN.
    The bits are the clean cache's and the causal wrapper's on the same pages (the ranged class without a range is the causal
    class)."""
    pr = nan_problem(D)
    lo = window_starts(pr, NAN_WIN)
    # a whole NaN page inside the window-start tile
    assert all(x // 16 * 16 > x // 128 * 128 for x in lo)
    stale = _base._nan_before(pr, lo)
    out = bits(run_ranges(stale, no_ranges(pr), NAN_WIN, 0))
    assert torch.equal(out, bits(run_ranges(pr, no_ranges(pr), NAN_WIN, 0)))
    assert torch.equal(out, bits(run_causal(stale, NAN_WIN)))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_nan_pages_below_the_lowest_range(D):
    """Every row's range starts 24 keys into its window-start tile, below the window: the page before that key is seen by no row
    and holds NaN, as does every earlier page. The bits are the clean cache's."""
    pr = nan_problem(D)
    rows, nan_lo = [], []
    for ql, lo in zip(pr.q_lens, window_starts(pr, NAN_WIN), strict=True):
        t0 = lo // 128 * 128
        assert lo - t0 > 24
        rows += [[t0 + 24, lo - 1]] * ql
        nan_lo.append(t0 + 16)
    ranges = torch.tensor(rows, dtype=torch.int32, device=pr.device)
    clean = bits(run_ranges(pr, ranges, NAN_WIN, 0))
    stale = _base._nan_before(pr, nan_lo)
    assert torch.equal(bits(run_ranges(stale, ranges, NAN_WIN, 0)), clean)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_key_sets_ignore_nan_pages_before_the_first_visible_key(D):
    """The same through a custom mask (the key-set mode): every row's set is its causal window -- folded into the mask, or a
    causal mask with the window passed as ``window_left`` --, and every page wholly before the first token's window holds NaN.
    The bits are the clean cache's."""
    pr = nan_problem(D)
    stale = _base._nan_before(pr, window_starts(pr, NAN_WIN))
    masks = visible_masks(pr, no_ranges(pr), NAN_WIN)
    clean = bits(_base.run_masked(pr, masks))
    assert torch.equal(bits(_base.run_masked(stale, masks)), clean)
    causal = visible_masks(pr, no_ranges(pr))
    assert torch.equal(
        bits(_base.run_masked(stale, causal, window_left=NAN_WIN)), clean
    )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("mode", ["key_ranges", "key_set"])
def test_the_zeroed_rows_end_at_the_first_visible_key(D, mode):
    """The bound is exact: every row's visible keys start at its range start, 21 keys into its window-start tile (inside a
    page); the key before it holds NaN and V at it is 48 (every row sees it). The bits are those of the cache without the NaN
    (a bound one key lower lets the NaN in) and match the fp32 reference (a bound one key higher drops the large value)."""
    pr = nan_problem(D)
    rows, first, before = [], [], []
    for ql, lo in zip(pr.q_lens, window_starts(pr, NAN_WIN), strict=True):
        lowest = lo // 128 * 128 + 21
        assert lowest % 16 and lowest < lo
        rows += [[lowest, lo - 1]] * ql
        first.append([lowest])
        before.append([lowest - 1])
    ranges = torch.tensor(rows, dtype=torch.int32, device=pr.device)
    big = set_keys(pr, first, v=48.0)
    stale = set_keys(big, before, k=float("nan"), v=float("nan"))
    if mode == "key_ranges":

        def run(p):
            return run_ranges(p, ranges, NAN_WIN, 0)
    else:
        masks = visible_masks(pr, ranges, NAN_WIN, 0)

        def run(p):
            return _base.run_masked(p, masks)

    out = run(stale)
    assert torch.equal(bits(out), bits(run(big)))
    assert close(out, reference(big, ranges, NAN_WIN, 0))


@needs_device
@pytest.mark.parametrize("mode", ["key_ranges", "key_set"])
def test_paired_tiles_take_the_smaller_first_key(mode):
    """The paired placement (two Q tiles of a request per CTA, one K / V stream) zeroes below the smaller of the two tiles' first
    keys: here tile A (tokens 0-31) has no range and sees keys from its window start, tile B (tokens 32-63) has a range starting
    20 keys below that in the same tile (the key before the range NaN, V at the range start 48, as above). Every unit kind,
    merge and SM count gives the clean cache's bits, and they match the fp32 reference (tile A's bound would drop B's first 20
    keys)."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.plan import F_QTOK0, F_REQ

    D = 64  # the paired placement's head dim on every SM100 part (D = 128 needs 300 KB of shared memory)
    pr = nan_problem(D, [64, 16], [1000, 700])
    lo = window_starts(pr, NAN_WIN)
    lowest = lo[0] - 20
    assert lowest // 128 == lo[0] // 128 and lowest % 16
    ranges = no_ranges(pr)
    ranges[32:64] = torch.tensor([lowest, lo[0] - 1], dtype=torch.int32)
    big = set_keys(pr, [[lowest], []], v=48.0)
    stale = set_keys(big, [[lowest - 1], []], k=float("nan"), v=float("nan"))
    ref = reference(big, ranges, NAN_WIN, 0)
    kw = {}
    if mode == "key_ranges":
        # the class's ranges [a, b): the wrapper's inclusive [start, end], (0, 0) for none
        kw["ranges"] = torch.zeros_like(ranges)
        kw["ranges"][32:64] = torch.tensor([lowest, lo[0]], dtype=torch.int32)
    window = NAN_WIN if mode == "key_ranges" else -1
    masks = visible_masks(pr, ranges, NAN_WIN, 0)
    base = engine.default_config(D=D)
    two = replace(base, softmax_wgs=2, q2=True, kv_slots=2)
    want = None
    for p in (stale, big):
        for cfg, sm in [(base, None)] + [
            (replace(two, split_policy=s, merge=m), 1)
            for s, m in (("auto", "auto"), ("split", "auto"), ("split", "inkernel"))
        ]:
            if mode == "key_set":
                kw["key_sets"] = engine.pack_key_sets(
                    pr.q_lens, pr.kv_lens, _base._flat(masks, pr.device)
                )
            planned = engine.plan_attention(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_last,
                32,
                8,
                D,
                16,
                window,
                cfg,
                None,
                pr.device,
                sm_count=sm,
                **kw,
            )
            assert (planned.plan.num_launch is not None) == cfg.q2, cfg
            if cfg.q2:
                # tiles A (tokens 0-31) and B (tokens 32-63) of request 0 share a CTA
                pairs = engine.pair_units(planned.plan.desc, 1)
                assert any(
                    a[F_REQ] == b[F_REQ] == 0 and (a[F_QTOK0], b[F_QTOK0]) == (0, 32)
                    for a, b in zip(pairs[0::2], pairs[1::2], strict=True)
                ), cfg
            out = engine.run_attention(
                planned,
                pr.q,
                p.k_nhd,
                p.v_nhd,
                pr.kv_indptr,
                pr.kv_indices,
                1.0 / math.sqrt(D),
                window,
                "NHD",
                None,
                cfg,
            )
            if want is None:
                want = bits(out)
                assert close(out, ref)
            assert torch.equal(bits(out), want), (cfg, sm, p is stale)


def window_masks(q_lens, kv_lens, window):
    """Per request the ``(q_len, kv_len)`` mask whose rows are their causal windows."""
    out = []
    for ql, kl in zip(q_lens, kv_lens, strict=True):
        pos = torch.arange(kl - ql, kl)[:, None]
        key = torch.arange(kl)[None, :]
        out.append((key <= pos) & (pos - key <= window))
    return out


def block_key_spans(q_lens, kv_lens, masks, tpt, window=-1):
    """Two ``{(request, first token of the row block): value}`` from the eager summary: the block's bound (the smallest
    ``KeySets.key_first`` of its tokens) and the end of its tile range (the largest ``KeySets.tile_last`` plus one; 0 for a
    block without a visible key)."""
    from flashinfer.attention.batch_invariant import engine

    ks = engine.pack_key_sets(
        q_lens, kv_lens, _base._flat(masks, "cpu"), window_left=window
    )
    first, end, tok = {}, {}, 0
    for b, ql in enumerate(q_lens):
        for tok0 in range(0, ql, tpt):
            block = slice(tok + tok0, tok + min(ql, tok0 + tpt))
            first[(b, tok0)] = min(ks.key_first[block])
            end[(b, tok0)] = 1 + max(ks.tile_last[block])
        tok += ql
    return first, end


def band_masks(q_lens, kv_lens, window, back):
    """``window_masks`` with every request's rows ``back`` keys before its end: token ``i`` sits at key
    ``kv_len - back - q_len + i`` and sees the ``window + 1`` keys up to it, so the keys after the last token's see no row."""
    out = []
    for ql, kl in zip(q_lens, kv_lens, strict=True):
        pos = torch.arange(kl - back - ql, kl - back)[:, None]
        key = torch.arange(kl)[None, :]
        out.append((key <= pos) & (pos - key <= window))
    return out


def nan_from(pr, first):
    """``pr`` with NaN K and V in every page of request ``r`` from key ``first[r]`` (a page's first key) on."""
    k, v = pr.k_nhd.clone(), pr.v_nhd.clone()
    idx, ptr = pr.kv_indices.tolist(), pr.kv_indptr.tolist()
    for r, key in enumerate(first):
        assert key % pr.page == 0
        pages = idx[ptr[r] + key // pr.page : ptr[r + 1]]
        k[pages] = float("nan")
        v[pages] = float("nan")
    out = copy.copy(pr)
    out.k_nhd, out.v_nhd = k, v
    return out


def test_fixed_launch_reduces_the_eager_key_spans():
    """The fixed launches' bound and tile range are the eager plan's: ``prepare_key_words`` reduces, on the masks' device and
    from the key bytes it packs, every row block's first visible key -- the smallest entry of the summary ``pack_key_sets``
    reads back for the eager planner (``KeySets.key_first``) -- and the end of its last tile holding a visible key (the
    largest ``KeySets.tile_last`` plus one), for rows without a visible key, blocks without one (the end 0, which the
    launch bounds by the request's key count), blocks of fewer tokens than a row block, requests without tokens or keys,
    and a window folded into the bits. Given a buffer, the spans are written to its first columns."""
    from flashinfer.attention.batch_invariant import engine

    g = torch.Generator().manual_seed(3)
    # the last five: requests of one row count and row width whose bytes follow each other (one reduction for the three whose
    # rows fill whole blocks of 32 and 16 tokens; 128-token blocks take them one by one)
    q_lens = [70, 0, 5, 33, 2, 64, 64, 64, 64, 40, 40]
    kv_lens = [1500, 40, 0, 129, 700, 64, 4096, 4000, 4096, 256, 256]
    masks = []
    for ql, kl in zip(q_lens, kv_lens, strict=True):
        m = torch.rand(ql, kl, generator=g) < 0.02
        if ql > 40:
            m[32:64] = False  # a row block of 32 tokens without a visible key
        masks.append(m)
    masks[7][:32, :300] = False  # one request of the run starts late
    masks[8][:, 2000:] = False  # and one ends early
    flat = _base._flat(masks, "cpu")
    for tpt in (32, 16, 128):
        for window in (-1, 40):
            _, packed, (lo, end) = engine.prepare_key_words(
                flat, q_lens, kv_lens, "cpu", window, None, True, tpt
            )
            want, want_end = block_key_spans(q_lens, kv_lens, masks, tpt, window)
            assert lo.dtype == torch.int64 and lo.numel() == len(want)
            assert end.dtype == torch.int64
            assert end.tolist() == list(want_end.values())
            # a block without a visible key: the end 0 (and the first key 0, which the launch replaces)
            none = [v == 0 for v in end.tolist()]
            got = [
                kv_lens[b] if no else v
                for v, no, (b, _) in zip(lo.tolist(), none, want, strict=True)
            ]
            assert got == list(want.values())
            assert none == [v == kv_lens[b] for (b, _), v in want.items()]
            assert not any(v for v, no in zip(lo.tolist(), none, strict=True) if no)
            # a launch's buffer: the same spans in its first columns, the rest untouched
            buf = torch.full((2, len(want) + 3), -7)
            given = engine.prepare_key_words(
                flat, q_lens, kv_lens, "cpu", window, None, True, tpt, buf
            )[2]
            assert given is buf and bool((buf[:, len(want) :] == -7).all())
            assert torch.equal(buf[:, : len(want)], torch.stack((lo, end)))
            if window < 0:
                # the request that ends early: its blocks' last visible keys sit before its last tile
                assert 0 < max(v for (b, _), v in want_end.items() if b == 8) <= 16
            if tpt == 32 and window < 0:
                assert want[(0, 32)] == 1500 and want[(2, 0)] == 0 and sum(none) >= 2
            # the words are those of the call without the reduction
            assert torch.equal(
                packed,
                engine.prepare_key_words(flat, q_lens, kv_lens, "cpu", window)[1],
            )
    assert engine.prepare_key_words(flat, q_lens, kv_lens, "cpu")[2] is None
    none = engine.prepare_key_words(
        torch.zeros(0), [3, 0], [0, 9], "cpu", -1, None, True, 32
    )
    assert none[1] is None and none[2] is None


class _StaleGraph:
    """A ``use_cuda_graph=True`` masked prefill wrapper over a pool that is rewritten in place between replays (the captured
    graph reads the pool's tensors): ``check`` plans a batch, replays it on a stale pool and compares with the eager masked
    wrapper on the clean one."""

    def __init__(self, pr, max_rows):
        self.clean = pr
        self.live = copy.copy(pr)
        self.live.k_nhd, self.live.v_nhd = pr.k_nhd.clone(), pr.v_nhd.clone()
        self.gp = _base._GraphPrefillMasked(self.live, max_rows, 1 << 21)

    def check(self, q_lens, kv_lens, masks, stale_below, stale_from=None):
        """``stale_below[r]``: every page of request ``r`` wholly before that key holds NaN in K and V; ``stale_from[r]``:
        every page of it from that key on, too."""
        stale = _base._nan_before(self.clean, stale_below)
        if stale_from is not None:
            stale = nan_from(stale, stale_from)
        self.live.k_nhd.copy_(stale.k_nhd)
        self.live.v_nhd.copy_(stale.v_nhd)
        self.gp.plan(q_lens, kv_lens, masks)
        self.gp.launch()
        torch.cuda.synchronize()
        total = sum(q_lens)
        out = bits(self.gp.out[:total])
        want = _base._eager_masked(self.clean, self.gp.q, q_lens, kv_lens, masks)
        assert bool(torch.isfinite(want.float()).all())
        assert torch.equal(out, bits(want)), (q_lens, kv_lens)
        # no divergence: the eager wrapper on the same stale pool
        eager = _base._eager_masked(stale, self.gp.q, q_lens, kv_lens, masks)
        assert torch.equal(out, bits(eager)), (q_lens, kv_lens)
        return self.gp.w._batch_invariant


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_cuda_graph_key_sets_ignore_nan_pages_before_the_first_visible_key(D):
    """Custom masks under ``use_cuda_graph=True`` zero the V rows the eager plan zeroes. A fixed launch reads nothing of the masks
    back and walks every tile of a request from key 0, so every row meets the pages before the window; it takes the row blocks'
    first visible keys on the device. Every row's set is its causal window and every page wholly before the first token's
    window holds NaN: a replay has the bits of the eager wrapper on the clean pool and on the stale one -- for the first plan,
    for another mask over the same lengths (the planner's same-shape shortcut) and for other lengths."""
    pr = nan_problem(D)
    sg = _StaleGraph(pr, 320)
    steps = (
        (NAN_Q, NAN_KV, NAN_WIN),
        (NAN_Q, NAN_KV, 300),
        ([5, 0, 130], [600, 0, 1900], NAN_WIN),
        (NAN_Q, NAN_KV, NAN_WIN),
    )
    for q_lens, kv_lens, window in steps:
        lo = [max(0, kl - ql - window) for ql, kl in zip(q_lens, kv_lens, strict=True)]
        d = sg.check(q_lens, kv_lens, window_masks(q_lens, kv_lens, window), lo)
        assert d._planned.mask_mode == "key_set" and d._fixed.key_table is not None


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_cuda_graph_key_sets_ignore_nan_pages_after_the_last_visible_key(D):
    """Custom masks under ``use_cuda_graph=True`` end a unit's walk where the eager plan ends it, after the row block's last tile
    holding a visible key; a fixed launch reads nothing of the masks back, so it takes that tile on the device. Every row's
    set is a causal window around a position well before its request's last key; every page wholly before the first
    token's window and every page from the tile after the last token's position on holds NaN, which the eager plan never
    loads: a replay has the bits of the eager wrapper on the clean pool and on the stale one -- for the first plan, for
    another mask over the same lengths and for other lengths. No unit walks a stale tile unbounded: a unit ends at the first
    stale tile or before, or -- a later chunk's unit of a split row block, whose own tiles all lie after the block's last
    visible key -- keeps one tile and bounds every key of it."""
    from flashinfer.attention.batch_invariant.plan import (
        F_KEY_LO,
        F_REQ,
        F_TILE_HI,
        F_TILE_LO,
    )

    pr = nan_problem(D)
    sg = _StaleGraph(pr, 320)
    steps = (
        (NAN_Q, NAN_KV, NAN_WIN, 400),
        # the last tokens' tiles end a 512-key chunk: the next chunk's units start at the first stale tile
        (NAN_Q, NAN_KV, 300, 500),
        ([5, 0, 130], [600, 0, 1900], NAN_WIN, 300),
        (NAN_Q, NAN_KV, NAN_WIN, 400),
    )
    cut = after = 0
    for q_lens, kv_lens, window, back in steps:
        lo, hi = [], []
        for ql, kl in zip(q_lens, kv_lens, strict=True):
            lo.append(max(0, kl - back - ql - window))
            # the first key of the tile after the last token's position (no token: nothing is stale)
            hi.append(128 * ((kl - back - 1) // 128 + 1) if ql else 128 * -(-kl // 128))
        assert all(h < kl for h, ql, kl in zip(hi, q_lens, kv_lens, strict=True) if ql)
        d = sg.check(q_lens, kv_lens, band_masks(q_lens, kv_lens, window, back), lo, hi)
        assert d._planned.mask_mode == "key_set" and d._fixed.key_table is not None
        plan = d._planned.plan
        host = plan.desc_array if plan.launch_array is None else plan.launch_array
        rows = d._fixed.desc[: host.shape[0]].cpu().numpy()
        for r, h in zip(rows, host, strict=True):
            if h[F_TILE_HI] == h[F_TILE_LO]:
                continue  # the empty partner of a unit alone in its pair
            if r[F_TILE_HI] <= hi[r[F_REQ]] // 128:
                cut += r[F_TILE_HI] < h[F_TILE_HI]
            else:
                assert r[F_TILE_HI] - r[F_TILE_LO] == 1, (r, h)
                assert r[F_KEY_LO] == kv_lens[r[F_REQ]], (r, h)
                after += 1
    assert cut and after


@needs_device
@pytest.mark.parametrize("D,Hq,Hkv", [(64, 32, 8), (128, 32, 8), (256, 8, 8)])
def test_cuda_graph_unit_rows_hold_the_eager_first_keys(D, Hq, Hkv):
    """The table a captured launch reads: after every plan, each unit row's ``F_KEY_LO`` on the device is the eager plan's bound
    of its row block (the smallest first visible key of the block's tokens; the request's key count for a block without one),
    for sparse random masks with rows, tiles and chunks without a visible key, over lengths that change from plan to plan. On
    the pair table both rows of a pair hold the smaller of their two bounds. The unit's walk starts at the bound's tile and
    ends after the block's last tile holding a visible key (the later end of a pair's two), within its own tile range (a
    unit keeps one tile; a unit alone in its pair has an empty partner, which stays empty), and its chunk range is that of
    those tiles. The host plan keeps 0 and the whole ranges."""
    from flashinfer.attention.batch_invariant.plan import (
        F_CHUNK_HI,
        F_CHUNK_LO,
        F_KEY_LO,
        F_QTOK0,
        F_REQ,
        F_TILE_HI,
        F_TILE_LO,
    )

    pr = Problem([1] * 4, [3000] * 4, Hq, Hkv, D, 16, seed=61)
    gp = _base._GraphPrefillMasked(pr, 700, 1 << 20)
    tpt = 128 // (Hq // Hkv)
    paired, bounds, trimmed, cut = 0, set(), 0, 0
    for i, (q_lens, kv_lens) in enumerate(_base.MASKED_GRAPH_STEPS):
        # sparse rows: the blocks' first keys differ from block to block
        masks = _base._slot_masks(q_lens, kv_lens, seed=i, density=0.002)
        gp.plan(q_lens, kv_lens, masks)
        d = gp.w._batch_invariant
        plan = d._planned.plan
        host = plan.desc_array if plan.launch_array is None else plan.launch_array
        paired += plan.launch_array is not None
        assert not host[:, F_KEY_LO].any()
        rows = d._fixed.desc[: host.shape[0]].cpu().numpy()
        assert (rows[:, [F_REQ, F_QTOK0]] == host[:, [F_REQ, F_QTOK0]]).all()
        want, want_end = block_key_spans(q_lens, kv_lens, masks, tpt)
        bound = [want[(r[F_REQ], r[F_QTOK0])] for r in rows]
        end = [want_end[(r[F_REQ], r[F_QTOK0])] for r in rows]
        if plan.launch_array is not None:
            bound = [
                min(bound[i - i % 2], bound[i - i % 2 + 1]) for i in range(len(bound))
            ]
            end = [max(end[i - i % 2], end[i - i % 2 + 1]) for i in range(len(end))]
        # a unit whose own tiles lie after that end holds no visible key: the request's key count
        bound = [
            kv_lens[h[F_REQ]] if e <= h[F_TILE_LO] else b
            for h, b, e in zip(host, bound, end, strict=True)
        ]
        got = rows[:, F_KEY_LO].tolist()
        assert got == bound, (q_lens, kv_lens)
        bounds.update(got)
        for r, h, b, e in zip(rows, host, bound, end, strict=True):
            first = max(h[F_TILE_LO], min(b // 128, h[F_TILE_HI] - 1))
            last = min(h[F_TILE_HI], max(e, first + 1))
            assert r[F_TILE_LO] == first and r[F_TILE_HI] == last, (r, h, b, e)
            assert r[F_CHUNK_LO] == first // 4 and r[F_CHUNK_HI] == -(-last // 4)
            assert h[F_CHUNK_LO] == h[F_TILE_LO] // 4
            trimmed += first > h[F_TILE_LO]
            cut += last < h[F_TILE_HI]
    # many distinct bounds, among them blocks whose rows all start past the first chunk; walks that start late and walks
    # that end early
    assert len(bounds) > 8 and max(bounds) >= 512 and trimmed and cut
    assert paired == (len(_base.MASKED_GRAPH_STEPS) if D == 64 else 0)


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_cuda_graph_unit_rows_are_completed_by_a_captured_step(D):
    """A fixed launch captures the device step that completes its unit rows once, over its whole unit table, and every plan
    replays it (one launch on the host). The table after each plan of a sequence of changing lengths -- unit rows, group
    rows and counts -- is the one the same step writes call by call on the plan's rows alone (what a launch built while a
    stream captures does), and the unit rows beyond the plan's stay null. The lone-pair table (D = 64) and the unit table."""
    pr = Problem([1] * 4, [3000] * 4, 32, 8, D, 16, seed=61)
    gp = _base._GraphPrefillMasked(pr, 700, 1 << 20)
    tables = {}
    for path in ("replay", "calls"):
        for i, (q_lens, kv_lens) in enumerate(_base.MASKED_GRAPH_STEPS):
            masks = _base._slot_masks(q_lens, kv_lens, seed=i, density=0.002)
            gp.plan(q_lens, kv_lens, masks)
            d = gp.w._batch_invariant
            fixed, plan = d._fixed, d._planned.plan
            assert (fixed._complete is not None) == (path == "replay")
            table = fixed.table.clone()
            host = plan.desc_array if plan.launch_array is None else plan.launch_array
            assert not bool(fixed.desc[host.shape[0] :].any())
            if path == "replay":
                tables[i] = table
            else:
                assert torch.equal(table, tables[i]), (i, q_lens, kv_lens)
        gp.w._batch_invariant._fixed._complete = None
    assert len(tables) == len(_base.MASKED_GRAPH_STEPS)


@needs_device
def test_cuda_graph_key_sets_pair_rows_take_one_bound():
    """A fixed launch of the paired placement with real pairs (a batch of at least ``Q2_MIN_UNITS_PER_SM`` units per SM): the two
    Q tiles of a pair have different first visible keys (every row's set is its causal window), and both rows of the pair
    take the smaller one and the later end of their two tile ranges -- one tile and chunk range for the pair, as the
    planner's pairing rule has it. Every page before the first token's window holds NaN; the replay has the eager wrapper's
    bits on the clean pool and on the stale one. A pair whose first tile sees no key keeps its partner's bound."""
    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.plan import (
        F_CHUNK_HI,
        F_CHUNK_LO,
        F_KEY_LO,
        F_ROWS,
        F_TILE_HI,
        F_TILE_LO,
    )

    D = 64
    sm = engine.device_sm_count(torch.device("cuda"))
    blocks = -(
        -engine.Q2_MIN_UNITS_PER_SM[D] * sm // 8
    )  # row blocks of 32 tokens, 8 KV heads
    q_len = 32 * -(-blocks // 4)
    q_lens, kv_lens = [q_len] * 4, [q_len + 300 + 50 * b for b in range(4)]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=53)
    sg = _StaleGraph(pr, sum(q_lens))
    lo = [kl - ql - NAN_WIN for ql, kl in zip(q_lens, kv_lens, strict=True)]
    d = sg.check(q_lens, kv_lens, window_masks(q_lens, kv_lens, NAN_WIN), lo)
    table = d._planned.plan.launch_array
    assert table is not None
    real = table[1::2, F_ROWS] > 0  # the others are units alone in their pair
    assert real.sum() > real.size // 2
    rows = d._fixed.desc[: table.shape[0]].cpu().numpy()
    a, b = rows[0::2], rows[1::2]
    assert (a[:, F_KEY_LO] == b[:, F_KEY_LO]).all()
    for f in (F_TILE_LO, F_TILE_HI, F_CHUNK_LO, F_CHUNK_HI):
        assert (a[real, f] == b[real, f]).all()
    assert len(set(rows[:, F_KEY_LO].tolist())) > 8 and rows[:, F_TILE_LO].max() > 0
    # the two tiles of a real pair see different first keys: the pair's bound is the smaller one
    want, want_end = block_key_spans(
        q_lens, kv_lens, window_masks(q_lens, kv_lens, NAN_WIN), 32
    )
    own = [want[(r[0], r[1])] for r in rows]
    assert any(x != y for x, y in zip(own[0::2], own[1::2], strict=True))
    assert a[:, F_KEY_LO].tolist() == [
        min(x, y) for x, y in zip(own[0::2], own[1::2], strict=True)
    ]
    # and different last tiles: the pair's walk ends after the later one, before its request's last tile for most pairs
    ends = [want_end[(r[0], r[1])] for r in rows]
    assert any(x != y for x, y in zip(ends[0::2], ends[1::2], strict=True))
    assert a[:, F_TILE_HI].tolist() == [
        max(x, y) for x, y in zip(ends[0::2], ends[1::2], strict=True)
    ]
    assert (a[:, F_TILE_HI] < table[0::2, F_TILE_HI]).sum() > a.shape[0] // 2
    # a real pair whose first tile sees no key (tokens 0-31 of every request; the same stale pages): that tile has no first
    # key and takes no part in the pair's bound, so the pair keeps its partner's
    masks = window_masks(q_lens, kv_lens, NAN_WIN)
    for m in masks:
        m[:32] = False
    d = sg.check(q_lens, kv_lens, masks, lo)
    table = d._planned.plan.launch_array
    rows = d._fixed.desc[: table.shape[0]].cpu().numpy()
    want, _ = block_key_spans(q_lens, kv_lens, masks, 32)
    blind = [
        (x, y)
        for x, y in zip(rows[0::2], rows[1::2], strict=True)
        if (x[1], y[1]) == (0, 32) and y[F_ROWS] > 0
    ]
    assert blind
    for x, y in blind:
        bound = want[(y[0], 32)]
        assert want[(x[0], 0)] == kv_lens[x[0]] and 0 < bound < kv_lens[x[0]]
        assert x[F_KEY_LO] == y[F_KEY_LO] == bound
        assert x[F_TILE_LO] == y[F_TILE_LO] == bound // 128


@needs_device
def test_a_tile_without_a_visible_key_keeps_its_pair_bounded():
    """A row block without a visible key bounds nothing below its request's key count, so the paired placement's smaller-of-two
    rule leaves its partner's bound: tile A (tokens 0-31) sees no key, tile B (tokens 32-63) sees the keys from 200 on, V at
    key 200 is 48 and every page below it holds NaN. The paired configurations (tiles A and B in one CTA, asserted) and a
    ``use_cuda_graph=True`` wrapper give the unpaired configuration's bits on the clean pool; tile A's rows are ``+0``."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.plan import F_QTOK0, F_REQ

    D = 64
    pr = Problem([64], [700], 32, 8, D, 16, seed=47)
    m = torch.zeros(64, 700, dtype=torch.bool)
    m[32:, 200:300] = True
    big = set_keys(pr, [[200]], v=48.0)
    stale = _base._nan_before(big, [200])
    assert not bool(torch.isfinite(stale.v_nhd.float()).all())
    base = engine.default_config(D=D)
    two = replace(base, softmax_wgs=2, q2=True, kv_slots=2)
    want = None
    for p in (big, stale):
        for cfg, sm in (
            (base, None),
            (two, 1),
            (replace(two, split_policy="split"), 1),
        ):
            planned = engine.plan_attention(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_last,
                32,
                8,
                D,
                16,
                -1,
                cfg,
                None,
                pr.device,
                sm_count=sm,
                key_sets=engine.pack_key_sets(
                    pr.q_lens, pr.kv_lens, m.reshape(-1).to(pr.device)
                ),
            )
            assert (planned.plan.num_launch is not None) == cfg.q2, cfg
            if cfg.q2:
                pairs = engine.pair_units(planned.plan.desc, 1)
                assert any(
                    a[F_REQ] == b[F_REQ] == 0 and (a[F_QTOK0], b[F_QTOK0]) == (0, 32)
                    for a, b in zip(pairs[0::2], pairs[1::2], strict=True)
                ), cfg
            out = engine.run_attention(
                planned,
                pr.q,
                p.k_nhd,
                p.v_nhd,
                pr.kv_indptr,
                pr.kv_indices,
                1.0 / math.sqrt(D),
                -1,
                "NHD",
                None,
                cfg,
            )
            if want is None:
                want = bits(out)
                assert bool(torch.isfinite(out.float()).all())
                assert not out[:32].float().abs().any() and out[32:].float().abs().any()
            assert torch.equal(bits(out), want), (cfg, sm, p is stale)
    live = copy.copy(big)
    live.k_nhd, live.v_nhd = stale.k_nhd.clone(), stale.v_nhd.clone()
    gp = _base._GraphPrefillMasked(live, 64, 1 << 20)
    gp.plan([64], [700], [m])
    gp.launch()
    torch.cuda.synchronize()
    assert (
        gp.w._batch_invariant._planned.plan.launch_array is not None
    )  # the pair table
    assert torch.equal(
        bits(gp.out[:64]), bits(_base._eager_masked(big, gp.q, [64], [700], [m]))
    )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_a_row_inside_a_span_sees_the_whole_span(D):
    """A token inside its span with no window sees the keys ``[0, end]``: the term of the causal row at the span's last key,
    so its bits are those of the causal class for the same query row placed at ``end`` -- for spans inside a tile, across
    tiles, across chunks and up to the last key."""
    pr = Problem([1800], [1800], 16, 4, D, 16, seed=23)
    spans = [(40, 90), (100, 139), (500, 520), (600, 1100), (1500, 1799)]
    ranges = span_rows(pr, [spans])
    out = run_ranges(pr, ranges)
    for s, e in spans:
        picks = sorted({s, (s + e) // 2, e})
        # the same keys [0, e] under the causal class: one request per picked token, each alone at position e
        cz = Problem([1] * len(picks), [e + 1] * len(picks), 16, 4, D, 16, seed=24)
        for j, p in enumerate(picks):
            cz.q[j] = pr.q[p]
        cz.k_rag[:] = pr.k_rag[: e + 1].repeat(len(picks), 1, 1)
        cz.v_rag[:] = pr.v_rag[: e + 1].repeat(len(picks), 1, 1)
        k, v = cz.ragged("NHD")
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            workspace(pr.device), "NHD", batch_invariant=True
        )
        w.plan(
            cz.qo_indptr,
            cz.kv_indptr_rag,
            16,
            4,
            D,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        at_end = w.run(cz.q, k, v)
        assert torch.equal(bits(out[picks]), bits(at_end)), (s, e)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_batch_permutation_and_subbatch_invariance(D):
    """R2: a request's tokens have the same bits alone, in the batch, in a permuted batch and in a sub-batch."""
    pr = span_problem(D, seed=25)
    ranges = span_rows(pr, SPANS)
    out = run_ranges(pr, ranges)
    off = offsets(pr)
    kv_off = [0] + torch.cumsum(torch.tensor(pr.kv_lens), 0).tolist()

    def sub(order):
        s = Problem(
            [pr.q_lens[r] for r in order],
            [pr.kv_lens[r] for r in order],
            pr.Hq,
            pr.Hkv,
            D,
            pr.page,
            seed=26,
        )
        s.q = torch.cat([pr.q[off[r] : off[r + 1]] for r in order])
        k = torch.cat([pr.k_rag[kv_off[r] : kv_off[r + 1]] for r in order])
        v = torch.cat([pr.v_rag[kv_off[r] : kv_off[r + 1]] for r in order])
        s = _base._repack(_with_keys(s, k, v))
        rg = torch.cat([ranges[off[r] : off[r + 1]] for r in order]).contiguous()
        return run_ranges(s, rg), torch.cat([out[off[r] : off[r + 1]] for r in order])

    for order in ([0], [1], [3], [2, 0], [3, 1, 0, 2], [1, 3]):
        got, want = sub(order)
        assert torch.equal(bits(got), bits(want)), order


def _with_keys(pr, k, v):
    pr.k_rag, pr.v_rag = k, v
    return pr


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_a_request_is_independent_of_the_other_requests_spans(D):
    """A token's bits depend on its own range row: changing, adding or removing the spans of the other requests of the batch
    (which moves the planner's tile ranges, unit kinds and order) leaves them unchanged."""
    pr = span_problem(D, seed=27)
    base = run_ranges(pr, span_rows(pr, SPANS))
    off = offsets(pr)
    variants = [
        [SPANS[0], [], [(2940, 2999)], []],
        [SPANS[0], [(1700, 2399)], [], [(5, 9)]],
        [[], SPANS[1], [], SPANS[3]],
    ]
    for spans in variants:
        out = run_ranges(pr, span_rows(pr, spans))
        for r in range(4):
            if spans[r] == SPANS[r]:
                assert torch.equal(
                    bits(out[off[r] : off[r + 1]]), bits(base[off[r] : off[r + 1]])
                ), (spans, r)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_page_sizes_and_layouts(D):
    """The page size and the KV layout are placements: the same keys at the same positions give the same bits."""
    ref = None
    for page in (1, 16, 128):
        pr = Problem([900, 300], [1400, 2100], 32, 8, D, page, seed=28)
        ranges = span_rows(pr, [[(450, 1399)], [(1790, 1900), (2000, 2099)]])
        for layout in ("NHD", "HND"):
            out = bits(run_ranges(pr, ranges, 1000, 300, layout))
            if ref is None:
                ref = out
            assert torch.equal(out, ref), (page, layout)


@needs_device
def test_range_window_is_a_clamp_of_the_range():
    """``range_window_left = N`` keeps the range keys with ``pos - key < N``: the bits of the rows clamped by hand; ``0`` and
    negative values leave the ranges alone. ``causal_window_left`` is FlashInfer's ``window_left``."""
    pr = Problem([1000], [1300], 16, 4, 128, 16, seed=29)
    ranges = span_rows(pr, [[(350, 800), (900, 1299)]])
    clamped = ranges.clone()
    pos = torch.arange(300, 1300, device=pr.device, dtype=torch.int32)
    has = ranges[:, 0] >= 0
    clamped[has, 0] = torch.maximum(ranges[has, 0], pos[has] - 99)
    out = run_ranges(pr, ranges, 50, 100)
    assert torch.equal(bits(out), bits(run_ranges(pr, clamped, 50, -1)))
    assert close(out, reference(pr, ranges, 50, 100))
    free = run_ranges(pr, ranges, 50, 0)
    assert torch.equal(bits(free), bits(run_ranges(pr, ranges, 50, -7)))
    assert not torch.equal(bits(free), bits(out))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_config_agreement(D):
    """R3: the unit kinds (fused, split), the fold placements (in-kernel, the fixup kernel), the ring depths, the softmax
    warpgroups, the paired placement and the SM count the planner sees all give the wrapper's bits -- on a batch whose rows
    have ranges around them, ranges behind a window (tiles and whole chunks without a key between the two parts), ranges a few
    keys ahead (a gap inside a tile) and no range."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    pr = Problem([1400, 2048, 3, 40], [2600, 2048, 3000, 2300], 32, 8, D, 16, seed=30)
    ranges = span_rows(
        pr, [[(1300, 2100), (2400, 2599)], [(0, 700), (1500, 2047)], [], [(2270, 2290)]]
    )
    # tokens of request 0 before its first span: a range far behind the window
    ranges[0:100] = torch.tensor([20, 600], dtype=torch.int32)
    # ... and tokens with a short range a few keys ahead: the causal part and the range part in one tile, apart
    ahead = torch.arange(1300, 1400, dtype=torch.int32, device=pr.device)
    ranges[100:200] = torch.stack((ahead + 10, ahead + 30), dim=1)
    # ... and the last tokens of request 3 with a range at the start of the request: whole chunks without a key in between
    ranges[-8:] = torch.tensor([10, 40], dtype=torch.int32)
    window = 300
    w = make_wrapper(pr)
    ref = bits(w.run(pr.q, pr.cache("NHD"), ranges, causal_window_left=window))
    assert close(ref.view(torch.bfloat16), reference(pr, ranges, window))
    delegate = w._batch_invariant
    class_ranges = delegate._class_ranges(ranges.cpu(), 0)
    base = engine.default_config(D=D)
    cfgs = [
        replace(base, split_policy=p, merge=m, softmax_wgs=wg, kv_slots=s)
        for p, m in (
            ("fused", "auto"),
            ("split", "fixup"),
            ("split", "inkernel"),
            ("auto", "auto"),
        )
        for wg in (1, 2)
        for s in (2, engine.DEFAULT_RING[D])
    ]
    cfgs += [replace(base, small="rep"), replace(base, grid=3), replace(base, grid=40)]
    q2_sm = None
    if D == 64 or (D == 128 and arch_smem_cap(pr.device) >= (300 << 10)):
        two = replace(base, softmax_wgs=2, q2=True)
        q2_sm = 1
        cfgs += [
            replace(two, kv_slots=2, split_policy=p, merge=m)
            for p, m in (("auto", "auto"), ("split", "auto"), ("split", "inkernel"))
        ]
    seen = set()
    for cfg in cfgs:
        for sm in (None, 1, 7):
            if cfg.q2:
                sm = q2_sm
            if (cfg, sm) in seen:
                continue
            seen.add((cfg, sm))
            planned = engine.plan_attention(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_last,
                32,
                8,
                D,
                16,
                window,
                cfg,
                None,
                pr.device,
                sm_count=sm,
                ranges=class_ranges,
            )
            if cfg.q2:
                assert planned.plan.num_launch is not None, cfg
            out = engine.run_attention(
                planned,
                pr.q,
                pr.k_nhd,
                pr.v_nhd,
                pr.kv_indptr,
                pr.kv_indices,
                1.0 / math.sqrt(D),
                window,
                "NHD",
                None,
                cfg,
            )
            assert torch.equal(bits(out), ref), (cfg, sm)


@needs_device
def test_small_units_take_the_row_body():
    """Decode-sized units (which the causal class runs on the Swaps-AB kernel) take the row body under the ranged class:
    single tokens and short tails with a range ahead of them, behind them and none."""
    pr = Problem([1, 1, 3, 1, 8], [900, 1700, 1300, 5, 4000], 8, 8, 128, 16, seed=31)
    ranges = span_rows(pr, [[(880, 899)], [], [(1200, 1299)], [(0, 4)], [(3990, 3996)]])
    ranges[1] = torch.tensor([100, 400], dtype=torch.int32)
    ranges[6] = torch.tensor(
        [3996, 3997], dtype=torch.int32
    )  # position 3992: a gap inside its tile
    out = run_ranges(pr, ranges, 200)
    assert close(out, reference(pr, ranges, 200))
    none = torch.full_like(ranges, -1)
    assert torch.equal(bits(run_ranges(pr, none, 200)), bits(run_causal(pr, 200)))


@needs_device
def test_chunked_prefill_equals_full():
    """R4: the tokens of a later prefill chunk (``q_len < kv_len``) have the bits of the same tokens of the one-shot prefill
    when their range rows are the same."""
    full = Problem([1500], [1500], 16, 4, 128, 16, seed=32)
    spans = [[(200, 420), (700, 1300)]]
    rows = span_rows(full, spans)
    one = run_ranges(full, rows, 500, 64)
    for start in (1, 512, 800, 1499):
        tail = Problem([1500 - start], [1500], 16, 4, 128, 16, seed=33)
        tail.q = full.q[start:].contiguous()
        tail = _base._repack(_with_keys(tail, full.k_rag, full.v_rag))
        got = run_ranges(tail, rows[start:].contiguous(), 500, 64)
        assert torch.equal(bits(got), bits(one[start:])), start


@needs_device
def test_plans_are_kept_per_range_tensor_and_windows():
    """``run()`` builds the unit table of a (ranges, windows) triple once and reuses it; a new ``plan()`` drops the tables; a
    change of the caller's range tensor in place is seen (the table is keyed by the values)."""
    pr = span_problem(128, seed=34)
    ranges = span_rows(pr, SPANS)
    w = make_wrapper(pr)
    kv = pr.cache("NHD")
    d = w._batch_invariant
    a = w.run(pr.q, kv, ranges)
    assert len(d._range_plans) == 1
    first = next(iter(d._range_plans.values()))
    assert torch.equal(bits(w.run(pr.q, kv, ranges.clone())), bits(a))
    assert len(d._range_plans) == 1 and next(iter(d._range_plans.values())) is first
    b = w.run(pr.q, kv, ranges, causal_window_left=100)
    assert len(d._range_plans) == 2 and not torch.equal(bits(a), bits(b))
    changed = ranges.clone()
    changed[:] = -1
    ranges.copy_(changed)
    assert torch.equal(bits(w.run(pr.q, kv, ranges)), bits(run_causal(pr)))
    assert len(d._range_plans) == 3
    for i in range(12):
        w.run(pr.q, kv, ranges, causal_window_left=1000 + i)
    from flashinfer.attention.batch_invariant.wrappers import RANGE_PLANS_KEPT

    assert len(d._range_plans) == RANGE_PLANS_KEPT
    w.plan(
        pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, pr.Hq, pr.Hkv, 128, 16
    )
    assert len(d._range_plans) == 0
    assert torch.equal(bits(w.run(pr.q, kv, ranges)), bits(run_causal(pr)))


@needs_device
def test_small_workspace_falls_back_to_fused_units():
    """A workspace too small for the split partials plans fused units: the same bits; ``workspace_size`` bounds the need for
    any ranges."""
    pr = Problem([1, 1], [9000, 7000], 32, 8, 128, 16, seed=35)
    ranges = torch.tensor([[100, 8999], [-1, -1]], dtype=torch.int32, device=pr.device)
    big = run_ranges(pr, ranges)
    small = run_ranges(pr, ranges, ws=workspace(pr.device, mb=1)[:4096])
    assert torch.equal(bits(big), bits(small))
    w = make_wrapper(pr)
    need, _ = w.workspace_size(
        pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, pr.Hq, pr.Hkv, 128, 16
    )
    w.run(pr.q, pr.cache("NHD"), ranges)
    planned = next(iter(w._batch_invariant._range_plans.values()))
    assert planned.plan.ws_rows > 0
    assert planned.plan.ws_rows * planned.plan.ws_row * 4 <= need


@needs_device
def test_unsupported_inputs_raise_and_nothing_falls_back():
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([64], [200], 8, 4, 128, 16, seed=36)
    ws = workspace(pr.device, mb=8)
    W = flashinfer.BatchPrefillWithCausalBidirectionalRangesWrapper
    ranges = span_rows(pr, [[(150, 180)]])
    for kw in (
        dict(kv_data_type=torch.uint8),  # packed NVFP4
        dict(kv_data_type=torch.float8_e4m3fn),
        dict(q_data_type=torch.float16, kv_data_type=torch.float16),
        dict(o_data_type=torch.float16),
        dict(head_dim_qk=512, head_dim_vo=512),
        dict(head_dim_qk=128, head_dim_vo=64),
        dict(kv_data_type=torch.uint8, v_sf_swizzled=True),
        dict(pos_encoding_mode="ROPE_LLAMA"),
        dict(use_cuda_graph=True),
        dict(kv_layout="XYZ"),
        dict(qo_indptr_buf=torch.zeros(4, dtype=torch.int32, device=pr.device)),
    ):
        with pytest.raises(E):
            W(ws, batch_invariant=True, **kw)
    plan_args = (
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
    )
    w = W(ws, batch_invariant=True)
    with pytest.raises(RuntimeError):
        w.run(pr.q, pr.cache("NHD"), ranges)
    for kw in (
        dict(sm_scale=float("nan")),
        dict(sm_scale=-1.0),
    ):
        with pytest.raises(E):
            w.plan(*plan_args, **kw)
    # the wrapper's own argument contract is unchanged under the mode
    for kw in (
        dict(causal=True),
        dict(window_left=5),
        dict(logits_soft_cap=30.0),
        dict(kv_data_type=torch.float16),
        dict(head_dim_vo=64),
    ):
        with pytest.raises(ValueError):
            w.plan(*plan_args, **kw)
    with pytest.raises(E):  # more query tokens than keys
        w.plan(
            torch.tensor([0, 300], dtype=torch.int32),
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
        )
    w.plan(*plan_args)
    kv = pr.cache("NHD")
    good = w.run(pr.q, kv, ranges)
    # the arguments that ask for nothing are accepted, as on the other wrappers: unit scales, an unused LSE buffer
    for kw in (
        dict(q_scale=1.0),
        dict(q_scale=1.0, k_scale=1.0, v_scale=1.0),
        dict(lse=torch.empty(64, 8, device=pr.device)),
    ):
        assert torch.equal(bits(w.run(pr.q, kv, ranges, **kw)), bits(good)), kw
    for kw in (
        dict(q_scale=0.5),
        dict(k_scale=0.5),
        dict(v_scale=2.0),
        dict(kv_cache_sf=torch.zeros(1, dtype=torch.uint8, device=pr.device)),
        dict(out=torch.empty(64, 8, 128, dtype=torch.float16, device=pr.device)),
    ):
        with pytest.raises(E):
            w.run(pr.q, kv, ranges, **kw)
    out_lse, lse = w.run_return_lse(pr.q, kv, ranges)
    assert torch.equal(bits(out_lse), bits(good)) and lse.shape == (64, 8)
    # the neutral split arguments of the serving call shapes plan the same units
    for kw in (dict(fixed_split_size=4096), dict(disable_split_kv=True)):
        w.plan(*plan_args, **kw)
        assert torch.equal(bits(w.run(pr.q, kv, ranges)), bits(good)), kw
    w.plan(*plan_args)
    with pytest.raises(E):
        w.run(pr.q[:32], kv, ranges[:32].contiguous())
    with pytest.raises(E):
        w.run(pr.q, pr.cache("HND"), ranges)
    with pytest.raises(ValueError):  # the wrapper's own range-tensor contract
        w.run(pr.q, kv, ranges.to(torch.int64))
    with pytest.raises(ValueError):
        w.run(pr.q, kv, ranges[:32].contiguous())
    with pytest.raises(ValueError):
        w.run(pr.q, kv, ranges.cpu())
    # run() reads the ranges back to the host: it cannot be captured in a CUDA graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(torch.cuda.Stream()):
        graph.capture_begin()
        try:
            with pytest.raises(E):
                w.run(pr.q, kv, ranges)
        finally:
            graph.capture_end()
    torch.cuda.synchronize()
    # a refused call leaves the plan usable
    assert torch.equal(bits(w.run(pr.q, kv, ranges)), bits(good))
    assert torch.equal(bits(w.forward(pr.q, kv, ranges)), bits(good))


# ------------------------------------------------------------------------------------------------------ the four modes
def _all_ones(pr):
    return [
        torch.ones(ql, kl, dtype=torch.bool)
        for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True)
    ]


def _whole_request_ranges(pr):
    """The wrapper's range rows that give every token its request's whole key range, ``[0, kv_len - 1]`` inclusive."""
    rows = [
        [0, kl - 1]
        for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True)
        for _ in range(ql)
    ]
    return torch.tensor(rows, dtype=torch.int32, device=pr.device).reshape(-1, 2)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_all_ones_mask_and_whole_request_range_are_the_non_causal_class(D):
    """Three modes, one visible set: every token of the non-causal class (``causal=False`` without a mask), of the
    explicit-key-set class under an all-ones mask and of the ranged class under a range over its whole request sees
    ``[0, kv_len)``, so the three give it the same bits -- paged and ragged, packed and unpacked masks, with and without a
    causal window on the ranged rows (the range covers what the window drops), and ``causal`` is not read with a mask."""
    pr = Problem([300, 129, 5], [1300, 600, 77], 16, 4, D, 16, seed=41)
    nc = bits(_base.run_paged_prefill(pr, causal=False))
    assert torch.equal(nc, bits(_base.run_ragged_prefill(pr, causal=False)))
    assert not torch.equal(nc, bits(run_causal(pr)))
    ones = _all_ones(pr)
    for kind in ("paged", "ragged"):
        for packed in (False, True):
            got = bits(_base.run_masked(pr, ones, kind, packed=packed))
            assert torch.equal(got, nc), (kind, packed)
    assert torch.equal(bits(_base.run_masked(pr, ones, causal=True)), nc)
    whole = _whole_request_ranges(pr)
    for causal_window in (-1, 0, 200):
        got = bits(run_ranges(pr, whole, causal_window, -1))
        assert torch.equal(got, nc), causal_window
    assert torch.equal(bits(run_ranges(pr, whole, layout="HND")), nc)
    # one key less for one token is another visible set: that token's bits move and no other token's
    fewer = [m.clone() for m in ones]
    fewer[1][7, 599] = False
    got = bits(_base.run_masked(pr, fewer))
    row = pr.q_lens[0] + 7
    changed = (got != nc).reshape(got.shape[0], -1).any(dim=1)
    assert changed[row] and int(changed.sum()) == 1


@needs_device
@pytest.mark.parametrize("D", [64, 256])
def test_all_ones_mask_is_the_non_causal_class_with_more_queries_than_keys(D):
    """Both classes take more query tokens than keys (neither is bottom-right aligned): the same bits again, on split units
    (several chunks) and on a request of a few keys."""
    pr = Problem([1400, 40], [1100, 9], 8, 2, D, 16, seed=43)
    nc = bits(_base.run_paged_prefill(pr, causal=False))
    ones = _all_ones(pr)
    assert torch.equal(bits(_base.run_masked(pr, ones)), nc)
    assert torch.equal(bits(_base.run_masked(pr, ones, "ragged", packed=True)), nc)


@needs_device
def test_wrappers_map_causal_onto_the_mask_mode():
    """The one mapping of the wrappers' arguments onto the mode: a prefill plan without a mask runs the causal or the
    non-causal class as ``causal`` says, with a mask the explicit-key-set class whatever ``causal`` says, and the ranges
    wrapper -- which plans with ``causal=False`` by contract -- the ranged class, never the non-causal one. ``workspace_size``
    follows the same rule."""
    pr = Problem([64, 33], [1200, 600], 8, 2, 128, 16, seed=44)
    ones = _all_ones(pr)
    flat = _base._flat(ones, pr.device)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    paged = (
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
    )
    ragged = (pr.qo_indptr, pr.kv_indptr_rag, pr.Hq, pr.Hkv, pr.D)
    for W, args in (
        (flashinfer.BatchPrefillWithPagedKVCacheWrapper, paged),
        (flashinfer.BatchPrefillWithRaggedKVCacheWrapper, ragged),
    ):
        w = W(workspace(pr.device), "NHD", batch_invariant=True)
        delegate = w._batch_invariant
        for plan_kw, mode in (
            (dict(causal=True), "causal"),
            (dict(causal=False), "non_causal"),
            (dict(), "non_causal"),  # the wrappers' default
            (dict(causal=True, custom_mask=flat), "key_set"),
            (dict(causal=False, custom_mask=flat), "key_set"),
            (dict(custom_mask=flat, window_left=5), "key_set"),
        ):
            w.plan(*args, **plan_kw, **kw)
            assert delegate._planned.mask_mode == mode, plan_kw
            assert delegate._planned.causal == (mode != "non_causal")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    sized = {
        name: w.workspace_size(*paged, **plan_kw)[0]
        for name, plan_kw in (
            ("non_causal", dict(causal=False)),
            ("mask", dict(causal=False, custom_mask=flat)),
            ("mask_causal", dict(causal=True, custom_mask=flat)),
        )
    }
    # a key-set plan spans every request's whole key range, as the non-causal plan does, whatever ``causal`` says
    assert sized["mask"] == sized["mask_causal"] == sized["non_causal"]
    # the ranges wrapper: tokens without a range keep the causal class's bits (not the non-causal class's)
    wr = make_wrapper(pr)
    none = torch.full((sum(pr.q_lens), 2), -1, dtype=torch.int32, device=pr.device)
    out = bits(
        wr.run(pr.q, pr.cache("NHD"), none, causal_window_left=-1, range_window_left=-1)
    )
    assert torch.equal(out, bits(run_causal(pr)))
    assert not torch.equal(out, bits(_base.run_paged_prefill(pr, causal=False)))
    plans = wr._batch_invariant._range_plans
    assert plans and all(p.mask_mode == "key_ranges" for p in plans.values())
    assert wr._batch_invariant.workspace_bytes(
        *paged[:2], pr.kv_last, pr.Hq, pr.Hkv, pr.D, pr.page, causal=False
    ) == wr._batch_invariant.workspace_bytes(
        *paged[:2], pr.kv_last, pr.Hq, pr.Hkv, pr.D, pr.page, causal=True
    )


# ------------------------------------------------------------------------------------------------------ the LSE member
def reference_lse(pr, ranges, causal_window=-1, range_window=-1):
    """The natural-log LSE of every row's visible scaled scores under the wrapper's mask, ``(total_q, Hq)`` fp32."""
    lses = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        pos = torch.arange(kl - ql, kl, device=pr.device)[:, None]
        key = torch.arange(kl, device=pr.device)[None, :]
        mask = key <= pos
        if causal_window >= 0:
            mask &= pos - key <= causal_window
        r = ranges[tok_q : tok_q + ql].to(torch.int64)
        in_range = (key >= r[:, :1]) & (key <= r[:, 1:])
        if range_window > 0:
            in_range &= pos - key < range_window
        mask |= in_range
        lses.append(torch.logsumexp(s.masked_fill(~mask[None], float("-inf")), -1).t())
        tok_q += ql
        tok_kv += kl
    return torch.cat(lses)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_lse_member_of_the_ranged_class(D):
    """``return_lse`` on the ranges wrapper: the output bits of the run without it; the LSE of each row's visible keys (the
    reference within tolerance, every row finite: a row always has its causal keys); the LSE bits the explicit-key-set class
    gives the same visible sets; a row without a range has the causal class's LSE bits and a row whose range is its whole
    request the non-causal class's; both layouts of the LSE and both KV layouts agree."""
    pr = span_problem(D)
    g = torch.Generator(device="cpu").manual_seed(5)
    rows = []
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        a = torch.randint(0, kl, (ql,), generator=g)
        b = torch.minimum(
            a + torch.randint(0, 700, (ql,), generator=g), torch.tensor(kl - 1)
        )
        r = torch.stack((a, b), dim=1)
        r[::3] = -1  # every third token has no range
        rows.append(r)
    ranges = torch.cat(rows).to(torch.int32).to(pr.device)
    plain = bits(run_ranges(pr, ranges))
    out, lse = run_ranges(pr, ranges, return_lse=True)
    assert torch.equal(bits(out), plain)
    assert lse.shape == (sum(pr.q_lens), pr.Hq) and lse.dtype == torch.float32
    assert torch.isfinite(lse).all()
    ref = reference_lse(pr, ranges) / math.log(2.0)
    assert (lse - ref).abs().max().item() < 2e-2
    lse_bits = lse.view(torch.int32)
    out_h, lse_h = run_ranges(pr, ranges, layout="HND", return_lse=True)
    assert torch.equal(bits(out_h), plain)
    assert torch.equal(lse_h.view(torch.int32), lse_bits)
    for cw, rw in ((200, -1), (-1, 300)):
        o_w, l_w = run_ranges(pr, ranges, cw, rw, return_lse=True)
        assert torch.equal(bits(o_w), bits(run_ranges(pr, ranges, cw, rw)))
        ref_w = reference_lse(pr, ranges, cw, rw) / math.log(2.0)
        assert (l_w - ref_w).abs().max().item() < 2e-2
    # the same visible sets as a custom mask: the same LSE bits
    o_m, l_m = _base.run_masked(pr, visible_masks(pr, ranges), run_kw=_base.LSE)
    assert torch.equal(bits(o_m), plain)
    assert torch.equal(l_m.view(torch.int32), lse_bits)
    # no range: the causal class; the whole request: the non-causal class
    none = torch.full_like(ranges, -1)
    o_c, l_c = _base.run_paged_prefill(pr, run_kw=_base.LSE)
    o_r, l_r = run_ranges(pr, none, return_lse=True)
    assert torch.equal(bits(o_r), bits(o_c))
    assert torch.equal(l_r.view(torch.int32), l_c.view(torch.int32))
    o_n, l_n = _base.run_paged_prefill(pr, causal=False, run_kw=_base.LSE)
    o_w, l_w = run_ranges(pr, _whole_request_ranges(pr), return_lse=True)
    assert torch.equal(bits(o_w), bits(o_n))
    assert torch.equal(l_w.view(torch.int32), l_n.view(torch.int32))


@pytest.mark.cpu_only
def test_ranged_receipt_takes_the_lse_base():
    from flashinfer.attention.batch_invariant import spec

    for D in spec.HEAD_DIMS:
        assert bi.fingerprint(RANGES_WRAPPER, head_dim=D) == FINGERPRINTS[D]
        for base in spec.LSE_BASES:
            fp = bi.fingerprint(RANGES_WRAPPER, head_dim=D, lse_base=base)
            assert fp == spec.RANGE_LSE_FINGERPRINTS[(D, base)] != FINGERPRINTS[D]
        with pytest.raises(ValueError):
            bi.fingerprint(RANGES_WRAPPER, head_dim=D, lse_base="log10")


@needs_device
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_plan_snapshots_host_metadata_for_the_units_built_at_run(dtype):
    """``plan()`` is a snapshot on this wrapper too, although its unit tables are built at ``run()``: a caller that passes
    CPU metadata (``int64`` tensors reach the delegate as they are) and reuses its arrays for another batch between
    ``plan()`` and ``run()`` gets the planned batch's bits, for a range tensor first seen after the change as well."""
    pr = Problem([64, 40], [200, 300], 8, 4, 128, 16, seed=37)
    ranges = span_rows(pr, [[(150, 180)], [(10, 90)]])
    other = span_rows(pr, [[(20, 60)], [(200, 280)]])
    want = bits(run_ranges(pr, ranges)).clone()
    want_other = bits(run_ranges(pr, other)).clone()
    qo, indptr, last = (
        t.to("cpu", dtype).clone() for t in (pr.qo_indptr, pr.kv_indptr, pr.kv_last)
    )
    w = flashinfer.BatchPrefillWithCausalBidirectionalRangesWrapper(
        workspace(pr.device),
        "NHD",
        head_dim_qk=pr.D,
        head_dim_vo=pr.D,
        batch_invariant=True,
    )
    w.plan(qo, indptr, pr.kv_indices, last, pr.Hq, pr.Hkv, pr.D, pr.page)
    kv = pr.cache("NHD")
    assert torch.equal(bits(w.run(pr.q, kv, ranges)), want)
    # the caller's arrays now describe another batch (shorter requests, one query token less)
    last.fill_(1)
    indptr[1:] -= 1
    qo[-1] -= 1
    assert torch.equal(bits(w.run(pr.q, kv, other)), want_other)
    assert torch.equal(bits(w.run(pr.q, kv, ranges)), want)
