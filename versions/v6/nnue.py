# mypy: disable-error-code="no-untyped-call"
"""NNUE evaluation module for the AI Chessathon engine.

Architecture: HalfKAv2_hm^ -> 256x2 -> 32 -> 32 -> 1 with 8 subnetwork buckets.
Input features: 22,528 (32 horizontally folded king buckets * 11 piece types * 64 squares).
Piece encoding: 11 piece types (0..9 non-king pieces, 10 for both kings).
Subnetwork buckets: 8 buckets selected by `(piece_count - 1) // 4`.
Quantization:
- ft_bias: int16 (256,)
- ft_weight: int16 (22528, 256)
- psqt_weight: int32 (22528, 8)
- 8 Buckets (0..7):
  * l1_weight: int8 (32, 256)
  * l1_bias: int32 (32,)
  * l2_weight: int8 (32, 64)
  * l2_bias: int32 (32,)
  * out_weight: int8 (128,)
  * out_bias: int32 (1,)

All hot paths are compiled with @njit(fastmath=True, nogil=True).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numba import njit, types


def i64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


DEBRUIJN = i64(0x03F79D71B4CB0A89)
DEBRUIJN_INDEX = np.zeros(64, dtype=np.int64)
for _i in range(64):
    DEBRUIJN_INDEX[(i64((1 << _i) * 0x03F79D71B4CB0A89) >> 58) & 63] = _i


@njit(fastmath=True, inline="always")
def lsb(x: int) -> int:
    return int(DEBRUIJN_INDEX[(((x & -x) * DEBRUIJN) >> 58) & 63])


@njit(fastmath=True, inline="always")
def popcount(x: int) -> int:
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return int((x * 0x0101010101010101) >> 56)


# ---------------------------------------------------------------------------
# Constants & Tables
# ---------------------------------------------------------------------------

WHITE = 0
BLACK = 1
EMPTY = 12

P_OCC_W = 12
P_OCC_B = 13
P_OCC = 14
P_SIDE = 15
P_EP = 17
P_PSQT_W = 24
P_PSQT_B = 32

FLAG_NORMAL = 0
FLAG_CAPTURE = 1
FLAG_DOUBLE = 2
FLAG_EP = 3
FLAG_CASTLE = 4

# HalfKAv2_hm KingBuckets: maps (ksq ^ orient_mask) -> bucket in 0..31
# King squares on files 0..3 are folded horizontally to 4..7.
# fmt: off
KING_BUCKETS = np.array([
    -1, -1, -1, -1, 31, 30, 29, 28,
    -1, -1, -1, -1, 27, 26, 25, 24,
    -1, -1, -1, -1, 23, 22, 21, 20,
    -1, -1, -1, -1, 19, 18, 17, 16,
    -1, -1, -1, -1, 15, 14, 13, 12,
    -1, -1, -1, -1, 11, 10,  9,  8,
    -1, -1, -1, -1,  7,  6,  5,  4,
    -1, -1, -1, -1,  3,  2,  1,  0,
], dtype=np.int32)
# fmt: on

# Map engine piece encoding (WP=0, WN=1, WB=2, WR=3, WQ=4, WK=5,
#                            BP=6, BN=7, BB=8, BR=9, BQ=10, BK=11)
# to HalfKAv2_hm 11-piece index:
# Friendly pieces (WP, WN, WB, WR, WQ) -> 0, 2, 4, 6, 8
# Enemy pieces (BP, BN, BB, BR, BQ)    -> 1, 3, 5, 7, 9
# Kings (WK, BK)                        -> 10
PIECE_TO_CODE = np.array([
    [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 10],  # White perspective
    [1, 3, 5, 7, 9, 10, 0, 2, 4, 6, 8, 10],  # Black perspective
], dtype=np.int32)

NUM_REAL_FEATURES = 22528  # 32 * 704
L1_SIZE = 256
NUM_BUCKETS = 8

# ---------------------------------------------------------------------------
# Weight Storage & Dynamic Initialization
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
WEIGHTS_PATH = _HERE / "weights.npz"
if not WEIGHTS_PATH.is_file() and (_HERE / "weights" / "weights.npz").is_file():
    WEIGHTS_PATH = _HERE / "weights" / "weights.npz"
CKPT_PATH = _HERE / "last.ckpt"


def create_dummy_weights(path: Path | str | None = None) -> dict[str, np.ndarray]:
    """Create deterministic dummy weights if no weights file exists."""
    rng = np.random.default_rng(20260906)
    weights: dict[str, np.ndarray] = {
        "ft_bias": rng.integers(-10, 10, size=256, dtype=np.int16),
        "ft_weight": rng.integers(-40, 40, size=(22528, 256), dtype=np.int16),
        "psqt_weight": rng.integers(-200, 200, size=(22528 * 8,), dtype=np.int32),
    }
    for b in range(8):
        weights[f"b{b}_l1_bias"] = rng.integers(-50, 50, size=32, dtype=np.int32)
        weights[f"b{b}_l1_weight"] = rng.integers(-30, 30, size=(32, 256), dtype=np.int8)
        weights[f"b{b}_l2_bias"] = rng.integers(-50, 50, size=32, dtype=np.int32)
        weights[f"b{b}_l2_weight"] = rng.integers(-30, 30, size=(32, 64), dtype=np.int8)
        weights[f"b{b}_out_bias"] = rng.integers(-50, 50, size=1, dtype=np.int32)
        weights[f"b{b}_out_weight"] = rng.integers(-30, 30, size=(1, 128), dtype=np.int8)

    if path is not None:
        np.savez_compressed(path, **weights)  # type: ignore[arg-type]
    return weights


def load_quantized_weights(path: Path | str) -> dict[str, np.ndarray]:
    """Load quantized weights from weights.npz."""
    target_path = Path(path)
    if not target_path.is_file():
        print(f"[NNUE] '{target_path.name}' not found, creating dummy weights.", flush=True)
        return create_dummy_weights(target_path)

    try:
        data = np.load(target_path)
        weights = {k: data[k] for k in data.files}
        print(
            f"[NNUE] Loaded weights from {target_path}: ft shape {weights['ft_weight'].shape}",
            flush=True,
        )
        return weights
    except Exception as exc:
        print(f"[NNUE] Failed loading {target_path}: {exc!r}. Using dummy weights.", flush=True)
        return create_dummy_weights(target_path)


_WEIGHT_DICT = load_quantized_weights(WEIGHTS_PATH)

FT_BIASES: np.ndarray = _WEIGHT_DICT["ft_bias"].astype(np.int16, copy=False)
FT_WEIGHTS: np.ndarray = _WEIGHT_DICT["ft_weight"].astype(np.int16, copy=False)
PSQT_WEIGHTS: np.ndarray = (
    _WEIGHT_DICT["psqt_weight"].astype(np.int32, copy=False).reshape(22528, 8)
)

L1_WEIGHTS: np.ndarray = np.stack(
    [_WEIGHT_DICT[f"b{b}_l1_weight"] for b in range(NUM_BUCKETS)], axis=0
).astype(np.int8, copy=False)

L1_BIASES: np.ndarray = np.stack(
    [_WEIGHT_DICT[f"b{b}_l1_bias"] for b in range(NUM_BUCKETS)], axis=0
).astype(np.int32, copy=False)

L2_WEIGHTS: np.ndarray = np.stack(
    [_WEIGHT_DICT[f"b{b}_l2_weight"] for b in range(NUM_BUCKETS)], axis=0
).astype(np.int8, copy=False)

L2_BIASES: np.ndarray = np.stack(
    [_WEIGHT_DICT[f"b{b}_l2_bias"] for b in range(NUM_BUCKETS)], axis=0
).astype(np.int32, copy=False)

OUT_WEIGHTS: np.ndarray = np.stack(
    [_WEIGHT_DICT[f"b{b}_out_weight"].reshape(128) for b in range(NUM_BUCKETS)], axis=0
).astype(np.int8, copy=False)

OUT_BIASES: np.ndarray = np.stack(
    [_WEIGHT_DICT[f"b{b}_out_bias"].reshape(1)[0] for b in range(NUM_BUCKETS)], axis=0
).astype(np.int32, copy=False)


# ---------------------------------------------------------------------------
# Feature Indexing (@njit(fastmath=True))
# ---------------------------------------------------------------------------


@njit("int64(int64, int64, int64, int64)", fastmath=True, inline="always")
def feature_index(pov: int, ksq: int, piece: int, sq: int) -> int:
    """Exact HalfKAv2_hm feature index calculation for 11 piece types.

    White POV:
      - kfile = ksq % 8
      - orient_mask = 7 if kfile < 4 else 0
      - o_ksq = ksq ^ orient_mask
      - o_sq = sq ^ orient_mask
      - k_bucket = KING_BUCKETS[o_ksq]
      - p_idx = PIECE_TO_CODE[WHITE, piece]
      - index = k_bucket * 704 + p_idx * 64 + o_sq

    Black POV:
      - Board flipped vertically (sq ^ 56), pieces inverted.
      - kfile = ksq % 8
      - orient_mask = 56 ^ (7 if kfile < 4 else 0)
      - o_ksq = ksq ^ orient_mask
      - o_sq = sq ^ orient_mask
      - k_bucket = KING_BUCKETS[o_ksq]
      - p_idx = PIECE_TO_CODE[BLACK, piece]
      - index = k_bucket * 704 + p_idx * 64 + o_sq
    """
    if pov == WHITE:
        orient_mask = 7 if (ksq & 7) < 4 else 0
        p_idx = PIECE_TO_CODE[WHITE, piece]
    else:
        orient_mask = 56 ^ (7 if (ksq & 7) < 4 else 0)
        p_idx = PIECE_TO_CODE[BLACK, piece]

    o_ksq = ksq ^ orient_mask
    o_sq = sq ^ orient_mask
    k_bucket = KING_BUCKETS[o_ksq]
    return int(k_bucket * 704 + p_idx * 64 + o_sq)



_types: Any = types

# Explicit signatures: one compile per function, inside the init budget. Weight arrays reach
# the jitted code as module globals, which numba types as read-only, so those take the
# read-only variants; refresh_accumulator is also called from Python with writable arrays.
_A2 = _types.Array(types.int64, 2, "C")
_M2 = _types.Array(types.int8, 2, "C")
_ACC = _types.Array(types.int16, 3, "C")
_W_RO = _types.Array(types.int16, 2, "C", readonly=True)
_B_RO = _types.Array(types.int16, 1, "C", readonly=True)
_W_RW = _types.Array(types.int16, 2, "C")
_B_RW = _types.Array(types.int16, 1, "C")
SIG_REFRESH = [
    types.void(_A2, types.int64, types.int64, _ACC, _W_RO, _B_RO),
    types.void(_A2, types.int64, types.int64, _ACC, _W_RW, _B_RW),
]
SIG_UPDATE = [
    types.void(_A2, _M2, types.int64, types.int64, _ACC, _W_RO, _B_RO),
    types.void(_A2, _M2, types.int64, types.int64, _ACC, _W_RW, _B_RW),
]
SIG_FORWARD = types.int64(
    _ACC, types.int64, types.int64, types.int64, types.int64, types.int64,
    _types.Array(types.int8, 3, "C", readonly=True),
    _types.Array(types.int32, 2, "C", readonly=True),
    _types.Array(types.int8, 3, "C", readonly=True),
    _types.Array(types.int32, 2, "C", readonly=True),
    _types.Array(types.int8, 2, "C", readonly=True),
    _types.Array(types.int32, 1, "C", readonly=True),
)
SIG_EVAL = types.int64(_A2, _M2, types.int64, _ACC)

# ---------------------------------------------------------------------------
# Accumulator Management (@njit(fastmath=True))
# ---------------------------------------------------------------------------


@njit(SIG_REFRESH, nogil=True)
def refresh_accumulator(
    pos: np.ndarray,
    ply: int,
    pov: int,
    acc: np.ndarray,
    ft_weights: np.ndarray,
    ft_biases: np.ndarray,
) -> None:
    """Full refresh of accumulator for side `pov` at row `ply` from piece bitboards."""
    l1_size = ft_biases.shape[0]
    ksq = lsb(pos[ply, 6 * pov + 5])
    psqt_col = P_PSQT_W if pov == WHITE else P_PSQT_B

    for k in range(l1_size):
        acc[ply, pov, k] = ft_biases[k]

    for b in range(8):
        pos[ply, psqt_col + b] = 0

    for p in range(12):
        bb = pos[ply, p]
        while bb != 0:
            sq = lsb(bb)
            bb &= bb - 1
            idx = feature_index(pov, ksq, p, sq)
            for k in range(l1_size):
                acc[ply, pov, k] += ft_weights[idx, k]
            for b in range(8):
                pos[ply, psqt_col + b] += PSQT_WEIGHTS[idx, b]


@njit(SIG_UPDATE, nogil=True)
def update_accumulator(
    pos: np.ndarray,
    mb: np.ndarray,
    ply: int,
    move: int,
    acc: np.ndarray,
    ft_weights: np.ndarray,
    ft_biases: np.ndarray,
) -> None:
    """Incremental accumulator update from ply to nxt = ply + 1.

    Handles:
    - King moves & Castling: full refresh for moving king's side, incremental for opponent.
    - Quiet moves: -from_sq, +to_sq.
    - Standard captures: -from_sq, +to_sq, -captured_sq.
    - En Passant: -from_sq, +to_sq, -captured at to_sq - 8 (White) / to_sq + 8 (Black).
    - Promotions: -pawn from_sq, +promoted to_sq (-captured to_sq if capture).
    """
    nxt = ply + 1
    l1_size = ft_biases.shape[0]
    side = pos[ply, P_SIDE]
    them = 1 - side

    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    flag = (move >> 15) & 7
    piece = mb[ply, frm]
    captured = mb[ply, to]

    # Pre-copy accumulators from ply to nxt
    for k in range(l1_size):
        acc[nxt, 0, k] = acc[ply, 0, k]
        acc[nxt, 1, k] = acc[ply, 1, k]

    is_king_move = (piece == 6 * side + 5)

    if is_king_move:
        # Full refresh for moving side from new king square
        refresh_accumulator(pos, nxt, side, acc, ft_weights, ft_biases)

        opp_ksq = lsb(pos[ply, 6 * them + 5])
        opp_psqt_col = P_PSQT_W if them == WHITE else P_PSQT_B

        idx_frm = feature_index(them, opp_ksq, piece, frm)
        for k in range(l1_size):
            acc[nxt, them, k] -= ft_weights[idx_frm, k]
        for b in range(8):
            pos[nxt, opp_psqt_col + b] -= PSQT_WEIGHTS[idx_frm, b]

        idx_to = feature_index(them, opp_ksq, piece, to)
        for k in range(l1_size):
            acc[nxt, them, k] += ft_weights[idx_to, k]
        for b in range(8):
            pos[nxt, opp_psqt_col + b] += PSQT_WEIGHTS[idx_to, b]

        if flag == FLAG_CASTLE:
            if to == 6:
                r_from, r_to = 7, 5
            elif to == 2:
                r_from, r_to = 0, 3
            elif to == 62:
                r_from, r_to = 63, 61
            else:
                r_from, r_to = 56, 59
            rook = 6 * side + 3
            idx_r_from = feature_index(them, opp_ksq, rook, r_from)
            idx_r_to = feature_index(them, opp_ksq, rook, r_to)
            for k in range(l1_size):
                acc[nxt, them, k] -= ft_weights[idx_r_from, k]
                acc[nxt, them, k] += ft_weights[idx_r_to, k]
            for b in range(8):
                pos[nxt, opp_psqt_col + b] -= PSQT_WEIGHTS[idx_r_from, b]
                pos[nxt, opp_psqt_col + b] += PSQT_WEIGHTS[idx_r_to, b]
        elif captured != EMPTY:
            idx_cap = feature_index(them, opp_ksq, captured, to)
            for k in range(l1_size):
                acc[nxt, them, k] -= ft_weights[idx_cap, k]
            for b in range(8):
                pos[nxt, opp_psqt_col + b] -= PSQT_WEIGHTS[idx_cap, b]
    else:
        # Non-king moves: both perspectives update incrementally
        wk_sq = lsb(pos[ply, 5])
        bk_sq = lsb(pos[ply, 11])

        for pov in (WHITE, BLACK):
            ksq = wk_sq if pov == WHITE else bk_sq
            psqt_col = P_PSQT_W if pov == WHITE else P_PSQT_B

            # 1. Moving piece from_sq
            idx_from = feature_index(pov, ksq, piece, frm)
            for k in range(l1_size):
                acc[nxt, pov, k] -= ft_weights[idx_from, k]
            for b in range(8):
                pos[nxt, psqt_col + b] -= PSQT_WEIGHTS[idx_from, b]

            # 2. Moving piece to_sq (promoted piece if promotion)
            placed_piece = 6 * side + promo if promo != 0 else piece
            idx_to = feature_index(pov, ksq, placed_piece, to)
            for k in range(l1_size):
                acc[nxt, pov, k] += ft_weights[idx_to, k]
            for b in range(8):
                pos[nxt, psqt_col + b] += PSQT_WEIGHTS[idx_to, b]

            # 3. Captured piece
            if flag == FLAG_EP:
                cap_sq = to - 8 if side == WHITE else to + 8
                cap_piece = 6 * them
                idx_cap = feature_index(pov, ksq, cap_piece, cap_sq)
                for k in range(l1_size):
                    acc[nxt, pov, k] -= ft_weights[idx_cap, k]
                for b in range(8):
                    pos[nxt, psqt_col + b] -= PSQT_WEIGHTS[idx_cap, b]
            elif captured != EMPTY:
                idx_cap = feature_index(pov, ksq, captured, to)
                for k in range(l1_size):
                    acc[nxt, pov, k] -= ft_weights[idx_cap, k]
                for b in range(8):
                    pos[nxt, psqt_col + b] -= PSQT_WEIGHTS[idx_cap, b]


# ---------------------------------------------------------------------------
# Quantized Feedforward Evaluation (@njit(fastmath=True))
# ---------------------------------------------------------------------------


@njit(SIG_FORWARD, nogil=True)
def nnue_forward(
    acc: np.ndarray,
    ply: int,
    side_to_move: int,
    bucket: int,
    psqt_us_term: int,
    psqt_them_term: int,
    l1_weights: np.ndarray,
    l1_biases: np.ndarray,
    l2_weights: np.ndarray,
    l2_biases: np.ndarray,
    out_weights: np.ndarray,
    out_biases: np.ndarray,
) -> int:
    """Run quantized forward pass through selected bucket."""
    us = side_to_move
    them = 1 - us

    # 1. Pairwise product of clamped accumulator:
    # l0_us: acc_us[0:128] * acc_us[128:256] >> 9
    # l0_them: acc_them[0:128] * acc_them[128:256] >> 9
    l0 = np.empty(256, dtype=np.int32)
    for i in range(128):
        v0 = int(acc[ply, us, i])
        if v0 < 0:
            v0 = 0
        elif v0 > 255:
            v0 = 255

        v1 = int(acc[ply, us, 128 + i])
        if v1 < 0:
            v1 = 0
        elif v1 > 255:
            v1 = 255

        l0[i] = (v0 * v1) >> 9

        v2 = int(acc[ply, them, i])
        if v2 < 0:
            v2 = 0
        elif v2 > 255:
            v2 = 255

        v3 = int(acc[ply, them, 128 + i])
        if v3 < 0:
            v3 = 0
        elif v3 > 255:
            v3 = 255

        l0[128 + i] = (v2 * v3) >> 9

    # 2. Layer 1: 256 -> 32
    l1x = np.empty(64, dtype=np.int32)
    s1_30 = 0
    s1_31 = 0
    for j in range(32):
        s = int(l1_biases[bucket, j])
        for k in range(256):
            s += l0[k] * int(l1_weights[bucket, j, k])
        if j == 30:
            s1_30 = s
        elif j == 31:
            s1_31 = s

        v = s >> 7
        sqr = (v * v) >> 7
        if sqr > 127:
            sqr = 127
        l1x[j] = sqr

        if v < 0:
            v = 0
        elif v > 127:
            v = 127
        l1x[32 + j] = v

    skip = s1_30 - s1_31

    # 3. Layer 2: 64 -> 32
    l2x = np.empty(64, dtype=np.int32)
    for j in range(32):
        s = int(l2_biases[bucket, j])
        for k in range(64):
            s += l1x[k] * int(l2_weights[bucket, j, k])

        v = s >> 6
        sqr = (v * v) >> 7
        if sqr > 127:
            sqr = 127
        l2x[j] = sqr

        if v < 0:
            v = 0
        elif v > 127:
            v = 127
        l2x[32 + j] = v

    # 4. Output Layer: 128 -> 1
    s3 = int(out_biases[bucket])
    for k in range(64):
        s3 += l1x[k] * int(out_weights[bucket, k])
    for k in range(64):
        s3 += l2x[k] * int(out_weights[bucket, 64 + k])

    s_total = s3 + skip
    ls_score = (s_total * 600) // 16384

    # PSQT score: difference divided by 2 (perspective) and 16 (scaling)
    psqt_score = ((psqt_us_term - psqt_them_term) >> 1) >> 4

    # Rescaled to the centipawn scale the search margins assume (fit: x0.45 overall).
    return int((ls_score + psqt_score) * 461) >> 10


@njit(SIG_EVAL, nogil=True)
def evaluate_nnue(
    pos: np.ndarray,
    mb: np.ndarray,
    ply: int,
    acc: np.ndarray,
) -> int:
    """Evaluate position at row ply from side to move perspective in centipawns."""
    side = pos[ply, P_SIDE]
    occ = pos[ply, P_OCC]
    piece_count = popcount(occ)

    bucket = (piece_count - 1) >> 2
    if bucket < 0:
        bucket = 0
    elif bucket > 7:
        bucket = 7

    psqt_w = pos[ply, P_PSQT_W + bucket]
    psqt_b = pos[ply, P_PSQT_B + bucket]

    psqt_us = psqt_w if side == WHITE else psqt_b
    psqt_them = psqt_b if side == WHITE else psqt_w

    return nnue_forward(
        acc,
        ply,
        side,
        bucket,
        psqt_us,
        psqt_them,
        L1_WEIGHTS,
        L1_BIASES,
        L2_WEIGHTS,
        L2_BIASES,
        OUT_WEIGHTS,
        OUT_BIASES,
    )
