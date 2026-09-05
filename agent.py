"""The AI Chessathon engine submission.

A classical alpha-beta engine on top of python-chess. Strength comes from:

Evaluation
- PeSTO tapered piece-square tables, summed with 16-bit chunk lookup tables so the
  material + PST sum costs 48 array reads instead of a per-piece loop.
- Pawn structure (passed, connected, doubled, isolated) from a pawn-structure cache.
- Bishop pair, rook activity (open files, seventh rank), king pawn shield.
- Drawish endgame scaling for insufficient winning material.

Search
- Iterative deepening with aspiration windows and a root search that keeps a
  partially searched iteration's result when it has provably improved.
- Principal variation search with a transposition table that survives across moves
  in two generations, so the table never has to be wiped mid-game.
- Staged move ordering: hash move, winning captures by MVV-LVA, killers and the
  counter-move, quiet moves by history with gravity, then losing captures.
- Static exchange evaluation with x-rays for capture ordering and pruning.
- Reverse futility pruning, razoring, null move pruning, internal iterative
  reduction, late move pruning, futility pruning, SEE pruning, and log-based late
  move reductions.
- Quiescence search over captures and queen promotions with delta and SEE pruning.
- Check extensions, mate distance pruning, repetition and fifty-move handling.

Time
- Budget per move from the clock and the number of pieces left, with a soft limit
  that stops iterating early and a hard limit polled inside the search.
- Pondering: after replying, a background thread keeps searching the position we
  expect to be asked about next, so the table is warm when the opponent moves.
"""

from __future__ import annotations

import math
import threading
import time
from array import array
from collections.abc import Iterator
from pathlib import Path

import chess
import chess.syzygy
from chess import Move

# ---------------------------------------------------------------------------
# Tablebase initialization (loaded during import budget)
# ---------------------------------------------------------------------------

TABLEBASE: chess.syzygy.Tablebase | None = None
try:
    _tb_dir = Path(__file__).resolve().parent / "syzygy"
    if _tb_dir.is_dir():
        TABLEBASE = chess.syzygy.open_tablebase(str(_tb_dir))
    else:
        _alt_dir = Path("syzygy")
        if _alt_dir.is_dir():
            TABLEBASE = chess.syzygy.open_tablebase(str(_alt_dir))
except Exception as _tb_exc:
    print(f"syzygy load notice: {_tb_exc}")
    TABLEBASE = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MATE: int = 30_000
MATE_BOUND: int = MATE - 1000
INF: int = 32_000
MAX_PLY: int = 96
DRAW_SCORE: int = 0

FLAG_EXACT: int = 0
FLAG_LOWER: int = 1
FLAG_UPPER: int = 2

STAGE_TT: int = 0
STAGE_GOOD_CAPTURE: int = 1
STAGE_KILLER: int = 2
STAGE_QUIET: int = 3
STAGE_BAD_CAPTURE: int = 4

TT_GENERATION_LIMIT: int = 700_000
PAWN_CACHE_LIMIT: int = 200_000

INCREMENT_MS: float = 500.0

# PeSTO piece-square tables (Ronald Friederich), row 0 is rank 8.
PESTO_PAWN_MG: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0, 0, 0,
    98, 134, 61, 95, 68, 126, 34, -11,
    -6, 7, 26, 31, 65, 56, 25, -20,
    -14, 13, 6, 21, 23, 12, 17, -23,
    -27, -2, -5, 12, 17, 6, 10, -25,
    -26, -4, -4, -10, 3, 3, 33, -12,
    -35, -1, -20, -23, -15, 24, 38, -22,
    0, 0, 0, 0, 0, 0, 0, 0,
)
PESTO_PAWN_EG: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0, 0, 0,
    178, 173, 158, 134, 147, 132, 165, 187,
    94, 100, 85, 67, 56, 53, 82, 84,
    32, 24, 13, 5, -2, 4, 17, 17,
    13, 9, -3, -7, -7, -8, 3, -1,
    4, 7, -6, 1, 0, -5, -1, -8,
    13, 8, 8, 10, 13, 0, 2, -7,
    0, 0, 0, 0, 0, 0, 0, 0,
)
PESTO_KNIGHT_MG: tuple[int, ...] = (
    -167, -89, -34, -49, 61, -97, -15, -107,
    -73, -41, 72, 36, 23, 62, 7, -17,
    -47, 60, 37, 65, 84, 129, 73, 44,
    -9, 17, 19, 53, 37, 69, 18, 22,
    -13, 4, 16, 13, 28, 19, 21, -8,
    -23, -9, 12, 10, 19, 17, 25, -16,
    -29, -53, -12, -3, -1, 18, -14, -19,
    -105, -21, -58, -33, -17, -28, -19, -23,
)
PESTO_KNIGHT_EG: tuple[int, ...] = (
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25, -8, -25, -2, -9, -25, -24, -52,
    -24, -20, 10, 9, -1, -9, -19, -41,
    -17, 3, 22, 22, 22, 11, 8, -18,
    -18, -6, 16, 25, 16, 17, 4, -18,
    -23, -3, -1, 15, 10, -3, -20, -22,
    -42, -20, -10, -5, -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
)
PESTO_BISHOP_MG: tuple[int, ...] = (
    -29, 4, -82, -37, -25, -42, 7, -8,
    -26, 16, -18, -13, 30, 59, 18, -47,
    -16, 37, 43, 40, 35, 50, 37, -2,
    -4, 5, 19, 50, 37, 37, 7, -2,
    -6, 13, 13, 26, 34, 12, 10, 4,
    0, 15, 15, 15, 14, 27, 18, 10,
    4, 15, 16, 0, 7, 21, 33, 1,
    -33, -3, -14, -21, -13, -12, -39, -21,
)
PESTO_BISHOP_EG: tuple[int, ...] = (
    -14, -21, -11, -8, -7, -9, -17, -24,
    -8, -4, 7, -12, -3, -13, -4, -14,
    2, -8, 0, -1, -2, 6, 0, 4,
    -3, 9, 12, 9, 14, 10, 3, 2,
    -6, 3, 13, 19, 7, 10, -3, -9,
    -12, -3, 8, 10, 13, 3, -7, -15,
    -14, -18, -7, -1, 4, -9, -15, -27,
    -23, -9, -23, -5, -9, -16, -5, -17,
)
PESTO_ROOK_MG: tuple[int, ...] = (
    32, 42, 32, 51, 63, 9, 31, 43,
    27, 32, 58, 62, 80, 67, 26, 44,
    -5, 19, 26, 36, 17, 45, 61, 16,
    -24, -11, 7, 26, 24, 35, -8, -20,
    -36, -26, -12, -1, 9, -7, 6, -23,
    -45, -25, -16, -17, 3, 0, -5, -33,
    -44, -16, -20, -9, -1, 11, -6, -71,
    -19, -13, 1, 17, 16, 7, -37, -26,
)
PESTO_ROOK_EG: tuple[int, ...] = (
    13, 10, 18, 15, 12, 12, 8, 5,
    11, 13, 13, 11, -3, 3, 8, 3,
    7, 7, 7, 5, 4, -3, -5, -3,
    4, 3, 13, 1, 2, 1, -1, 2,
    3, 5, 8, 4, -5, -6, -8, -11,
    -4, 0, -5, -1, -7, -12, -8, -16,
    -6, -6, 0, 2, -9, -9, -11, -3,
    -9, 2, 3, -1, -5, -13, 4, -20,
)
PESTO_QUEEN_MG: tuple[int, ...] = (
    -28, 0, 29, 12, 59, 44, 43, 45,
    -24, -39, -5, 1, -16, 57, 28, 54,
    -13, -17, 7, 8, 29, 56, 47, 57,
    -27, -27, -16, -16, -1, 17, -2, 1,
    -9, -26, -9, -10, -2, -4, 3, -3,
    -14, 2, -11, -2, -5, 2, 14, 5,
    -35, -8, 11, 2, 8, 15, -3, 1,
    -1, -18, -9, 10, -15, -25, -31, -50,
)
PESTO_QUEEN_EG: tuple[int, ...] = (
    -9, 22, 22, 27, 27, 19, 10, 20,
    -17, 20, 32, 41, 58, 25, 30, 0,
    -20, 6, 9, 49, 47, 35, 19, 9,
    3, 22, 24, 45, 57, 40, 57, 36,
    -18, 28, 19, 47, 31, 34, 39, 18,
    -16, -27, 15, 6, 9, 17, 10, 5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43, -5, -32, -20, -41,
)
PESTO_KING_MG: tuple[int, ...] = (
    -65, 23, 16, -15, -56, -34, 2, 13,
    29, -1, -20, -7, -8, -4, -38, -29,
    -9, 24, 2, -16, -20, 6, 22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49, -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
    1, 7, -8, -64, -43, -16, 9, 8,
    -15, 36, 12, -54, 8, -28, 24, 14,
)
PESTO_KING_EG: tuple[int, ...] = (
    -74, -35, -18, -18, -11, 15, 4, -17,
    -12, 17, 14, 17, 17, 38, 23, 11,
    10, 17, 23, 15, 20, 45, 44, 13,
    -8, 22, 24, 27, 26, 33, 26, 3,
    -14, -4, 11, 17, 13, 17, 4, -12,
    -22, -6, 1, -2, 4, 4, -4, -17,
    -28, -20, -16, -8, 1, -2, -2, -11,
    -53, -34, -21, -11, -28, -14, -24, -43,
)

RAW_MG: tuple[tuple[int, ...], ...] = (
    (0,) * 64,
    PESTO_PAWN_MG,
    PESTO_KNIGHT_MG,
    PESTO_BISHOP_MG,
    PESTO_ROOK_MG,
    PESTO_QUEEN_MG,
    PESTO_KING_MG,
)
RAW_EG: tuple[tuple[int, ...], ...] = (
    (0,) * 64,
    PESTO_PAWN_EG,
    PESTO_KNIGHT_EG,
    PESTO_BISHOP_EG,
    PESTO_ROOK_EG,
    PESTO_QUEEN_EG,
    PESTO_KING_EG,
)

PIECE_MG: tuple[int, ...] = (0, 82, 337, 365, 477, 1025, 0)
PIECE_EG: tuple[int, ...] = (0, 94, 281, 297, 512, 936, 0)
SEE_VALS: tuple[int, ...] = (0, 100, 320, 330, 500, 900, 20_000)

# Middlegame and endgame scores are packed into one int: (mg << 20) + eg. Python ints
# never overflow, so sums of packed values are the packed sums, and |eg| < 2**19 lets
# the two halves be separated again at the end.
PACK_SHIFT: int = 20
PACK_HALF: int = 1 << (PACK_SHIFT - 1)
PACK_MASK: int = (1 << PACK_SHIFT) - 1


def pack(mg: int, eg: int) -> int:
    """Pack a middlegame/endgame score pair into one int."""
    return (mg << PACK_SHIFT) + eg


def unpack(total: int) -> tuple[int, int]:
    """Split a packed score into its middlegame and endgame halves."""
    eg = ((total + PACK_HALF) & PACK_MASK) - PACK_HALF
    return (total - eg) >> PACK_SHIFT, eg


def _build_chunk_tables() -> list[array[int]]:
    """Return per-(colour, piece, 16-bit quarter) tables of packed PST sums.

    CHUNK_TABLES[(colour * 7 + piece) * 4 + quarter][bits] is the packed score of every
    piece of that colour and type standing on the squares set in the 16-bit chunk. White
    scores are positive, black negative, and the black tables read from the black side.
    """
    tables: list[array[int]] = []
    for colour in (0, 1):
        for pt in range(7):
            for quarter in range(4):
                if pt == 0:
                    tables.append(array("q", [0] * 65536))
                    continue
                values: list[int] = []
                for i in range(16):
                    sq = quarter * 16 + i
                    if colour:
                        values.append(pack(PIECE_MG[pt] + RAW_MG[pt][sq ^ 56],
                                           PIECE_EG[pt] + RAW_EG[pt][sq ^ 56]))
                    else:
                        values.append(-pack(PIECE_MG[pt] + RAW_MG[pt][sq],
                                            PIECE_EG[pt] + RAW_EG[pt][sq]))
                table = [0] * 65536
                for x in range(1, 65536):
                    low = x & -x
                    table[x] = table[x ^ low] + values[low.bit_length() - 1]
                tables.append(array("q", table))
    return tables


CHUNK_TABLES: list[array[int]] = _build_chunk_tables()

# Pawn structure terms (indexed by rank from the pawn's own side).
PASSED_MG: tuple[int, ...] = (0, 4, 8, 16, 32, 60, 100, 0)
PASSED_EG: tuple[int, ...] = (0, 12, 20, 38, 68, 120, 190, 0)
CONNECTED_PASSER: int = pack(15, 30)
DOUBLED_PAWN: int = pack(-12, -22)
ISOLATED_PAWN: int = pack(-12, -16)
BISHOP_PAIR: int = pack(30, 45)
ROOK_OPEN_FILE: int = pack(22, 12)
ROOK_SEMI_OPEN_FILE: int = pack(10, 8)
ROOK_SEVENTH: int = pack(22, 36)
CASTLED_KING: int = 24
TEMPO: int = 14

RANK_7_WHITE: int = 0x00FF000000000000
RANK_2_BLACK: int = 0x000000000000FF00
RANK_8: int = 0xFF00000000000000
RANK_1: int = 0x00000000000000FF
LIGHT_SQUARES: int = chess.BB_LIGHT_SQUARES
DARK_SQUARES: int = chess.BB_DARK_SQUARES

FILE_MASKS: list[int] = [0] * 8
for _f in range(8):
    _mask = 0
    for _r in range(8):
        _mask |= 1 << (_r * 8 + _f)
    FILE_MASKS[_f] = _mask

ADJACENT_FILES: list[int] = [0] * 8
for _f in range(8):
    _adj = 0
    if _f > 0:
        _adj |= FILE_MASKS[_f - 1]
    if _f < 7:
        _adj |= FILE_MASKS[_f + 1]
    ADJACENT_FILES[_f] = _adj

PASSED_MASK_WHITE: list[int] = [0] * 64
PASSED_MASK_BLACK: list[int] = [0] * 64
for _sq in range(64):
    _f = _sq % 8
    _r = _sq // 8
    _w = 0
    _b = 0
    for _file in (_f - 1, _f, _f + 1):
        if 0 <= _file <= 7:
            for _rank in range(_r + 1, 8):
                _w |= 1 << (_rank * 8 + _file)
            for _rank in range(0, _r):
                _b |= 1 << (_rank * 8 + _file)
    PASSED_MASK_WHITE[_sq] = _w
    PASSED_MASK_BLACK[_sq] = _b

# Distance of a square from the centre (0 at d4/e4/d5/e5, 6 in the corners), and the
# Manhattan distance between two squares, for driving a bare king to the edge.
CENTER_DISTANCE: list[int] = [
    int(2 * max(abs((sq & 7) - 3.5), abs((sq >> 3) - 3.5))) - 1 for sq in range(64)
]
MOP_UP_MATERIAL: int = 400


def king_distance(a: int, b: int) -> int:
    return abs((a & 7) - (b & 7)) + abs((a >> 3) - (b >> 3))


# Late move reduction table, indexed [depth][move number].
LMR_TABLE: list[list[int]] = [
    [
        0 if d == 0 or m == 0 else int(0.75 + math.log(d) * math.log(m) / 2.25)
        for m in range(64)
    ]
    for d in range(64)
]
LMP_LIMITS: tuple[tuple[int, ...], tuple[int, ...]] = (
    tuple((3 + d * d) // 2 for d in range(8)),
    tuple(3 + d * d for d in range(8)),
)

# ---------------------------------------------------------------------------
# Persistent state (one process per game, so this lives for the whole game)
# ---------------------------------------------------------------------------

TTEntry = tuple[int, int, int, Move | None, int | None]

TT: dict[int, TTEntry] = {}
TT_OLD: dict[int, TTEntry] = {}
PAWN_CACHE: dict[tuple[int, int], int] = {}
GAME_HISTORY: set[int] = set()

killers: list[list[Move | None]] = [[None, None] for _ in range(MAX_PLY + 8)]
history: list[list[int]] = [[0] * 4096, [0] * 4096]
counter_moves: list[list[Move | None]] = [[None] * 4096, [None] * 4096]
PATH_KEYS: list[int] = [0] * (MAX_PLY + 8)
EVAL_STACK: list[int] = [0] * (MAX_PLY + 8)

nodes: int = 0
aborted: bool = False
hard_stop_time: float = 0.0
stop_flag: bool = False
ponder_thread: threading.Thread | None = None


def score_to_tt(score: int, ply: int) -> int:
    """Make a mate score relative to the root before storing it."""
    if score >= MATE_BOUND:
        return score + ply
    if score <= -MATE_BOUND:
        return score - ply
    return score


def score_from_tt(score: int, ply: int) -> int:
    """Make a stored mate score relative to the current node."""
    if score >= MATE_BOUND:
        return score - ply
    if score <= -MATE_BOUND:
        return score + ply
    return score


def tt_probe(key: int) -> TTEntry | None:
    """Look a position up in the current generation, then the previous one."""
    entry = TT.get(key)
    if entry is None:
        entry = TT_OLD.get(key)
    return entry


def tt_store(key: int, entry: TTEntry) -> None:
    """Store an entry, rolling the generations over when the table is full."""
    global TT, TT_OLD
    old = TT.get(key)
    if old is None or entry[0] >= old[0] or entry[2] == FLAG_EXACT:
        TT[key] = entry
    if len(TT) > TT_GENERATION_LIMIT:
        TT_OLD = TT
        TT = {}


def is_search_draw(board: chess.Board, key: int, ply: int) -> bool:
    """Return whether this non-root search position is an automatic draw.

    A quiescence leaf still belongs to the current variation, so it must use the
    same fifty-move and repetition logic as the full-width search.
    """
    if ply == 0:
        return False
    halfmove = board.halfmove_clock
    if halfmove >= 100:
        return True
    if halfmove < 4:
        return False
    i = ply - 4
    oldest = ply - halfmove
    while i >= 0 and i >= oldest:
        if PATH_KEYS[i] == key:
            return True
        i -= 2
    return key in GAME_HISTORY


# ---------------------------------------------------------------------------
# Static exchange evaluation
# ---------------------------------------------------------------------------


def see(board: chess.Board, move: Move) -> int:
    """Static exchange evaluation of a capture with x-ray attackers, in centipawns."""
    to_sq = move.to_square
    from_sq = move.from_square
    victim = board.piece_type_at(to_sq)
    attacker = board.piece_type_at(from_sq)
    if attacker is None:
        return 0
    gain = [SEE_VALS[victim] if victim is not None else SEE_VALS[chess.PAWN]]
    attacker_value = SEE_VALS[attacker]
    if move.promotion is not None:
        attacker_value = SEE_VALS[move.promotion]
        gain[0] += attacker_value - SEE_VALS[chess.PAWN]

    occupied = board.occupied & ~(1 << from_sq)
    side = not board.turn
    depth = 0
    while True:
        # Speculative score if the piece now on the target square gets recaptured.
        depth += 1
        gain.append(attacker_value - gain[depth - 1])
        if max(-gain[depth - 1], gain[depth]) < 0:
            break
        attackers = board.attackers_mask(side, to_sq, occupied) & occupied
        if not attackers:
            break
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
            subset = attackers & board.pieces_mask(pt, side)
            if subset:
                break
        occupied &= ~(subset & -subset)
        attacker_value = SEE_VALS[pt]
        side = not side
    while depth > 1:
        depth -= 1
        gain[depth - 1] = -max(-gain[depth - 1], gain[depth])
    return gain[0]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def pawn_structure(w_pawns: int, b_pawns: int) -> int:
    """Packed pawn-structure score from White's point of view, cached by structure."""
    cache_key = (w_pawns, b_pawns)
    cached = PAWN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    total = 0
    p = w_pawns
    while p:
        sq = (p & -p).bit_length() - 1
        p &= p - 1
        file_idx = sq & 7
        if not (PASSED_MASK_WHITE[sq] & b_pawns):
            rank = sq >> 3
            total += pack(PASSED_MG[rank], PASSED_EG[rank])
            if w_pawns & ADJACENT_FILES[file_idx]:
                total += CONNECTED_PASSER
        if not (w_pawns & ADJACENT_FILES[file_idx]):
            total += ISOLATED_PAWN
    p = b_pawns
    while p:
        sq = (p & -p).bit_length() - 1
        p &= p - 1
        file_idx = sq & 7
        if not (PASSED_MASK_BLACK[sq] & w_pawns):
            rank = 7 - (sq >> 3)
            total -= pack(PASSED_MG[rank], PASSED_EG[rank])
            if b_pawns & ADJACENT_FILES[file_idx]:
                total -= CONNECTED_PASSER
        if not (b_pawns & ADJACENT_FILES[file_idx]):
            total -= ISOLATED_PAWN
    for fm in FILE_MASKS:
        wc = w_pawns & fm
        if wc & (wc - 1):
            total += DOUBLED_PAWN
        bc = b_pawns & fm
        if bc & (bc - 1):
            total -= DOUBLED_PAWN

    if len(PAWN_CACHE) > PAWN_CACHE_LIMIT:
        PAWN_CACHE.clear()
    PAWN_CACHE[cache_key] = total
    return total


def king_shield(pawns: int, king_sq: int, home_rank_ok: bool, shield_rank_bit: int) -> int:
    """Middlegame penalty for missing pawn cover in front of a castled or central king."""
    if not home_rank_ok:
        return 0
    kf = king_sq & 7
    penalty = 0
    if kf >= 5:
        files: tuple[int, ...] = (5, 6, 7)
    elif kf <= 2:
        files = (0, 1, 2)
    else:
        if not (pawns & FILE_MASKS[kf]):
            return -35
        return -15
    for f in files:
        if not (pawns & FILE_MASKS[f]):
            penalty -= 25
        elif not (pawns & (1 << (shield_rank_bit + f))):
            penalty -= 10
    return penalty


def evaluate(board: chess.Board) -> int:
    """Static evaluation in centipawns from the side to move's point of view."""
    wo = board.occupied_co[True]
    bo = board.occupied_co[False]
    tables = CHUNK_TABLES

    total = 0
    for pt, bb in (
        (1, board.pawns),
        (2, board.knights),
        (3, board.bishops),
        (4, board.rooks),
        (5, board.queens),
        (6, board.kings),
    ):
        w = bb & wo
        if w:
            base = (7 + pt) * 4
            total += (
                tables[base][w & 0xFFFF]
                + tables[base + 1][(w >> 16) & 0xFFFF]
                + tables[base + 2][(w >> 32) & 0xFFFF]
                + tables[base + 3][w >> 48]
            )
        b = bb & bo
        if b:
            base = pt * 4
            total += (
                tables[base][b & 0xFFFF]
                + tables[base + 1][(b >> 16) & 0xFFFF]
                + tables[base + 2][(b >> 32) & 0xFFFF]
                + tables[base + 3][b >> 48]
            )

    w_pawns = board.pawns & wo
    b_pawns = board.pawns & bo
    total += pawn_structure(w_pawns, b_pawns)

    minors = board.knights | board.bishops
    w_minors = (minors & wo).bit_count()
    b_minors = (minors & bo).bit_count()
    w_rooks_n = (board.rooks & wo).bit_count()
    b_rooks_n = (board.rooks & bo).bit_count()
    w_queens_n = (board.queens & wo).bit_count()
    b_queens_n = (board.queens & bo).bit_count()
    phase = w_minors + b_minors + 2 * (w_rooks_n + b_rooks_n) + 4 * (w_queens_n + b_queens_n)

    wb = board.bishops & wo
    if wb & (wb - 1):
        total += BISHOP_PAIR
    bb_ = board.bishops & bo
    if bb_ & (bb_ - 1):
        total -= BISHOP_PAIR

    w_rooks = board.rooks & wo
    wr = w_rooks
    if wr & RANK_7_WHITE:
        total += ROOK_SEVENTH
    while wr:
        sq = (wr & -wr).bit_length() - 1
        wr &= wr - 1
        f_mask = FILE_MASKS[sq & 7]
        if not (w_pawns & f_mask):
            total += ROOK_OPEN_FILE if not (b_pawns & f_mask) else ROOK_SEMI_OPEN_FILE
    b_rooks = board.rooks & bo
    br = b_rooks
    if br & RANK_2_BLACK:
        total -= ROOK_SEVENTH
    while br:
        sq = (br & -br).bit_length() - 1
        br &= br - 1
        f_mask = FILE_MASKS[sq & 7]
        if not (b_pawns & f_mask):
            total -= ROOK_OPEN_FILE if not (w_pawns & f_mask) else ROOK_SEMI_OPEN_FILE

    mg, eg = unpack(total)

    if phase >= 8:
        w_king = (board.kings & wo).bit_length() - 1
        b_king = (board.kings & bo).bit_length() - 1
        if w_king >= 0:
            mg += king_shield(w_pawns, w_king, w_king >> 3 <= 1, 8)
            w_castle_rooks = (1 << chess.D1) | (1 << chess.F1)
            if w_king in (chess.C1, chess.G1) and w_rooks & w_castle_rooks:
                mg += CASTLED_KING
        if b_king >= 0:
            mg -= king_shield(b_pawns, b_king, b_king >> 3 >= 6, 48)
            b_castle_rooks = (1 << chess.D8) | (1 << chess.F8)
            if b_king in (chess.C8, chess.G8) and b_rooks & b_castle_rooks:
                mg -= CASTLED_KING

    # Mop-up: when the defender has no pawns and is a rook or more behind, reward pushing
    # the defending king to the edge and bringing our king close, so mates get found.
    w_material = 320 * w_minors + 500 * w_rooks_n + 900 * w_queens_n
    b_material = 320 * b_minors + 500 * b_rooks_n + 900 * b_queens_n
    if not b_pawns and w_material - b_material >= MOP_UP_MATERIAL:
        w_king = (board.kings & wo).bit_length() - 1
        b_king = (board.kings & bo).bit_length() - 1
        eg += 10 * CENTER_DISTANCE[b_king] + 4 * (14 - king_distance(w_king, b_king))
    elif not w_pawns and b_material - w_material >= MOP_UP_MATERIAL:
        w_king = (board.kings & wo).bit_length() - 1
        b_king = (board.kings & bo).bit_length() - 1
        eg -= 10 * CENTER_DISTANCE[w_king] + 4 * (14 - king_distance(w_king, b_king))

    if phase > 24:
        phase = 24
    tapered = mg * phase + eg * (24 - phase)
    score = tapered // 24 if tapered >= 0 else -((-tapered) // 24)

    # Drawish endgames: the stronger side cannot win with a lone minor or two knights.
    if score > 0 and not w_pawns and not w_rooks_n and not w_queens_n:
        if w_minors <= 1 or (w_minors == 2 and not (board.bishops & wo)):
            score //= 16  # positive, so floor division is truncation
    elif score < 0 and not b_pawns and not b_rooks_n and not b_queens_n:  # noqa: SIM102
        if b_minors <= 1 or (b_minors == 2 and not (board.bishops & bo)):
            score = -((-score) // 16)
    if (
        w_minors == 1
        and b_minors == 1
        and not (board.rooks | board.queens | board.knights)
        and bool(wb & LIGHT_SQUARES) != bool(bb_ & LIGHT_SQUARES)
    ):
        score = score // 2 if score >= 0 else -((-score) // 2)

    score += TEMPO if board.turn else -TEMPO
    return score if board.turn else -score


# ---------------------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------------------


def capture_score(board: chess.Board, move: Move) -> int:
    """MVV-LVA ordering score for a capture or promotion."""
    victim = board.piece_type_at(move.to_square)
    attacker = board.piece_type_at(move.from_square)
    score = 10 * (victim if victim is not None else 1) - (attacker if attacker is not None else 1)
    if move.promotion is not None:
        score += 60 if move.promotion == chess.QUEEN else -60
    return score


def ordered_moves(
    board: chess.Board,
    tt_move: Move | None,
    ply: int,
    counter: Move | None,
) -> Iterator[tuple[Move, bool, int, int]]:
    """Yield legal moves in stages: (move, is_capture, stage, see_value).

    Later stages are only generated when the earlier ones fail to produce a cutoff,
    which is what makes the ordering cheap as well as good.
    """
    if tt_move is not None and board.is_legal(tt_move):
        yield tt_move, board.is_capture(tt_move), STAGE_TT, 0

    good: list[tuple[int, Move]] = []
    dubious: list[Move] = []
    for move in board.generate_legal_captures():
        if move == tt_move:
            continue
        victim = board.piece_type_at(move.to_square)
        attacker = board.piece_type_at(move.from_square)
        v_val = SEE_VALS[victim] if victim is not None else 100
        a_val = SEE_VALS[attacker] if attacker is not None else 100
        if v_val >= a_val or move.promotion == chess.QUEEN:
            good.append((capture_score(board, move), move))
        else:
            dubious.append(move)
    good.sort(key=lambda t: t[0], reverse=True)
    for _, move in good:
        yield move, True, STAGE_GOOD_CAPTURE, 0

    k1, k2 = killers[ply]
    tried: list[Move] = []
    for candidate in (k1, k2, counter):
        if (
            candidate is not None
            and candidate != tt_move
            and candidate not in tried
            and not board.is_capture(candidate)
            and board.is_legal(candidate)
        ):
            tried.append(candidate)
            yield candidate, False, STAGE_KILLER, 0

    hist = history[1 if board.turn else 0]
    ep_square = board.ep_square
    quiets: list[tuple[int, Move]] = []
    for move in board.generate_legal_moves(chess.BB_ALL, ~board.occupied & chess.BB_ALL):
        if move == tt_move or move in tried:
            continue
        if ep_square is not None and move.to_square == ep_square and board.is_en_passant(move):
            continue
        score = hist[(move.from_square << 6) | move.to_square]
        if move.promotion is not None:
            score += 1_000_000 if move.promotion == chess.QUEEN else -1_000_000
        quiets.append((score, move))
    quiets.sort(key=lambda t: t[0], reverse=True)
    for _, move in quiets:
        yield move, False, STAGE_QUIET, 0

    if dubious:
        bad: list[tuple[int, Move]] = []
        for move in dubious:
            gain = see(board, move)
            bad.append((gain, move))
        bad.sort(key=lambda t: t[0], reverse=True)
        for gain, move in bad:
            yield move, True, STAGE_BAD_CAPTURE, gain


def update_history(
    hist: list[int], quiets_tried: list[Move], cutoff: Move, depth: int
) -> None:
    """History with gravity: reward the cutoff move, penalise the quiets tried before it."""
    bonus = min(1536, 16 * depth * depth)
    for move in quiets_tried:
        idx = (move.from_square << 6) | move.to_square
        h = hist[idx]
        if move == cutoff:
            hist[idx] = h + bonus - (h * bonus) // 16384
        else:
            hist[idx] = h - bonus - (h * bonus) // 16384


# ---------------------------------------------------------------------------
# Quiescence search
# ---------------------------------------------------------------------------


def qsearch(board: chess.Board, alpha: int, beta: int, ply: int) -> int:
    """Resolve captures (and queen promotions) so the evaluation is measured at rest."""
    global nodes, aborted
    nodes += 1
    if not (nodes & 511) and (stop_flag or time.perf_counter() >= hard_stop_time):
        aborted = True
        return 0
    if ply >= MAX_PLY:
        return evaluate(board)

    key = hash(board._transposition_key())
    PATH_KEYS[ply] = key
    if is_search_draw(board, key, ply):
        return DRAW_SCORE

    if TABLEBASE is not None and (board.occupied).bit_count() <= 4 and not board.is_check():
        wdl = TABLEBASE.get_wdl(board)
        if wdl is not None:
            if wdl == 2:
                return MATE - 100 - ply
            elif wdl == -2:
                return -MATE + 100 + ply
            elif wdl == 0:
                return DRAW_SCORE
            elif wdl > 0:
                return 5000
            else:
                return -5000

    entry = tt_probe(key)
    tt_move: Move | None = None
    tt_eval: int | None = None
    if entry is not None:
        _, tt_score, tt_flag, tt_move, tt_eval = entry
        tt_score = score_from_tt(tt_score, ply)
        if (
            tt_flag == FLAG_EXACT
            or (tt_flag == FLAG_LOWER and tt_score >= beta)
            or (tt_flag == FLAG_UPPER and tt_score <= alpha)
        ):
            return tt_score

    in_check = board.is_check()
    stand_pat: int | None = None
    if in_check:
        best = -INF
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply
        moves.sort(
            key=lambda m: (capture_score(board, m) + 1000) if board.is_capture(m) else 0,
            reverse=True,
        )
    else:
        stand_pat = tt_eval if tt_eval is not None else evaluate(board)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        best = stand_pat
        moves = list(board.generate_legal_captures())
        promo_from = board.pawns & board.occupied_co[board.turn]
        promo_from &= RANK_7_WHITE if board.turn else RANK_2_BLACK
        if promo_from:
            to_mask = (RANK_8 if board.turn else RANK_1) & ~board.occupied
            moves.extend(
                m
                for m in board.generate_legal_moves(promo_from, to_mask)
                if m.promotion == chess.QUEEN
            )
        moves.sort(key=lambda m: capture_score(board, m), reverse=True)
        if tt_move is not None and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)

    original_alpha = alpha
    best_move: Move | None = None
    for move in moves:
        if stand_pat is not None:
            victim = board.piece_type_at(move.to_square)
            v_val = SEE_VALS[victim] if victim is not None else 100
            if move.promotion is not None:
                v_val += 800
            if stand_pat + v_val + 120 <= alpha:
                continue
            attacker = board.piece_type_at(move.from_square)
            if (
                victim is not None
                and attacker is not None
                and v_val < SEE_VALS[attacker]
                and see(board, move) < 0
            ):
                continue
        board.push(move)
        score = -qsearch(board, -beta, -alpha, ply + 1)
        board.pop()
        if aborted:
            return 0
        if score > best:
            best = score
            best_move = move
            if score > alpha:
                alpha = score
                if score >= beta:
                    break

    flag = FLAG_EXACT
    if best >= beta:
        flag = FLAG_LOWER
    elif best <= original_alpha:
        flag = FLAG_UPPER
    tt_store(key, (0, score_to_tt(best, ply), flag, best_move, stand_pat))
    return best


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------


def negamax(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    is_pv: bool,
    can_null: bool,
) -> int:
    """Principal variation search with pruning. Fail-soft."""
    global nodes, aborted
    nodes += 1
    if not (nodes & 511) and (stop_flag or time.perf_counter() >= hard_stop_time):
        aborted = True
        return 0
    if ply >= MAX_PLY:
        return evaluate(board)

    in_check = board.is_check()
    if in_check:
        depth += 1
    if depth <= 0:
        return qsearch(board, alpha, beta, ply)

    if ply > 0 and TABLEBASE is not None and (board.occupied).bit_count() <= 4 and not in_check:
        wdl = TABLEBASE.get_wdl(board)
        if wdl is not None:
            if wdl == 2:
                return MATE - 100 - ply
            elif wdl == -2:
                return -MATE + 100 + ply
            elif wdl == 0:
                return DRAW_SCORE
            elif wdl > 0:
                return 5000
            else:
                return -5000

    key = hash(board._transposition_key())
    PATH_KEYS[ply] = key

    if is_search_draw(board, key, ply):
        return DRAW_SCORE

    if ply > 0:

        # Mate distance pruning
        if alpha < -MATE + ply:
            alpha = -MATE + ply
        if beta > MATE - ply - 1:
            beta = MATE - ply - 1
        if alpha >= beta:
            return alpha

    entry = tt_probe(key)
    tt_move: Move | None = None
    tt_eval: int | None = None
    tt_score = 0
    tt_flag = FLAG_EXACT
    if entry is not None:
        tt_depth, tt_score, tt_flag, tt_move, tt_eval = entry
        tt_score = score_from_tt(tt_score, ply)
        if tt_depth >= depth and not is_pv and (
            tt_flag == FLAG_EXACT
            or (tt_flag == FLAG_LOWER and tt_score >= beta)
            or (tt_flag == FLAG_UPPER and tt_score <= alpha)
        ):
            return tt_score

    if in_check:
        static_eval = -INF
        improving = False
    else:
        static_eval = tt_eval if tt_eval is not None else evaluate(board)
        if entry is not None and (
            (tt_flag == FLAG_LOWER and tt_score > static_eval)
            or (tt_flag == FLAG_UPPER and tt_score < static_eval)
            or tt_flag == FLAG_EXACT
        ):
            static_eval = tt_score
        improving = ply >= 2 and static_eval > EVAL_STACK[ply - 2]
    EVAL_STACK[ply] = static_eval

    if not is_pv and not in_check and abs(beta) < MATE_BOUND:
        # Reverse futility pruning
        if depth <= 7 and static_eval - (80 * depth - (40 if improving else 0)) >= beta:
            return static_eval

        # Razoring
        if depth <= 3 and static_eval + 240 * depth <= alpha:
            score = qsearch(board, alpha, beta, ply)
            if aborted:
                return 0
            if score <= alpha:
                return score

        # Null move pruning
        if (
            can_null
            and depth >= 3
            and static_eval >= beta
            and board.occupied_co[board.turn] & ~board.pawns & ~board.kings
        ):
            reduction = 3 + depth // 3 + min(3, (static_eval - beta) // 200)
            board.push(Move.null())
            score = -negamax(board, depth - 1 - reduction, -beta, -beta + 1, ply + 1, False, False)
            board.pop()
            if aborted:
                return 0
            if score >= beta:
                return beta

    # Internal iterative reduction: no hash move means the subtree is cheap to skip.
    if tt_move is None and depth >= 4:
        depth -= 1

    prev_move = board.move_stack[-1] if board.move_stack else None
    counter: Move | None = None
    turn_idx = 1 if board.turn else 0
    if prev_move is not None:
        counter = counter_moves[turn_idx][(prev_move.from_square << 6) | prev_move.to_square]
    hist = history[turn_idx]

    best_score = -INF
    best_move: Move | None = None
    original_alpha = alpha
    moves_searched = 0
    quiet_count = 0
    quiets_tried: list[Move] = []
    lmp_limit = LMP_LIMITS[1 if improving else 0][depth] if depth < 8 else 10_000
    futility_margin = static_eval + 100 + 110 * depth

    for move, is_capture, stage, see_value in ordered_moves(board, tt_move, ply, counter):
        is_quiet = not is_capture and move.promotion is None

        if moves_searched > 0 and not is_pv and not in_check and best_score > -MATE_BOUND:
            if is_quiet:
                if depth <= 4 and quiet_count >= lmp_limit:
                    continue
                if depth <= 4 and futility_margin <= alpha:
                    continue
                if depth <= 2 and hist[(move.from_square << 6) | move.to_square] < -3000:
                    continue
            elif stage == STAGE_BAD_CAPTURE and depth <= 4 and see_value < -90 * depth:
                continue

        board.push(move)
        new_depth = depth - 1
        if moves_searched == 0:
            score = -negamax(board, new_depth, -beta, -alpha, ply + 1, is_pv, True)
        else:
            reduction = 0
            if depth >= 3 and moves_searched >= 2:
                if is_quiet:
                    reduction = LMR_TABLE[min(depth, 63)][min(moves_searched, 63)]
                    if is_pv:
                        reduction -= 1
                    if not improving:
                        reduction += 1
                    if stage == STAGE_KILLER:
                        reduction -= 1
                    if board.is_check():
                        reduction -= 1
                elif stage == STAGE_BAD_CAPTURE:
                    reduction = 1
                if reduction > new_depth - 1:
                    reduction = new_depth - 1
                if reduction < 0:
                    reduction = 0
            score = -negamax(board, new_depth - reduction, -alpha - 1, -alpha, ply + 1, False, True)
            if reduction > 0 and score > alpha and not aborted:
                score = -negamax(board, new_depth, -alpha - 1, -alpha, ply + 1, False, True)
            if is_pv and alpha < score < beta and not aborted:
                score = -negamax(board, new_depth, -beta, -alpha, ply + 1, True, True)
        board.pop()
        if aborted:
            return 0

        moves_searched += 1
        if is_quiet:
            quiet_count += 1
            quiets_tried.append(move)

        if score > best_score:
            best_score = score
            best_move = move
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if is_quiet:
                        k = killers[ply]
                        if k[0] != move:
                            k[1] = k[0]
                            k[0] = move
                        if prev_move is not None:
                            counter_moves[turn_idx][
                                (prev_move.from_square << 6) | prev_move.to_square
                            ] = move
                        update_history(hist, quiets_tried, move, depth)
                    break

    if moves_searched == 0:
        return -MATE + ply if in_check else DRAW_SCORE

    flag = FLAG_EXACT
    if best_score >= beta:
        flag = FLAG_LOWER
    elif best_score <= original_alpha:
        flag = FLAG_UPPER
    tt_store(
        key,
        (depth, score_to_tt(best_score, ply), flag, best_move, None if in_check else static_eval),
    )
    return best_score


def search_root(
    board: chess.Board, root_moves: list[Move], depth: int, alpha: int, beta: int
) -> tuple[int, Move | None, int]:
    """Search the root moves in order. Returns (score, best move, moves completed)."""
    best_score = -INF
    best_move: Move | None = None
    searched = 0
    for move in root_moves:
        board.push(move)
        if searched == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, 1, True, True)
        else:
            score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1, False, True)
            if not aborted and alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, 1, True, True)
        board.pop()
        if aborted:
            return best_score, best_move, searched
        searched += 1
        if score > best_score:
            best_score = score
            best_move = move
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    return best_score, best_move, searched


def iterative_deepening(
    board: chess.Board,
    soft_stop: float,
    max_depth: int,
    verbose: bool,
) -> Move:
    """Deepen until the soft limit says another iteration will not fit."""
    global aborted, nodes
    start = time.perf_counter()
    root_key = hash(board._transposition_key())
    PATH_KEYS[0] = root_key
    EVAL_STACK[0] = evaluate(board) if not board.is_check() else -INF

    entry = tt_probe(root_key)
    tt_move = entry[3] if entry is not None else None
    root_moves = [m for m, _, _, _ in ordered_moves(board, tt_move, 0, None)]
    best_move = root_moves[0]
    best_score = 0
    stable_iterations = 0

    for depth in range(1, max_depth + 1):
        if depth >= 4:
            delta = 25
            alpha = max(-INF, best_score - delta)
            beta = min(INF, best_score + delta)
        else:
            delta = INF
            alpha, beta = -INF, INF

        while True:
            score, move, completed = search_root(board, root_moves, depth, alpha, beta)
            if aborted:
                break
            if alpha <= -INF and beta >= INF:
                break
            if score <= alpha:
                alpha = max(-INF, alpha - delta)
                delta *= 2
            elif score >= beta:
                beta = min(INF, beta + delta)
                delta *= 2
                if move is not None and move != root_moves[0]:
                    root_moves.remove(move)
                    root_moves.insert(0, move)
            else:
                break

        if aborted:
            # A move that beat the previous best with a completed search is a real improvement.
            if move is not None and completed > 1 and move != root_moves[0]:
                best_move = move
            break

        if move is not None:
            if move == best_move:
                stable_iterations += 1
            else:
                stable_iterations = 0
            best_move = move
            best_score = score
            if move != root_moves[0]:
                root_moves.remove(move)
                root_moves.insert(0, move)

        elapsed = time.perf_counter() - start
        if verbose:
            print(
                f"depth {depth} score {score} nodes {nodes} time {elapsed * 1000:.0f}ms "
                f"move {best_move.uci()}"
            )
        if abs(score) >= MATE_BOUND and depth >= 6:
            break
        budget = soft_stop - start
        if stable_iterations >= 2:
            budget *= 0.8
        elif stable_iterations == 0 and depth >= 4:
            budget *= 1.35
        if elapsed >= 0.55 * budget:
            break
    return best_move


# ---------------------------------------------------------------------------
# Time management and pondering
# ---------------------------------------------------------------------------


def time_budget(board: chess.Board, time_left_ms: int) -> tuple[float, float]:
    """Return (soft, hard) budgets in seconds for this move."""
    non_pawn = (board.occupied & ~board.pawns & ~board.kings).bit_count()
    moves_to_go = max(18, 16 + non_pawn)
    soft = time_left_ms / moves_to_go + min(0.8 * INCREMENT_MS, 0.1 * time_left_ms)
    soft = min(soft, time_left_ms * 0.25)
    fraction = 0.4 if time_left_ms > 5000 else 0.25
    hard = min(2.8 * soft, time_left_ms * fraction, time_left_ms - 150.0)
    hard = max(hard, 30.0)
    soft = min(soft, hard)
    return soft / 1000.0, hard / 1000.0


def ponder(board: chess.Board) -> None:
    """Fill the hash table while the opponent thinks. Stops when stop_flag is set."""
    global aborted, hard_stop_time, nodes
    try:
        hard_stop_time = float("inf")
        aborted = False
        nodes = 0
        if board.is_game_over():
            return
        iterative_deepening(board, float("inf"), MAX_PLY - 1, False)
    except Exception as exc:  # a ponder failure must never take the game down
        print(f"ponder error: {exc!r}")


def stop_pondering() -> None:
    """Halt the ponder thread and wait for it, so search state is single-owner again."""
    global stop_flag, ponder_thread
    if ponder_thread is not None:
        stop_flag = True
        ponder_thread.join()
        ponder_thread = None
    stop_flag = False


def start_pondering(board: chess.Board) -> None:
    global ponder_thread
    ponder_board = board.copy()
    ponder_thread = threading.Thread(target=ponder, args=(ponder_board,), daemon=True)
    ponder_thread.start()


def get_tablebase_move(board: chess.Board) -> Move | None:
    """Return the theoretically optimal move from Syzygy tablebases, or None."""
    if TABLEBASE is None or (board.occupied).bit_count() > 4:
        return None
    root_wdl = TABLEBASE.get_wdl(board)
    if root_wdl is None:
        return None
    root_dtz = TABLEBASE.get_dtz(board)
    if root_dtz is None:
        return None

    best_move: Move | None = None
    best_rank: tuple[int, int, int] | None = None

    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move

        key = hash(board._transposition_key())
        is_drawn = (
            board.is_stalemate()
            or board.is_insufficient_material()
            or (root_wdl > 0 and key in GAME_HISTORY)
        )
        if is_drawn:
            opp_wdl: int | None = 0
            opp_dtz: int | None = 0
        else:
            opp_wdl = TABLEBASE.get_wdl(board)
            opp_dtz = TABLEBASE.get_dtz(board)
        board.pop()

        if opp_wdl is None or opp_dtz is None:
            continue

        my_wdl = -opp_wdl
        is_zeroing = (
            board.is_capture(move)
            or board.piece_type_at(move.from_square) == chess.PAWN
        )

        if my_wdl > 0:
            rank = (my_wdl, 1 if is_zeroing else 0, opp_dtz)
        elif my_wdl == 0:
            rank = (0, 0, 0)
        else:
            rank = (my_wdl, 0, opp_dtz)

        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_move = move

    return best_move


def fallback_move(board: chess.Board) -> Move:
    """A legal move to play if the search ever fails: prefer captures, then anything."""
    captures = list(board.generate_legal_captures())
    if captures:
        captures.sort(key=lambda m: capture_score(board, m), reverse=True)
        return captures[0]
    return next(iter(board.legal_moves))


# ---------------------------------------------------------------------------
# Platform entrypoint
# ---------------------------------------------------------------------------


def get_move(fen: str, time_left_ms: int) -> str:
    """Return the engine's best move in UCI within the time budget."""
    global aborted, hard_stop_time, nodes
    start = time.perf_counter()
    stop_pondering()

    board = chess.Board(fen)
    legal = list(board.legal_moves)
    if not legal:
        return "0000"
    root_key = hash(board._transposition_key())
    GAME_HISTORY.add(root_key)
    if len(legal) == 1:
        best = legal[0]
    else:
        tb_move = get_tablebase_move(board)
        if tb_move is not None:
            best = tb_move
        else:
            soft, hard = time_budget(board, time_left_ms)
            hard_stop_time = start + hard
            aborted = False
            nodes = 0
            for k in killers:
                k[0] = None
                k[1] = None
            try:
                best = iterative_deepening(board, start + soft, MAX_PLY - 1, True)
            except Exception as exc:  # never lose a game to a crash
                print(f"search error: {exc!r}")
                best = fallback_move(board)
            if best not in legal:
                best = fallback_move(board)

    board.push(best)
    GAME_HISTORY.add(hash(board._transposition_key()))
    start_pondering(board)
    return best.uci()
