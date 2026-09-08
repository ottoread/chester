"""how the engine stores the board and works out moves.

a bitboard is a 64-bit number with one bit for each square. a 1 marks a square
we're interested in, like one containing a white pawn. each colour and piece
type gets its own bitboard. squares go a1=0, b1=1, ..., h1=7, a2=8, ..., h8=63.

numba compiles the busy parts of the code to make them faster. we store bitboards
as signed int64 numbers, so setting bit 63 makes the number negative. that's fine:
the bits still mark the same squares, and i64() keeps them in the right format.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from nnue import FT_BIASES, FT_WEIGHTS, refresh_accumulator, update_accumulator

#---------------------------------------------------------------------------
#encoding
#---------------------------------------------------------------------------

#piece names start with w for white or b for black
#p/n/b/r/q/k = pawn/knight/bishop/rook/queen/king; white is 0..5, black 6..11, empty 12
WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK, EMPTY = range(13)
WHITE, BLACK = 0, 1

#pos[ply, column] stores a position; a ply is one player's move in the search
#we copy the row before making a move, so the previous position stays there
#the numbers below tell us which column to look in
P_BB = 0  #the 12 piece bitboards go in columns 0..11
P_OCC_W = 12  #squares with white pieces
P_OCC_B = 13  #squares with black pieces
P_OCC = 14  #squares with any piece
P_SIDE = 15  #whose turn it is: 0 for white, 1 for black
P_CASTLE = 16  #castling rights: 1/2 = white kingside/queenside, 4/8 = black kingside/queenside
P_EP = 17  #en passant target square, or -1 if there is none
P_HALFMOVE = 18  #plies since a pawn move or capture, for the fifty-move rule
P_KEY = 19  #zobrist hash, a fingerprint for recognising a position
P_MG = 20  #material and square bonuses for the old middlegame evaluator
P_EG = 21  #the same kind of score for the old endgame evaluator
P_PHASE = 22  #estimates the game phase from the pieces left; search uses this too
P_WIDTH = 24  #space for 24 columns per row; column 23 is unused

#we pack a move into one number: from | to << 6 | promo << 12 | flag << 15
#bits 0..5 store the starting square, and 6..11 store where it goes
#bits 12..14 store promotion: 0=none, 1=knight, 2=bishop, 3=rook, 4=queen
#bits 15..17 store the move type from the flags below
FLAG_NORMAL = 0
FLAG_CAPTURE = 1
FLAG_DOUBLE = 2  #a pawn moving forward two squares
FLAG_EP = 3  #en passant capture
FLAG_CASTLE = 4
MAX_MOVES = 256  #room for this many moves per position
MAX_PLY = 128  #how far the search stack can go; the actual game can be longer


def i64(v: int) -> int:
    """fit a python integer into the signed 64-bit format our arrays use.

    python integers can keep growing, but these arrays only have room for 64 bits.
    for example, 1 << 63 becomes -2**63 while keeping the same bits.
    """
    #keep just the bottom 64 bits, even if v is negative
    v &= (1 << 64) - 1
    #if the top bit is 1, turn it into the matching negative number
    return v - (1 << 64) if v >= (1 << 63) else v


#these masks pick out whole files (columns) or ranks (rows)
#0x0101010101010101 marks a1 through a8; shifting left picks the next file
#the not_file masks help stop sideways shifts wrapping around the board
BB_ALL = i64(0xFFFFFFFFFFFFFFFF)
FILE_A = i64(0x0101010101010101)
FILE_B = i64(FILE_A << 1)
FILE_G = i64(FILE_A << 6)
FILE_H = i64(FILE_A << 7)
NOT_FILE_A = i64(~0x0101010101010101)
NOT_FILE_H = i64(~(0x0101010101010101 << 7))
#0xff marks rank 1; shifting by eight bits moves the mask up one rank
RANK_1 = i64(0xFF)
RANK_2 = i64(0xFF << 8)
RANK_4 = i64(0xFF << 24)
RANK_5 = i64(0xFF << 32)
RANK_7 = i64(0xFF << 48)
RANK_8 = i64(0xFF << 56)

#---------------------------------------------------------------------------
#attack tables, built once at import and used by the compiled code
#---------------------------------------------------------------------------


def _build_tables() -> tuple[np.ndarray, ...]:
    """work out attack patterns once so we can look them up during search.

    returns knight attacks [square], king attacks [square], pawn attacks [colour,
    square], then rays [direction, square]. each entry is a bitboard.
    we treat the board as empty here. other functions handle pieces getting in
    the way and check whether a move leaves our king in check.
    """
    knight_attacks = np.zeros(64, dtype=np.int64)
    king_attacks = np.zeros(64, dtype=np.int64)
    pawn_attacks = np.zeros((2, 64), dtype=np.int64)
    sliding_rays = np.zeros((8, 64), dtype=np.int64)

    #each pair says how far to step in rank and file; north is towards rank 8
    #keep this order: ray_attacks() expects the first four directions to increase
    #square numbers (n, ne, e, nw) and the last four to decrease them (s, sw, w, se)
    direction_steps = ((1, 0), (1, 1), (0, 1), (1, -1), (-1, 0), (-1, -1), (0, -1), (-1, 1))
    for square in range(64):
        #count from zero, so a1 is rank 0 and file 0
        rank, file = divmod(square, 8)

        #try all eight knight jumps and skip any that land off the board
        for rank_step, file_step in (
            (2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)
        ):
            target_rank, target_file = rank + rank_step, file + file_step
            if 0 <= target_rank < 8 and 0 <= target_file < 8:
                #turn the destination into a square number and mark its bit
                knight_attacks[square] |= i64(1 << (target_rank * 8 + target_file))

        #try the king's neighbouring squares; skip (0, 0) because that's where it is now
        for rank_step in (-1, 0, 1):
            for file_step in (-1, 0, 1):
                if rank_step or file_step:
                    target_rank, target_file = rank + rank_step, file + file_step
                    if 0 <= target_rank < 8 and 0 <= target_file < 8:
                        king_attacks[square] |= i64(1 << (target_rank * 8 + target_file))

        #pawns attack diagonally: white goes up a rank, black goes down
        #check the file too, so an attack cannot wrap around the board
        #forward pawn moves are handled elsewhere; these are just attack squares
        for file_step in (-1, 1):
            if 0 <= file + file_step < 8:
                if rank + 1 < 8:
                    pawn_attacks[WHITE, square] |= i64(1 << ((rank + 1) * 8 + file + file_step))
                if rank - 1 >= 0:
                    pawn_attacks[BLACK, square] |= i64(1 << ((rank - 1) * 8 + file + file_step))

        #follow each direction from the next square all the way to the board edge
        #later, the sliding attack code cuts the ray short where a piece blocks it
        for direction_index, (rank_step, file_step) in enumerate(direction_steps):
            target_rank, target_file = rank + rank_step, file + file_step
            ray_mask = 0
            while 0 <= target_rank < 8 and 0 <= target_file < 8:
                ray_mask |= 1 << (target_rank * 8 + target_file)
                target_rank += rank_step
                target_file += file_step
            sliding_rays[direction_index, square] = i64(ray_mask)
    return knight_attacks, king_attacks, pawn_attacks, sliding_rays


KNIGHT_ATT, KING_ATT, PAWN_ATT, RAYS = _build_tables()

_rng = np.random.default_rng(20260904)
ZOB_PIECE = _rng.integers(-(2**63), 2**63 - 1, size=(12, 64), dtype=np.int64)
ZOB_CASTLE = _rng.integers(-(2**63), 2**63 - 1, size=16, dtype=np.int64)
ZOB_EP = _rng.integers(-(2**63), 2**63 - 1, size=8, dtype=np.int64)
ZOB_SIDE = np.int64(_rng.integers(-(2**63), 2**63 - 1, dtype=np.int64))

DEBRUIJN = i64(0x03F79D71B4CB0A89)
DEBRUIJN_INDEX = np.zeros(64, dtype=np.int64)
for _i in range(64):
    DEBRUIJN_INDEX[(i64((1 << _i) * 0x03F79D71B4CB0A89) >> 58) & 63] = _i

CASTLE_RIGHTS_MASK = np.full(64, 15, dtype=np.int64)  # rights kept after a move touching sq
CASTLE_RIGHTS_MASK[0] = 15 & ~2  # a1 rook: lose white O-O-O
CASTLE_RIGHTS_MASK[7] = 15 & ~1  # h1 rook
CASTLE_RIGHTS_MASK[4] = 15 & ~3  # e1 king
CASTLE_RIGHTS_MASK[56] = 15 & ~8
CASTLE_RIGHTS_MASK[63] = 15 & ~4
CASTLE_RIGHTS_MASK[60] = 15 & ~12

# PeSTO tables for incremental evaluation. PST[piece][sq] already includes material and
# sign: white pieces add, black pieces subtract, and black's table is mirrored.
_PIECE_MG = (82, 337, 365, 477, 1025, 0)
_PIECE_EG = (94, 281, 297, 512, 936, 0)
_PHASE = (0, 1, 1, 2, 4, 0)
# fmt: off
_PESTO_MG = (
    (0, 0, 0, 0, 0, 0, 0, 0, 98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20,
     -14, 13, 6, 21, 23, 12, 17, -23, -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3, 33,
     -12, -35, -1, -20, -23, -15, 24, 38, -22, 0, 0, 0, 0, 0, 0, 0, 0),
    (-167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65,
     84, 129, 73, 44, -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9, 12,
     10, 19, 17, 25, -16, -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17, -28, -19,
     -23),
    (-29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35,
     50, 37, -2, -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14,
     27, 18, 10, 4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21),
    (32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61,
     16, -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17, 3,
     0, -5, -33, -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26),
    (-28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56, 47,
     57, -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11, -2, -5,
     2, 14, 5, -35, -8, 11, 2, 8, 15, -3, 1, -1, -18, -9, 10, -15, -25, -31, -50),
    (-65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20, 6,
     22, -22, -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51, -14,
     -14, -22, -46, -44, -30, -15, -27, 1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8, -28,
     24, 14),
)
_PESTO_EG = (
    (0, 0, 0, 0, 0, 0, 0, 0, 178, 173, 158, 134, 147, 132, 165, 187, 94, 100, 85, 67, 56, 53, 82,
     84, 32, 24, 13, 5, -2, 4, 17, 17, 13, 9, -3, -7, -7, -8, 3, -1, 4, 7, -6, 1, 0, -5, -1, -8,
     13, 8, 8, 10, 13, 0, 2, -7, 0, 0, 0, 0, 0, 0, 0, 0),
    (-58, -38, -13, -28, -31, -27, -63, -99, -25, -8, -25, -2, -9, -25, -24, -52, -24, -20, 10, 9,
     -1, -9, -19, -41, -17, 3, 22, 22, 22, 11, 8, -18, -18, -6, 16, 25, 16, 17, 4, -18, -23, -3,
     -1, 15, 10, -3, -20, -22, -42, -20, -10, -5, -2, -20, -23, -44, -29, -51, -23, -15, -22, -18,
     -50, -64),
    (-14, -21, -11, -8, -7, -9, -17, -24, -8, -4, 7, -12, -3, -13, -4, -14, 2, -8, 0, -1, -2, 6, 0,
     4, -3, 9, 12, 9, 14, 10, 3, 2, -6, 3, 13, 19, 7, 10, -3, -9, -12, -3, 8, 10, 13, 3, -7, -15,
     -14, -18, -7, -1, 4, -9, -15, -27, -23, -9, -23, -5, -9, -16, -5, -17),
    (13, 10, 18, 15, 12, 12, 8, 5, 11, 13, 13, 11, -3, 3, 8, 3, 7, 7, 7, 5, 4, -3, -5, -3, 4, 3,
     13, 1, 2, 1, -1, 2, 3, 5, 8, 4, -5, -6, -8, -11, -4, 0, -5, -1, -7, -12, -8, -16, -6, -6, 0,
     2, -9, -9, -11, -3, -9, 2, 3, -1, -5, -13, 4, -20),
    (-9, 22, 22, 27, 27, 19, 10, 20, -17, 20, 32, 41, 58, 25, 30, 0, -20, 6, 9, 49, 47, 35, 19, 9,
     3, 22, 24, 45, 57, 40, 57, 36, -18, 28, 19, 47, 31, 34, 39, 18, -16, -27, 15, 6, 9, 17, 10,
     5, -22, -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43, -5, -32, -20, -41),
    (-74, -35, -18, -18, -11, 15, 4, -17, -12, 17, 14, 17, 17, 38, 23, 11, 10, 17, 23, 15, 20, 45,
     44, 13, -8, 22, 24, 27, 26, 33, 26, 3, -14, -4, 11, 17, 13, 17, 4, -12, -22, -6, 1, -2, 4, 4,
     -4, -17, -28, -20, -16, -8, 1, -2, -2, -11, -53, -34, -21, -11, -28, -14, -24, -43),
)
# fmt: on

PST_MG = np.zeros((12, 64), dtype=np.int64)
PST_EG = np.zeros((12, 64), dtype=np.int64)
PHASE_INC = np.zeros(12, dtype=np.int64)
for _pt in range(6):
    for _sq in range(64):
        # PeSTO rows start at rank 8, so a white piece on square sq reads row (sq ^ 56).
        PST_MG[_pt, _sq] = _PIECE_MG[_pt] + _PESTO_MG[_pt][_sq ^ 56]
        PST_EG[_pt, _sq] = _PIECE_EG[_pt] + _PESTO_EG[_pt][_sq ^ 56]
        PST_MG[_pt + 6, _sq] = -(_PIECE_MG[_pt] + _PESTO_MG[_pt][_sq])
        PST_EG[_pt + 6, _sq] = -(_PIECE_EG[_pt] + _PESTO_EG[_pt][_sq])
    PHASE_INC[_pt] = _PHASE[_pt]
    PHASE_INC[_pt + 6] = _PHASE[_pt]

# ---------------------------------------------------------------------------
# Bit utilities
# ---------------------------------------------------------------------------


@njit("int64(int64)", cache=False, nogil=True)
def lsb(x: int) -> int:
    return int(DEBRUIJN_INDEX[(((x & -x) * DEBRUIJN) >> 58) & 63])


@njit("int64(int64)", cache=False, nogil=True)
def msb(x: int) -> int:
    if x < 0:
        return 63
    x |= x >> 1
    x |= x >> 2
    x |= x >> 4
    x |= x >> 8
    x |= x >> 16
    x |= x >> 32
    return int(DEBRUIJN_INDEX[(((x - (x >> 1)) * DEBRUIJN) >> 58) & 63])


@njit("int64(int64)", cache=False, nogil=True)
def popcount(x: int) -> int:
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return ((x * 0x0101010101010101) >> 56) & 127


@njit("int64(int64)", cache=False, nogil=True)
def bit(sq: int) -> int:
    return int(np.int64(1) << np.int64(sq))


@njit("int64(int64, int64, int64)", cache=False, nogil=True)
def ray_attacks(sq: int, occ: int, d: int) -> int:
    ray = int(RAYS[d, sq])
    blockers = ray & occ
    if blockers == 0:
        return ray
    first = lsb(blockers) if d < 4 else msb(blockers)
    return int(ray & ~RAYS[d, first])


@njit("int64(int64, int64)", cache=False, nogil=True)
def rook_attacks(sq: int, occ: int) -> int:
    return (
        ray_attacks(sq, occ, 0)
        | ray_attacks(sq, occ, 2)
        | ray_attacks(sq, occ, 4)
        | ray_attacks(sq, occ, 6)
    )


@njit("int64(int64, int64)", cache=False, nogil=True)
def bishop_attacks(sq: int, occ: int) -> int:
    return (
        ray_attacks(sq, occ, 1)
        | ray_attacks(sq, occ, 3)
        | ray_attacks(sq, occ, 5)
        | ray_attacks(sq, occ, 7)
    )


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------


@njit("boolean(int64[:, ::1], int64, int64, int64)", cache=False, nogil=True)
def attacked(pos: np.ndarray, ply: int, sq: int, by: int) -> bool:
    """Is square sq attacked by side `by`?"""
    base = 6 * by
    if PAWN_ATT[1 - by, sq] & pos[ply, base + 0]:
        return True
    if KNIGHT_ATT[sq] & pos[ply, base + 1]:
        return True
    if KING_ATT[sq] & pos[ply, base + 5]:
        return True
    occ = pos[ply, P_OCC]
    if bishop_attacks(sq, occ) & (pos[ply, base + 2] | pos[ply, base + 4]):
        return True
    return bool(rook_attacks(sq, occ) & (pos[ply, base + 3] | pos[ply, base + 4]))


@njit("boolean(int64[:, ::1], int64)", cache=False, nogil=True)
def in_check(pos: np.ndarray, ply: int) -> bool:
    side = pos[ply, P_SIDE]
    king_sq = lsb(pos[ply, 6 * side + 5])
    return attacked(pos, ply, king_sq, 1 - side)


@njit("boolean(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def gives_check(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> bool:
    """Fast test whether move at pos[ply] gives check to the enemy king."""
    side = pos[ply, P_SIDE]
    them = 1 - side
    enemy_king_sq = lsb(pos[ply, 6 * them + 5])
    frm = move & 63
    to = (move >> 6) & 63
    flag = (move >> 15) & 7
    promo = (move >> 12) & 7
    piece = mb[ply, frm]
    pt = piece - 6 * side

    check_pt = promo if promo != 0 else pt
    occ = (pos[ply, P_OCC] ^ bit(frm)) | bit(to)
    if flag == FLAG_EP:
        cap_sq = to - 8 if side == WHITE else to + 8
        occ ^= bit(cap_sq)
    elif flag == FLAG_CASTLE:
        if to == 6:  # White O-O: rook 7 -> 5
            occ = (occ ^ bit(7)) | bit(5)
            if rook_attacks(5, occ) & bit(enemy_king_sq):
                return True
        elif to == 2:  # White O-O-O: rook 0 -> 3
            occ = (occ ^ bit(0)) | bit(3)
            if rook_attacks(3, occ) & bit(enemy_king_sq):
                return True
        elif to == 62:  # Black O-O: rook 63 -> 61
            occ = (occ ^ bit(63)) | bit(61)
            if rook_attacks(61, occ) & bit(enemy_king_sq):
                return True
        elif to == 58:  # Black O-O-O: rook 56 -> 59
            occ = (occ ^ bit(56)) | bit(59)
            if rook_attacks(59, occ) & bit(enemy_king_sq):
                return True

    # 1. Direct check from destination
    if check_pt == 0:
        if PAWN_ATT[side, to] & bit(enemy_king_sq):
            return True
    elif check_pt == 1:
        if KNIGHT_ATT[to] & bit(enemy_king_sq):
            return True
    elif check_pt == 2:
        if bishop_attacks(to, occ) & bit(enemy_king_sq):
            return True
    elif check_pt == 3:
        if rook_attacks(to, occ) & bit(enemy_king_sq):
            return True
    elif check_pt == 4 and ((bishop_attacks(to, occ) | rook_attacks(to, occ)) & bit(enemy_king_sq)):
        return True

    # 2. Discovered check: did moving frm open a line to enemy_king_sq?
    base = 6 * side
    diag_sliders = (pos[ply, base + 2] | pos[ply, base + 4]) & ~bit(frm)
    if diag_sliders and (bishop_attacks(enemy_king_sq, occ) & diag_sliders):
        return True

    orth_sliders = (pos[ply, base + 3] | pos[ply, base + 4]) & ~bit(frm)
    return bool(orth_sliders and (rook_attacks(enemy_king_sq, occ) & orth_sliders))


@njit("int64(int64, int64, int64, int64)", cache=False, nogil=True)
def encode(frm: int, to: int, promo: int, flag: int) -> int:
    return frm | (to << 6) | (promo << 12) | (flag << 15)


@njit("int64(int64[:, ::1], int8[:, ::1], int64, int32[:, ::1], boolean)", cache=False, nogil=True)
def gen_moves(
    pos: np.ndarray, mb: np.ndarray, ply: int, moves: np.ndarray, captures_only: bool
) -> int:
    """Pseudo-legal move generation into moves[ply]. Returns the count."""
    side = pos[ply, P_SIDE]
    them = 1 - side
    base = 6 * side
    own = pos[ply, P_OCC_W + side]
    enemy = pos[ply, P_OCC_W + them]
    occ = pos[ply, P_OCC]
    empty = ~occ
    n = 0
    row = moves[ply]

    # Pawns
    pawns = pos[ply, base]
    if side == WHITE:
        single = ((pawns << 8) & empty) & BB_ALL
        promo_rank = RANK_8
        double_targets = ((single & (RANK_2 << 8)) << 8) & empty
        left = ((pawns & NOT_FILE_A) << 7) & enemy
        right = ((pawns & NOT_FILE_H) << 9) & enemy
        d_single, d_double, d_left, d_right = 8, 16, 7, 9
    else:
        single = ((pawns >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        promo_rank = RANK_1
        double_targets = (((single & (RANK_7 >> 8)) >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        left = (((pawns & NOT_FILE_A) >> 9) & 0x007FFFFFFFFFFFFF) & enemy
        right = (((pawns & NOT_FILE_H) >> 7) & 0x01FFFFFFFFFFFFFF) & enemy
        d_single, d_double, d_left, d_right = -8, -16, -9, -7
    if not captures_only:
        b = single & ~promo_rank
        while b:
            to = lsb(b)
            b &= b - 1
            row[n] = encode(to - d_single, to, 0, FLAG_NORMAL)
            n += 1
        b = double_targets
        while b:
            to = lsb(b)
            b &= b - 1
            row[n] = encode(to - d_double, to, 0, FLAG_DOUBLE)
            n += 1
    b = single & promo_rank
    while b:
        to = lsb(b)
        b &= b - 1
        for promo in (4, 3, 2, 1):
            row[n] = encode(to - d_single, to, promo, FLAG_NORMAL)
            n += 1
    for caps, d in ((left, d_left), (right, d_right)):
        b = caps & ~promo_rank
        while b:
            to = lsb(b)
            b &= b - 1
            row[n] = encode(to - d, to, 0, FLAG_CAPTURE)
            n += 1
        b = caps & promo_rank
        while b:
            to = lsb(b)
            b &= b - 1
            for promo in (4, 3, 2, 1):
                row[n] = encode(to - d, to, promo, FLAG_CAPTURE)
                n += 1
    ep = pos[ply, P_EP]
    if ep >= 0:
        attackers = PAWN_ATT[them, ep] & pawns
        while attackers:
            frm = lsb(attackers)
            attackers &= attackers - 1
            row[n] = encode(frm, ep, 0, FLAG_EP)
            n += 1

    targets = enemy if captures_only else ~own

    # Knights
    b = pos[ply, base + 1]
    while b:
        frm = lsb(b)
        b &= b - 1
        t = KNIGHT_ATT[frm] & targets
        while t:
            to = lsb(t)
            t &= t - 1
            row[n] = encode(frm, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
            n += 1
    # Bishops and queens (diagonals)
    b = pos[ply, base + 2] | pos[ply, base + 4]
    while b:
        frm = lsb(b)
        b &= b - 1
        t = bishop_attacks(frm, occ) & targets
        while t:
            to = lsb(t)
            t &= t - 1
            row[n] = encode(frm, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
            n += 1
    # Rooks and queens (lines)
    b = pos[ply, base + 3] | pos[ply, base + 4]
    while b:
        frm = lsb(b)
        b &= b - 1
        t = rook_attacks(frm, occ) & targets
        while t:
            to = lsb(t)
            t &= t - 1
            row[n] = encode(frm, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
            n += 1
    # King
    king_sq = lsb(pos[ply, base + 5])
    t = KING_ATT[king_sq] & targets
    while t:
        to = lsb(t)
        t &= t - 1
        row[n] = encode(king_sq, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
        n += 1
    if not captures_only:
        rights = pos[ply, P_CASTLE]
        if side == WHITE:
            if (
                rights & 1
                and (occ & 0x60) == 0
                and not attacked(pos, ply, 4, BLACK)
                and not attacked(pos, ply, 5, BLACK)
            ):
                row[n] = encode(4, 6, 0, FLAG_CASTLE)
                n += 1
            if (
                rights & 2
                and (occ & 0x0E) == 0
                and not attacked(pos, ply, 4, BLACK)
                and not attacked(pos, ply, 3, BLACK)
            ):
                row[n] = encode(4, 2, 0, FLAG_CASTLE)
                n += 1
        else:
            if (
                rights & 4
                and (occ & (0x60 << 56)) == 0
                and not attacked(pos, ply, 60, WHITE)
                and not attacked(pos, ply, 61, WHITE)
            ):
                row[n] = encode(60, 62, 0, FLAG_CASTLE)
                n += 1
            if (
                rights & 8
                and (occ & (0x0E << 56)) == 0
                and not attacked(pos, ply, 60, WHITE)
                and not attacked(pos, ply, 59, WHITE)
            ):
                row[n] = encode(60, 58, 0, FLAG_CASTLE)
                n += 1
    return n


@njit("int64(int64[:, ::1], int8[:, ::1], int64, int32[:, ::1], int64)", cache=False, nogil=True)
def gen_quiets(
    pos: np.ndarray, mb: np.ndarray, ply: int, moves: np.ndarray, start_idx: int
) -> int:
    """Generate quiet (non-capture, non-promotion) moves starting at index `start_idx`."""
    side = pos[ply, P_SIDE]
    base = 6 * side
    occ = pos[ply, P_OCC]
    empty = ~occ
    n = start_idx
    row = moves[ply]

    # Pawns (non-promotions, single & double)
    pawns = pos[ply, base]
    if side == WHITE:
        single = ((pawns << 8) & empty) & BB_ALL
        promo_rank = RANK_8
        double_targets = ((single & (RANK_2 << 8)) << 8) & empty
        d_single, d_double = 8, 16
    else:
        single = ((pawns >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        promo_rank = RANK_1
        double_targets = (((single & (RANK_7 >> 8)) >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        d_single, d_double = -8, -16

    b = single & ~promo_rank
    while b:
        to = lsb(b)
        b &= b - 1
        row[n] = encode(to - d_single, to, 0, FLAG_NORMAL)
        n += 1
    b = double_targets
    while b:
        to = lsb(b)
        b &= b - 1
        row[n] = encode(to - d_double, to, 0, FLAG_DOUBLE)
        n += 1

    targets = empty

    # Knights
    b = pos[ply, base + 1]
    while b:
        frm = lsb(b)
        b &= b - 1
        t = KNIGHT_ATT[frm] & targets
        while t:
            to = lsb(t)
            t &= t - 1
            row[n] = encode(frm, to, 0, FLAG_NORMAL)
            n += 1

    # Bishops and queens (diagonals)
    b = pos[ply, base + 2] | pos[ply, base + 4]
    while b:
        frm = lsb(b)
        b &= b - 1
        t = bishop_attacks(frm, occ) & targets
        while t:
            to = lsb(t)
            t &= t - 1
            row[n] = encode(frm, to, 0, FLAG_NORMAL)
            n += 1

    # Rooks and queens (lines)
    b = pos[ply, base + 3] | pos[ply, base + 4]
    while b:
        frm = lsb(b)
        b &= b - 1
        t = rook_attacks(frm, occ) & targets
        while t:
            to = lsb(t)
            t &= t - 1
            row[n] = encode(frm, to, 0, FLAG_NORMAL)
            n += 1

    # King
    king_sq = lsb(pos[ply, base + 5])
    t = KING_ATT[king_sq] & targets
    while t:
        to = lsb(t)
        t &= t - 1
        row[n] = encode(king_sq, to, 0, FLAG_NORMAL)
        n += 1

    # Castling
    rights = pos[ply, P_CASTLE]
    if side == WHITE:
        if (
            rights & 1
            and (occ & 0x60) == 0
            and not attacked(pos, ply, 4, BLACK)
            and not attacked(pos, ply, 5, BLACK)
        ):
            row[n] = encode(4, 6, 0, FLAG_CASTLE)
            n += 1
        if (
            rights & 2
            and (occ & 0x0E) == 0
            and not attacked(pos, ply, 4, BLACK)
            and not attacked(pos, ply, 3, BLACK)
        ):
            row[n] = encode(4, 2, 0, FLAG_CASTLE)
            n += 1
    else:
        if (
            rights & 4
            and (occ & (0x60 << 56)) == 0
            and not attacked(pos, ply, 60, WHITE)
            and not attacked(pos, ply, 61, WHITE)
        ):
            row[n] = encode(60, 62, 0, FLAG_CASTLE)
            n += 1
        if (
            rights & 8
            and (occ & (0x0E << 56)) == 0
            and not attacked(pos, ply, 60, WHITE)
            and not attacked(pos, ply, 59, WHITE)
        ):
            row[n] = encode(60, 58, 0, FLAG_CASTLE)
            n += 1

    return n


@njit("boolean(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def is_pseudo_legal(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> bool:
    """Verify if a move is pseudo-legal in the current position."""
    if move == 0:
        return False
    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    flag = (move >> 15) & 7
    if flag > 4 or promo > 4:
        return False

    side = pos[ply, P_SIDE]
    piece = mb[ply, frm]

    if piece == EMPTY or (piece // 6) != side:
        return False

    dest_piece = mb[ply, to]
    is_cap = dest_piece != EMPTY
    if is_cap and (dest_piece // 6) == side:
        return False

    occ = pos[ply, P_OCC]
    base = 6 * side
    pt = piece - base

    if pt == 0:  # Pawn
        if side == WHITE:
            d_single = 8
            d_double = 16
            promo_rank = 7
        else:
            d_single = -8
            d_double = -16
            promo_rank = 0

        to_rank = to >> 3
        is_promo = to_rank == promo_rank
        if is_promo != (promo != 0):
            return False

        if flag == FLAG_EP:
            return (
                to == pos[ply, P_EP]
                and dest_piece == EMPTY
                and (
                    frm + (7 if side == WHITE else -9) == to
                    or frm + (9 if side == WHITE else -7) == to
                )
            )

        if flag == FLAG_CAPTURE:
            if dest_piece == EMPTY or (dest_piece // 6) == side:
                return False
            att = PAWN_ATT[side, frm]
            return bool(bit(to) & att)

        if dest_piece != EMPTY:
            return False
        if flag == FLAG_NORMAL:
            return to == frm + d_single
        elif flag == FLAG_DOUBLE:
            start_rank = 1 if side == WHITE else 6
            if (frm >> 3) != start_rank:
                return False
            if to != frm + d_double:
                return False
            mid_sq = (frm + to) >> 1
            return bool(mb[ply, mid_sq] == EMPTY)

        return False

    if pt == 1:  # Knight
        if promo != 0 or flag != (FLAG_CAPTURE if is_cap else FLAG_NORMAL):
            return False
        if not (bit(to) & KNIGHT_ATT[frm]):
            return False
    elif pt == 2:  # Bishop
        if promo != 0 or flag != (FLAG_CAPTURE if is_cap else FLAG_NORMAL):
            return False
        if not (bit(to) & bishop_attacks(frm, occ)):
            return False
    elif pt == 3:  # Rook
        if promo != 0 or flag != (FLAG_CAPTURE if is_cap else FLAG_NORMAL):
            return False
        if not (bit(to) & rook_attacks(frm, occ)):
            return False
    elif pt == 4:  # Queen
        if promo != 0 or flag != (FLAG_CAPTURE if is_cap else FLAG_NORMAL):
            return False
        att = bishop_attacks(frm, occ) | rook_attacks(frm, occ)
        if not (bit(to) & att):
            return False
    elif pt == 5:  # King
        if promo != 0:
            return False
        if flag == FLAG_CASTLE:
            if is_cap:
                return False
            rights = pos[ply, P_CASTLE]
            if side == WHITE:
                if to == 6 and frm == 4:
                    return bool(
                        rights & 1
                        and (occ & 0x60) == 0
                        and not attacked(pos, ply, 4, BLACK)
                        and not attacked(pos, ply, 5, BLACK)
                    )
                elif to == 2 and frm == 4:
                    return bool(
                        rights & 2
                        and (occ & 0x0E) == 0
                        and not attacked(pos, ply, 4, BLACK)
                        and not attacked(pos, ply, 3, BLACK)
                    )
                return False
            else:
                if to == 62 and frm == 60:
                    return bool(
                        rights & 4
                        and (occ & (0x60 << 56)) == 0
                        and not attacked(pos, ply, 60, WHITE)
                        and not attacked(pos, ply, 61, WHITE)
                    )
                elif to == 58 and frm == 60:
                    return bool(
                        rights & 8
                        and (occ & (0x0E << 56)) == 0
                        and not attacked(pos, ply, 60, WHITE)
                        and not attacked(pos, ply, 59, WHITE)
                    )
                return False
        else:
            if flag != (FLAG_CAPTURE if is_cap else FLAG_NORMAL):
                return False
            if not (bit(to) & KING_ATT[frm]):
                return False
    else:
        return False

    return True


@njit("boolean(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def make_move_no_acc(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> bool:
    """Copy-make: write the position after `move` into row ply+1. Returns legality."""
    nxt = ply + 1
    for i in range(P_WIDTH):
        pos[nxt, i] = pos[ply, i]
    for i in range(64):
        mb[nxt, i] = mb[ply, i]

    side = pos[ply, P_SIDE]
    them = 1 - side
    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    flag = (move >> 15) & 7
    piece = mb[ply, frm]
    captured = mb[ply, to]
    key = pos[nxt, P_KEY]
    mg = pos[nxt, P_MG]
    eg = pos[nxt, P_EG]
    phase = pos[nxt, P_PHASE]
    from_bit = bit(frm)
    to_bit = bit(to)

    # Clear the old en passant square from the key.
    old_ep = pos[ply, P_EP]
    if old_ep >= 0:
        key ^= ZOB_EP[old_ep & 7]
    pos[nxt, P_EP] = -1
    pos[nxt, P_HALFMOVE] = pos[ply, P_HALFMOVE] + 1

    # Remove the captured piece.
    if flag == FLAG_EP:
        cap_sq = to - 8 if side == WHITE else to + 8
        cap_piece = 6 * them
        pos[nxt, cap_piece] ^= bit(cap_sq)
        pos[nxt, P_OCC_W + them] ^= bit(cap_sq)
        mb[nxt, cap_sq] = EMPTY
        key ^= ZOB_PIECE[cap_piece, cap_sq]
        mg -= PST_MG[cap_piece, cap_sq]
        eg -= PST_EG[cap_piece, cap_sq]
        pos[nxt, P_HALFMOVE] = 0
    elif captured != EMPTY:
        pos[nxt, captured] ^= to_bit
        pos[nxt, P_OCC_W + them] ^= to_bit
        key ^= ZOB_PIECE[captured, to]
        mg -= PST_MG[captured, to]
        eg -= PST_EG[captured, to]
        phase -= PHASE_INC[captured]
        pos[nxt, P_HALFMOVE] = 0

    # Move the piece.
    pos[nxt, piece] ^= from_bit
    pos[nxt, P_OCC_W + side] ^= from_bit | to_bit
    mb[nxt, frm] = EMPTY
    key ^= ZOB_PIECE[piece, frm]
    mg -= PST_MG[piece, frm]
    eg -= PST_EG[piece, frm]
    if promo:
        new_piece = 6 * side + promo
        pos[nxt, new_piece] ^= to_bit
        mb[nxt, to] = new_piece
        key ^= ZOB_PIECE[new_piece, to]
        mg += PST_MG[new_piece, to]
        eg += PST_EG[new_piece, to]
        phase += PHASE_INC[new_piece]
    else:
        pos[nxt, piece] ^= to_bit
        mb[nxt, to] = piece
        key ^= ZOB_PIECE[piece, to]
        mg += PST_MG[piece, to]
        eg += PST_EG[piece, to]

    if piece == 6 * side:  # pawn
        pos[nxt, P_HALFMOVE] = 0
        if flag == FLAG_DOUBLE:
            ep_sq = (frm + to) >> 1
            # Only record it when an enemy pawn could actually capture.
            if PAWN_ATT[side, ep_sq] & pos[nxt, 6 * them]:
                pos[nxt, P_EP] = ep_sq
                key ^= ZOB_EP[ep_sq & 7]
    elif flag == FLAG_CASTLE:
        if to == 6:
            r_from, r_to = 7, 5
        elif to == 2:
            r_from, r_to = 0, 3
        elif to == 62:
            r_from, r_to = 63, 61
        else:
            r_from, r_to = 56, 59
        rook = 6 * side + 3
        rb = bit(r_from) | bit(r_to)
        pos[nxt, rook] ^= rb
        pos[nxt, P_OCC_W + side] ^= rb
        mb[nxt, r_from] = EMPTY
        mb[nxt, r_to] = rook
        key ^= ZOB_PIECE[rook, r_from] ^ ZOB_PIECE[rook, r_to]
        mg += PST_MG[rook, r_to] - PST_MG[rook, r_from]
        eg += PST_EG[rook, r_to] - PST_EG[rook, r_from]

    # Castling rights.
    old_rights = pos[ply, P_CASTLE]
    new_rights = old_rights & CASTLE_RIGHTS_MASK[frm] & CASTLE_RIGHTS_MASK[to]
    if new_rights != old_rights:
        key ^= ZOB_CASTLE[old_rights] ^ ZOB_CASTLE[new_rights]
    pos[nxt, P_CASTLE] = new_rights

    pos[nxt, P_OCC] = pos[nxt, P_OCC_W] | pos[nxt, P_OCC_B]
    pos[nxt, P_SIDE] = them
    pos[nxt, P_KEY] = key ^ ZOB_SIDE
    pos[nxt, P_MG] = mg
    pos[nxt, P_EG] = eg
    pos[nxt, P_PHASE] = phase

    # Legality: our king must not be attacked after the move.
    king_sq = lsb(pos[nxt, 6 * side + 5])
    return not attacked(pos, nxt, king_sq, them)


@njit(
    "boolean(int64[:, ::1], int8[:, ::1], int64, int64, int16[:, :, ::1])",
    cache=False,
    nogil=True,
)
def make_move(pos: np.ndarray, mb: np.ndarray, ply: int, move: int, acc: np.ndarray) -> bool:
    if not make_move_no_acc(pos, mb, ply, move):
        return False
    update_accumulator(pos, mb, ply, move, acc, FT_WEIGHTS, FT_BIASES)
    return True


@njit("void(int64[:, ::1], int8[:, ::1], int64, int16[:, :, ::1])", cache=False, nogil=True)
def make_null(pos: np.ndarray, mb: np.ndarray, ply: int, acc: np.ndarray) -> None:
    nxt = ply + 1
    for i in range(P_WIDTH):
        pos[nxt, i] = pos[ply, i]
    for i in range(64):
        mb[nxt, i] = mb[ply, i]
    for i in range(acc.shape[2]):
        acc[nxt, 0, i] = acc[ply, 0, i]
        acc[nxt, 1, i] = acc[ply, 1, i]
    key = pos[ply, P_KEY] ^ ZOB_SIDE
    old_ep = pos[ply, P_EP]
    if old_ep >= 0:
        key ^= ZOB_EP[old_ep & 7]
    pos[nxt, P_EP] = -1
    pos[nxt, P_SIDE] = 1 - pos[ply, P_SIDE]
    pos[nxt, P_KEY] = key
    pos[nxt, P_HALFMOVE] = pos[ply, P_HALFMOVE] + 1


@njit(cache=False, nogil=True)
def perft(pos: np.ndarray, mb: np.ndarray, moves: np.ndarray, ply: int, depth: int) -> int:
    n = gen_moves(pos, mb, ply, moves, False)
    if depth == 1:
        count = 0
        for i in range(n):
            if make_move_no_acc(pos, mb, ply, moves[ply, i]):
                count += 1
        return count
    total = 0
    for i in range(n):
        if make_move_no_acc(pos, mb, ply, moves[ply, i]):
            total += perft(pos, mb, moves, ply + 1, depth - 1)
    return total


# ---------------------------------------------------------------------------
# Python-side setup
# ---------------------------------------------------------------------------


def new_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.zeros((MAX_PLY + 2, P_WIDTH), dtype=np.int64)
    mb = np.full((MAX_PLY + 2, 64), EMPTY, dtype=np.int8)
    moves = np.zeros((MAX_PLY + 2, MAX_MOVES), dtype=np.int32)
    return pos, mb, moves


def set_fen(pos: np.ndarray, mb: np.ndarray, fen: str, acc: np.ndarray | None = None) -> None:
    """Load a FEN into row 0 of the position arrays."""
    parts = fen.split()
    placement, side = parts[0], parts[1]
    castling = parts[2] if len(parts) > 2 else "-"
    ep = parts[3] if len(parts) > 3 else "-"
    halfmove = int(parts[4]) if len(parts) > 4 else 0
    pos[0, :] = 0
    pos[0, P_EP] = -1
    mb[0, :] = EMPTY
    codes = {
        "P": WP,
        "N": WN,
        "B": WB,
        "R": WR,
        "Q": WQ,
        "K": WK,
        "p": BP,
        "n": BN,
        "b": BB,
        "r": BR,
        "q": BQ,
        "k": BK,
    }
    key = 0
    mg = eg = phase = 0
    for rank_idx, row in enumerate(placement.split("/")):
        r = 7 - rank_idx
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
                continue
            sq = r * 8 + f
            piece = codes[ch]
            pos[0, piece] |= i64(1 << sq)
            mb[0, sq] = piece
            key ^= int(ZOB_PIECE[piece, sq])
            mg += int(PST_MG[piece, sq])
            eg += int(PST_EG[piece, sq])
            phase += int(PHASE_INC[piece])
            f += 1
    pos[0, P_OCC_W] = i64(int(np.bitwise_or.reduce(pos[0, 0:6])))
    pos[0, P_OCC_B] = i64(int(np.bitwise_or.reduce(pos[0, 6:12])))
    pos[0, P_OCC] = pos[0, P_OCC_W] | pos[0, P_OCC_B]
    pos[0, P_SIDE] = WHITE if side == "w" else BLACK
    rights = 0
    if "K" in castling:
        rights |= 1
    if "Q" in castling:
        rights |= 2
    if "k" in castling:
        rights |= 4
    if "q" in castling:
        rights |= 8
    pos[0, P_CASTLE] = rights
    key ^= int(ZOB_CASTLE[rights])
    if ep != "-":
        ep_sq = (int(ep[1]) - 1) * 8 + (ord(ep[0]) - 97)
        # Keep the same "only if capturable" rule as make_move so keys agree.
        them = BLACK if side == "w" else WHITE
        if int(PAWN_ATT[them, ep_sq]) & int(pos[0, 6 * (1 - them)]):
            pos[0, P_EP] = ep_sq
            key ^= int(ZOB_EP[ep_sq & 7])
    if side == "b":
        key ^= int(ZOB_SIDE)
    pos[0, P_HALFMOVE] = halfmove
    pos[0, P_KEY] = i64(key)
    pos[0, P_MG] = mg
    pos[0, P_EG] = eg
    pos[0, P_PHASE] = phase
    if acc is not None:
        refresh_accumulator(pos, 0, WHITE, acc, FT_WEIGHTS, FT_BIASES)
        refresh_accumulator(pos, 0, BLACK, acc, FT_WEIGHTS, FT_BIASES)


def move_to_uci(move: int) -> str:
    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    s = chr(97 + (frm & 7)) + str((frm >> 3) + 1) + chr(97 + (to & 7)) + str((to >> 3) + 1)
    if promo:
        s += "nbrq"[promo - 1]
    return s


def encode_uci(pos: np.ndarray, mb: np.ndarray, uci: str) -> int:
    """Find the engine's encoding of a UCI move in the root position (0 if absent)."""
    frm = (int(uci[1]) - 1) * 8 + (ord(uci[0]) - 97)
    to = (int(uci[3]) - 1) * 8 + (ord(uci[2]) - 97)
    promo = "nbrq".index(uci[4]) + 1 if len(uci) > 4 else 0
    scratch = np.zeros((2, MAX_MOVES), dtype=np.int32)
    n = gen_moves(pos, mb, 0, scratch, False)
    for i in range(n):
        m = int(scratch[0, i])
        if (m & 63) == frm and ((m >> 6) & 63) == to and ((m >> 12) & 7) == promo:
            return m
    return 0
