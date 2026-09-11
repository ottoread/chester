"""Numba bitboard core for the v2 engine: tables, attacks, move generation, make-move, perft.

Everything here is stage one of the numba engine and is verified with perft against
python-chess before any search is built on top of it. Squares are a1=0 .. h8=63.
Bitboards are int64; masks with bit 63 set are stored as negative numbers, and every
right shift that could see bit 63 is masked so it behaves as a logical shift.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from nnue import FT_BIASES, FT_WEIGHTS, refresh_accumulator, update_accumulator

# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

#piece codes: white pawn..king are 0..5, black pawn..king are 6..11, and 12 means an empty square
WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK, EMPTY = range(13)
#the side to move: white is 0, black is 1
WHITE, BLACK = 0, 1

#the position lives in one array with a row per ply, so making a move just writes the next row down
#and taking it back is free - these are the column numbers inside a row
P_BB = 0  # 12 piece bitboards at columns 0..11
P_OCC_W = 12
P_OCC_B = 13
P_OCC = 14
P_SIDE = 15
P_CASTLE = 16  # bits: 1 = white O-O, 2 = white O-O-O, 4 = black O-O, 8 = black O-O-O
P_EP = 17  # en passant target square or -1
P_HALFMOVE = 18
P_KEY = 19
P_MG = 20
P_EG = 21
P_PHASE = 22
P_WIDTH = 24

#every move is packed into one integer: the from-square in the low 6 bits, the to-square next,
#then the promotion piece, then a flag saying what kind of move it is
FLAG_NORMAL = 0
FLAG_CAPTURE = 1
FLAG_DOUBLE = 2
FLAG_EP = 3
FLAG_CASTLE = 4
MAX_MOVES = 256
MAX_PLY = 128


#fold a normal python int down to the signed 64-bit pattern numba expects, wrapping the top bit round
def i64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


#handy bitboards: one full board, single files, and single ranks, used to mask moves to the edges
BB_ALL = i64(0xFFFFFFFFFFFFFFFF)
FILE_A = i64(0x0101010101010101)
FILE_B = i64(FILE_A << 1)
FILE_G = i64(FILE_A << 6)
FILE_H = i64(FILE_A << 7)
NOT_FILE_A = i64(~0x0101010101010101)
NOT_FILE_H = i64(~(0x0101010101010101 << 7))
RANK_1 = i64(0xFF)
RANK_2 = i64(0xFF << 8)
RANK_4 = i64(0xFF << 24)
RANK_5 = i64(0xFF << 32)
RANK_7 = i64(0xFF << 48)
RANK_8 = i64(0xFF << 56)

# ---------------------------------------------------------------------------
# Attack tables (built in Python at import, frozen into the jitted code)
# ---------------------------------------------------------------------------


#work out, once at startup, every square a knight/king/pawn attacks from each of the 64 squares,
#plus the sliding rays in all 8 directions - the search then just reads these instead of recomputing
def _build_tables() -> tuple[np.ndarray, ...]:
    knight = np.zeros(64, dtype=np.int64)
    king = np.zeros(64, dtype=np.int64)
    pawn = np.zeros((2, 64), dtype=np.int64)  # squares attacked by a pawn of colour c on sq
    rays = np.zeros((8, 64), dtype=np.int64)  # N, NE, E, NW (positive), S, SW, W, SE (negative)
    deltas = ((1, 0), (1, 1), (0, 1), (1, -1), (-1, 0), (-1, -1), (0, -1), (-1, 1))
    for sq in range(64):
        rank, file = divmod(sq, 8)
        #knight hops
        for d_rank, d_file in ((2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)):
            rr, ff = rank + d_rank, file + d_file
            if 0 <= rr < 8 and 0 <= ff < 8:
                knight[sq] |= i64(1 << (rr * 8 + ff))
        #king steps one square in any of the 8 directions
        for d_rank in (-1, 0, 1):
            for d_file in (-1, 0, 1):
                if d_rank or d_file:
                    rr, ff = rank + d_rank, file + d_file
                    if 0 <= rr < 8 and 0 <= ff < 8:
                        king[sq] |= i64(1 << (rr * 8 + ff))
        #the two diagonal squares a pawn of each colour attacks
        for d_file in (-1, 1):
            if 0 <= file + d_file < 8:
                if rank + 1 < 8:
                    pawn[WHITE, sq] |= i64(1 << ((rank + 1) * 8 + file + d_file))
                if rank - 1 >= 0:
                    pawn[BLACK, sq] |= i64(1 << ((rank - 1) * 8 + file + d_file))
        #sliding rays: walk outward in each direction until we run off the board
        for direction, (d_rank, d_file) in enumerate(deltas):
            rr, ff = rank + d_rank, file + d_file
            ray_mask = 0
            while 0 <= rr < 8 and 0 <= ff < 8:
                ray_mask |= 1 << (rr * 8 + ff)
                rr += d_rank
                ff += d_file
            rays[direction, sq] = i64(ray_mask)
    return knight, king, pawn, rays


KNIGHT_ATT, KING_ATT, PAWN_ATT, RAYS = _build_tables()

#zobrist hashing: one random number per (piece, square) and for castling/en-passant/side, xored
#together into a single key so we can recognise repeated positions in the transposition table
_rng = np.random.default_rng(20260904)
ZOB_PIECE = _rng.integers(-(2**63), 2**63 - 1, size=(12, 64), dtype=np.int64)
ZOB_CASTLE = _rng.integers(-(2**63), 2**63 - 1, size=16, dtype=np.int64)
ZOB_EP = _rng.integers(-(2**63), 2**63 - 1, size=8, dtype=np.int64)
ZOB_SIDE = np.int64(_rng.integers(-(2**63), 2**63 - 1, dtype=np.int64))

#de bruijn lookup: a bit-twiddling trick that turns "which single bit is set" into a 0..63 index fast
DEBRUIJN = i64(0x03F79D71B4CB0A89)
DEBRUIJN_INDEX = np.zeros(64, dtype=np.int64)
for _i in range(64):
    DEBRUIJN_INDEX[(i64((1 << _i) * 0x03F79D71B4CB0A89) >> 58) & 63] = _i

#when a king or rook moves off (or a rook gets captured on) one of these squares, the matching
#castling right is lost - anding this mask into the rights takes care of that automatically
CASTLE_RIGHTS_MASK = np.full(64, 15, dtype=np.int64)  # rights kept after a move touching sq
CASTLE_RIGHTS_MASK[0] = 15 & ~2  # a1 rook: lose white O-O-O
CASTLE_RIGHTS_MASK[7] = 15 & ~1  # h1 rook
CASTLE_RIGHTS_MASK[4] = 15 & ~3  # e1 king
CASTLE_RIGHTS_MASK[56] = 15 & ~8
CASTLE_RIGHTS_MASK[63] = 15 & ~4
CASTLE_RIGHTS_MASK[60] = 15 & ~12

#pesto piece-square tables: a well-known set of numbers giving each piece a bonus/penalty for the
#square it stands on, with separate middlegame and endgame values that get blended by the game phase.
#this keeps a running material+placement score so the search does not have to add it up from scratch.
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

#bake the tables above into per-piece arrays: white pieces add their score, black pieces subtract,
#and black reads the board mirrored top-to-bottom so both colours use the same numbers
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


#index (0..63) of the lowest set bit, i.e. the first occupied square in a bitboard
@njit("int64(int64)", cache=False, nogil=True)
def lsb(x: int) -> int:
    return int(DEBRUIJN_INDEX[(((x & -x) * DEBRUIJN) >> 58) & 63])


#index of the highest set bit - the last occupied square in a bitboard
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


#count how many bits are set, i.e. how many pieces sit in this bitboard
@njit("int64(int64)", cache=False, nogil=True)
def popcount(x: int) -> int:
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return ((x * 0x0101010101010101) >> 56) & 127


#a bitboard with only square sq set
@njit("int64(int64)", cache=False, nogil=True)
def bit(sq: int) -> int:
    return int(np.int64(1) << np.int64(sq))


#slide out from sq along one direction, stopping at the first blocker (which is itself attacked)
@njit("int64(int64, int64, int64)", cache=False, nogil=True)
def ray_attacks(sq: int, occ: int, direction: int) -> int:
    ray = int(RAYS[direction, sq])
    blockers = ray & occ
    if blockers == 0:
        return ray
    #directions 0..3 point up the board (nearest blocker is the lowest bit), 4..7 point down
    nearest = lsb(blockers) if direction < 4 else msb(blockers)
    return int(ray & ~RAYS[direction, nearest])


#everything a rook on sq attacks: the four straight rays combined
@njit("int64(int64, int64)", cache=False, nogil=True)
def rook_attacks(sq: int, occ: int) -> int:
    return (
        ray_attacks(sq, occ, 0)
        | ray_attacks(sq, occ, 2)
        | ray_attacks(sq, occ, 4)
        | ray_attacks(sq, occ, 6)
    )


#everything a bishop on sq attacks: the four diagonal rays combined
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


#is square sq attacked by side `by`? checks pawns, knights, king, then sliders along real rays.
#pos is the position array and ply picks which row (half-move) we are asking about
@njit("boolean(int64[:, ::1], int64, int64, int64)", cache=False, nogil=True)
def attacked(pos: np.ndarray, ply: int, sq: int, by: int) -> bool:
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


#is the side to move currently in check? find our king and ask if the enemy attacks its square
@njit("boolean(int64[:, ::1], int64)", cache=False, nogil=True)
def in_check(pos: np.ndarray, ply: int) -> bool:
    side = pos[ply, P_SIDE]
    king_sq = lsb(pos[ply, 6 * side + 5])
    return attacked(pos, ply, king_sq, 1 - side)


#would this move give check, without actually playing it? checks both a direct hit from the piece's
#landing square and a discovered check from a slider the piece was blocking. lets the search order
#and extend checking moves cheaply. mb is the mailbox: the piece code sitting on each of the 64 squares
@njit("boolean(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def gives_check(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> bool:
    side = pos[ply, P_SIDE]
    them = 1 - side
    enemy_king_sq = lsb(pos[ply, 6 * them + 5])
    frm = move & 63
    to = (move >> 6) & 63
    flag = (move >> 15) & 7
    promo = (move >> 12) & 7
    piece = mb[ply, frm]
    piece_type = piece - 6 * side

    #the piece that ends up on the to-square (a promotion becomes its new piece)
    check_piece_type = promo if promo != 0 else piece_type
    #the occupancy after the move: clear the from-square, set the to-square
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

    #1. direct check: does the piece on its new square attack the enemy king?
    if check_piece_type == 0:
        if PAWN_ATT[side, to] & bit(enemy_king_sq):
            return True
    elif check_piece_type == 1:
        if KNIGHT_ATT[to] & bit(enemy_king_sq):
            return True
    elif check_piece_type == 2:
        if bishop_attacks(to, occ) & bit(enemy_king_sq):
            return True
    elif check_piece_type == 3:
        if rook_attacks(to, occ) & bit(enemy_king_sq):
            return True
    elif check_piece_type == 4 and (
        (bishop_attacks(to, occ) | rook_attacks(to, occ)) & bit(enemy_king_sq)
    ):
        return True

    #2. discovered check: did vacating the from-square open one of our sliders onto the king?
    base = 6 * side
    diag_sliders = (pos[ply, base + 2] | pos[ply, base + 4]) & ~bit(frm)
    if diag_sliders and (bishop_attacks(enemy_king_sq, occ) & diag_sliders):
        return True

    orth_sliders = (pos[ply, base + 3] | pos[ply, base + 4]) & ~bit(frm)
    return bool(orth_sliders and (rook_attacks(enemy_king_sq, occ) & orth_sliders))


#pack a from-square, to-square, promotion piece and flag into the single move integer
@njit("int64(int64, int64, int64, int64)", cache=False, nogil=True)
def encode(frm: int, to: int, promo: int, flag: int) -> int:
    return frm | (to << 6) | (promo << 12) | (flag << 15)


#generate every pseudo-legal move for the side to move into moves[ply] and return how many there are.
#"pseudo-legal" means we skip the check that our own king is left in check - make_move does that later.
#with captures_only set (used in quiescence search) we only emit captures and promotions
@njit("int64(int64[:, ::1], int8[:, ::1], int64, int32[:, ::1], boolean)", cache=False, nogil=True)
def gen_moves(
    pos: np.ndarray, mb: np.ndarray, ply: int, moves: np.ndarray, captures_only: bool
) -> int:
    side = pos[ply, P_SIDE]
    them = 1 - side
    base = 6 * side
    own = pos[ply, P_OCC_W + side]
    enemy = pos[ply, P_OCC_W + them]
    occ = pos[ply, P_OCC]
    empty = ~occ
    count = 0  # how many moves written so far, also the next free slot
    row = moves[ply]  # the scratch row we write this ply's moves into

    #pawns: single/double pushes, diagonal captures, promotions and en passant. the delta_* values
    #are how far the pawn moved, so subtracting them from the landing square gives the from-square
    pawns = pos[ply, base]
    if side == WHITE:
        single = ((pawns << 8) & empty) & BB_ALL
        promo_rank = RANK_8
        double_targets = ((single & (RANK_2 << 8)) << 8) & empty
        left = ((pawns & NOT_FILE_A) << 7) & enemy
        right = ((pawns & NOT_FILE_H) << 9) & enemy
        delta_single, delta_double, delta_left, delta_right = 8, 16, 7, 9
    else:
        single = ((pawns >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        promo_rank = RANK_1
        double_targets = (((single & (RANK_7 >> 8)) >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        left = (((pawns & NOT_FILE_A) >> 9) & 0x007FFFFFFFFFFFFF) & enemy
        right = (((pawns & NOT_FILE_H) >> 7) & 0x01FFFFFFFFFFFFFF) & enemy
        delta_single, delta_double, delta_left, delta_right = -8, -16, -9, -7
    if not captures_only:
        #quiet pushes that do not reach the last rank
        remaining = single & ~promo_rank
        while remaining:
            to = lsb(remaining)
            remaining &= remaining - 1
            row[count] = encode(to - delta_single, to, 0, FLAG_NORMAL)
            count += 1
        remaining = double_targets
        while remaining:
            to = lsb(remaining)
            remaining &= remaining - 1
            row[count] = encode(to - delta_double, to, 0, FLAG_DOUBLE)
            count += 1
    #pushes that promote - emit queen, rook, bishop, knight
    remaining = single & promo_rank
    while remaining:
        to = lsb(remaining)
        remaining &= remaining - 1
        for promo in (4, 3, 2, 1):
            row[count] = encode(to - delta_single, to, promo, FLAG_NORMAL)
            count += 1
    #the two capture directions, each with plain and promoting variants
    for capture_bb, delta in ((left, delta_left), (right, delta_right)):
        remaining = capture_bb & ~promo_rank
        while remaining:
            to = lsb(remaining)
            remaining &= remaining - 1
            row[count] = encode(to - delta, to, 0, FLAG_CAPTURE)
            count += 1
        remaining = capture_bb & promo_rank
        while remaining:
            to = lsb(remaining)
            remaining &= remaining - 1
            for promo in (4, 3, 2, 1):
                row[count] = encode(to - delta, to, promo, FLAG_CAPTURE)
                count += 1
    #en passant: any of our pawns that attacks the recorded target square
    ep = pos[ply, P_EP]
    if ep >= 0:
        attackers = PAWN_ATT[them, ep] & pawns
        while attackers:
            frm = lsb(attackers)
            attackers &= attackers - 1
            row[count] = encode(frm, ep, 0, FLAG_EP)
            count += 1

    #for the piece loops below: in captures-only mode aim only at enemy squares, else any non-own square
    targets = enemy if captures_only else ~own

    #knights: for each knight, every target square it jumps to
    remaining = pos[ply, base + 1]
    while remaining:
        frm = lsb(remaining)
        remaining &= remaining - 1
        dests = KNIGHT_ATT[frm] & targets
        while dests:
            to = lsb(dests)
            dests &= dests - 1
            row[count] = encode(frm, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
            count += 1
    #bishops and queens share the diagonal moves
    remaining = pos[ply, base + 2] | pos[ply, base + 4]
    while remaining:
        frm = lsb(remaining)
        remaining &= remaining - 1
        dests = bishop_attacks(frm, occ) & targets
        while dests:
            to = lsb(dests)
            dests &= dests - 1
            row[count] = encode(frm, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
            count += 1
    #rooks and queens share the straight moves
    remaining = pos[ply, base + 3] | pos[ply, base + 4]
    while remaining:
        frm = lsb(remaining)
        remaining &= remaining - 1
        dests = rook_attacks(frm, occ) & targets
        while dests:
            to = lsb(dests)
            dests &= dests - 1
            row[count] = encode(frm, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
            count += 1
    #king steps
    king_sq = lsb(pos[ply, base + 5])
    dests = KING_ATT[king_sq] & targets
    while dests:
        to = lsb(dests)
        dests &= dests - 1
        row[count] = encode(king_sq, to, 0, FLAG_CAPTURE if mb[ply, to] != EMPTY else FLAG_NORMAL)
        count += 1
    #castling: only as a quiet move, and only when the squares are empty and not attacked
    if not captures_only:
        rights = pos[ply, P_CASTLE]
        if side == WHITE:
            if (
                rights & 1
                and (occ & 0x60) == 0
                and not attacked(pos, ply, 4, BLACK)
                and not attacked(pos, ply, 5, BLACK)
            ):
                row[count] = encode(4, 6, 0, FLAG_CASTLE)
                count += 1
            if (
                rights & 2
                and (occ & 0x0E) == 0
                and not attacked(pos, ply, 4, BLACK)
                and not attacked(pos, ply, 3, BLACK)
            ):
                row[count] = encode(4, 2, 0, FLAG_CASTLE)
                count += 1
        else:
            if (
                rights & 4
                and (occ & (0x60 << 56)) == 0
                and not attacked(pos, ply, 60, WHITE)
                and not attacked(pos, ply, 61, WHITE)
            ):
                row[count] = encode(60, 62, 0, FLAG_CASTLE)
                count += 1
            if (
                rights & 8
                and (occ & (0x0E << 56)) == 0
                and not attacked(pos, ply, 60, WHITE)
                and not attacked(pos, ply, 59, WHITE)
            ):
                row[count] = encode(60, 58, 0, FLAG_CASTLE)
                count += 1
    return count


#generate only the quiet moves (no captures, no promotions), appending after the captures already in
#the row. staged move generation calls this second so the search can try captures first and often
#never needs the quiets at all. start_idx is where the capture list left off; we return the new count
@njit("int64(int64[:, ::1], int8[:, ::1], int64, int32[:, ::1], int64)", cache=False, nogil=True)
def gen_quiets(
    pos: np.ndarray, mb: np.ndarray, ply: int, moves: np.ndarray, start_idx: int
) -> int:
    side = pos[ply, P_SIDE]
    base = 6 * side
    occ = pos[ply, P_OCC]
    empty = ~occ
    count = start_idx
    row = moves[ply]

    #pawn pushes that do not promote (promotions count as noisy moves and are made by gen_moves)
    pawns = pos[ply, base]
    if side == WHITE:
        single = ((pawns << 8) & empty) & BB_ALL
        promo_rank = RANK_8
        double_targets = ((single & (RANK_2 << 8)) << 8) & empty
        delta_single, delta_double = 8, 16
    else:
        single = ((pawns >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        promo_rank = RANK_1
        double_targets = (((single & (RANK_7 >> 8)) >> 8) & 0x00FFFFFFFFFFFFFF) & empty
        delta_single, delta_double = -8, -16

    remaining = single & ~promo_rank
    while remaining:
        to = lsb(remaining)
        remaining &= remaining - 1
        row[count] = encode(to - delta_single, to, 0, FLAG_NORMAL)
        count += 1
    remaining = double_targets
    while remaining:
        to = lsb(remaining)
        remaining &= remaining - 1
        row[count] = encode(to - delta_double, to, 0, FLAG_DOUBLE)
        count += 1

    #quiet piece moves only ever land on empty squares
    targets = empty

    #knights
    remaining = pos[ply, base + 1]
    while remaining:
        frm = lsb(remaining)
        remaining &= remaining - 1
        dests = KNIGHT_ATT[frm] & targets
        while dests:
            to = lsb(dests)
            dests &= dests - 1
            row[count] = encode(frm, to, 0, FLAG_NORMAL)
            count += 1

    #bishops and queens (diagonals)
    remaining = pos[ply, base + 2] | pos[ply, base + 4]
    while remaining:
        frm = lsb(remaining)
        remaining &= remaining - 1
        dests = bishop_attacks(frm, occ) & targets
        while dests:
            to = lsb(dests)
            dests &= dests - 1
            row[count] = encode(frm, to, 0, FLAG_NORMAL)
            count += 1

    #rooks and queens (lines)
    remaining = pos[ply, base + 3] | pos[ply, base + 4]
    while remaining:
        frm = lsb(remaining)
        remaining &= remaining - 1
        dests = rook_attacks(frm, occ) & targets
        while dests:
            to = lsb(dests)
            dests &= dests - 1
            row[count] = encode(frm, to, 0, FLAG_NORMAL)
            count += 1

    #king steps
    king_sq = lsb(pos[ply, base + 5])
    dests = KING_ATT[king_sq] & targets
    while dests:
        to = lsb(dests)
        dests &= dests - 1
        row[count] = encode(king_sq, to, 0, FLAG_NORMAL)
        count += 1

    #castling, if the squares between are empty and the king does not pass through check
    rights = pos[ply, P_CASTLE]
    if side == WHITE:
        if (
            rights & 1
            and (occ & 0x60) == 0
            and not attacked(pos, ply, 4, BLACK)
            and not attacked(pos, ply, 5, BLACK)
        ):
            row[count] = encode(4, 6, 0, FLAG_CASTLE)
            count += 1
        if (
            rights & 2
            and (occ & 0x0E) == 0
            and not attacked(pos, ply, 4, BLACK)
            and not attacked(pos, ply, 3, BLACK)
        ):
            row[count] = encode(4, 2, 0, FLAG_CASTLE)
            count += 1
    else:
        if (
            rights & 4
            and (occ & (0x60 << 56)) == 0
            and not attacked(pos, ply, 60, WHITE)
            and not attacked(pos, ply, 61, WHITE)
        ):
            row[count] = encode(60, 62, 0, FLAG_CASTLE)
            count += 1
        if (
            rights & 8
            and (occ & (0x0E << 56)) == 0
            and not attacked(pos, ply, 60, WHITE)
            and not attacked(pos, ply, 59, WHITE)
        ):
            row[count] = encode(60, 58, 0, FLAG_CASTLE)
            count += 1

    return count


#sanity-check a move that came from the transposition table before we trust and play it: the table
#can hand back a move that was legal in a different position that happened to share a hash, so we
#confirm the right piece is on the from-square and the move really is one that piece can make
@njit("boolean(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def is_pseudo_legal(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> bool:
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

    #there must be one of our own pieces on the from-square
    if piece == EMPTY or (piece // 6) != side:
        return False

    #and we cannot land on one of our own pieces
    dest_piece = mb[ply, to]
    is_capture = dest_piece != EMPTY
    if is_capture and (dest_piece // 6) == side:
        return False

    occ = pos[ply, P_OCC]
    base = 6 * side
    piece_type = piece - base

    if piece_type == 0:  # pawn
        if side == WHITE:
            delta_single = 8
            delta_double = 16
            promo_rank = 7
        else:
            delta_single = -8
            delta_double = -16
            promo_rank = 0

        #a promotion flag must line up with actually reaching the last rank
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
            attacks = PAWN_ATT[side, frm]
            return bool(bit(to) & attacks)

        if dest_piece != EMPTY:
            return False
        if flag == FLAG_NORMAL:
            return to == frm + delta_single
        elif flag == FLAG_DOUBLE:
            #a double push needs the pawn on its start rank and the square in front empty
            start_rank = 1 if side == WHITE else 6
            if (frm >> 3) != start_rank:
                return False
            if to != frm + delta_double:
                return False
            mid_sq = (frm + to) >> 1
            return bool(mb[ply, mid_sq] == EMPTY)

        return False

    #for the pieces, the flag must match whether it is a capture and the target must be reachable
    if piece_type == 1:  # knight
        if promo != 0 or flag != (FLAG_CAPTURE if is_capture else FLAG_NORMAL):
            return False
        if not (bit(to) & KNIGHT_ATT[frm]):
            return False
    elif piece_type == 2:  # bishop
        if promo != 0 or flag != (FLAG_CAPTURE if is_capture else FLAG_NORMAL):
            return False
        if not (bit(to) & bishop_attacks(frm, occ)):
            return False
    elif piece_type == 3:  # rook
        if promo != 0 or flag != (FLAG_CAPTURE if is_capture else FLAG_NORMAL):
            return False
        if not (bit(to) & rook_attacks(frm, occ)):
            return False
    elif piece_type == 4:  # queen
        if promo != 0 or flag != (FLAG_CAPTURE if is_capture else FLAG_NORMAL):
            return False
        attacks = bishop_attacks(frm, occ) | rook_attacks(frm, occ)
        if not (bit(to) & attacks):
            return False
    elif piece_type == 5:  # king
        if promo != 0:
            return False
        if flag == FLAG_CASTLE:
            if is_capture:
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
            if flag != (FLAG_CAPTURE if is_capture else FLAG_NORMAL):
                return False
            if not (bit(to) & KING_ATT[frm]):
                return False
    else:
        return False

    return True


#play `move` by copying this ply's row into the next one and editing it there (copy-make), so the
#previous position is still intact for undo. it keeps the hash key and the running middlegame/endgame
#scores up to date as it goes, and returns False if the move leaves our own king in check (illegal)
@njit("boolean(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def make_move_no_acc(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> bool:
    next_ply = ply + 1
    #start the next row as an exact copy of this one, then apply the move to it
    for i in range(P_WIDTH):
        pos[next_ply, i] = pos[ply, i]
    for i in range(64):
        mb[next_ply, i] = mb[ply, i]

    side = pos[ply, P_SIDE]
    them = 1 - side
    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    flag = (move >> 15) & 7
    piece = mb[ply, frm]
    captured = mb[ply, to]
    key = pos[next_ply, P_KEY]
    mg_score = pos[next_ply, P_MG]
    eg_score = pos[next_ply, P_EG]
    phase = pos[next_ply, P_PHASE]
    from_bit = bit(frm)
    to_bit = bit(to)

    #any previous en-passant square is gone now, so remove it from the key; assume the 50-move clock
    #ticks up (captures and pawn moves below reset it to 0)
    old_ep = pos[ply, P_EP]
    if old_ep >= 0:
        key ^= ZOB_EP[old_ep & 7]
    pos[next_ply, P_EP] = -1
    pos[next_ply, P_HALFMOVE] = pos[ply, P_HALFMOVE] + 1

    #remove a captured piece: en passant takes the pawn beside the to-square, otherwise it is on it
    if flag == FLAG_EP:
        cap_sq = to - 8 if side == WHITE else to + 8
        cap_piece = 6 * them
        pos[next_ply, cap_piece] ^= bit(cap_sq)
        pos[next_ply, P_OCC_W + them] ^= bit(cap_sq)
        mb[next_ply, cap_sq] = EMPTY
        key ^= ZOB_PIECE[cap_piece, cap_sq]
        mg_score -= PST_MG[cap_piece, cap_sq]
        eg_score -= PST_EG[cap_piece, cap_sq]
        pos[next_ply, P_HALFMOVE] = 0
    elif captured != EMPTY:
        pos[next_ply, captured] ^= to_bit
        pos[next_ply, P_OCC_W + them] ^= to_bit
        key ^= ZOB_PIECE[captured, to]
        mg_score -= PST_MG[captured, to]
        eg_score -= PST_EG[captured, to]
        phase -= PHASE_INC[captured]
        pos[next_ply, P_HALFMOVE] = 0

    #lift the moving piece off the from-square
    pos[next_ply, piece] ^= from_bit
    pos[next_ply, P_OCC_W + side] ^= from_bit | to_bit
    mb[next_ply, frm] = EMPTY
    key ^= ZOB_PIECE[piece, frm]
    mg_score -= PST_MG[piece, frm]
    eg_score -= PST_EG[piece, frm]
    #and drop it on the to-square - as the promoted piece if this is a promotion
    if promo:
        new_piece = 6 * side + promo
        pos[next_ply, new_piece] ^= to_bit
        mb[next_ply, to] = new_piece
        key ^= ZOB_PIECE[new_piece, to]
        mg_score += PST_MG[new_piece, to]
        eg_score += PST_EG[new_piece, to]
        phase += PHASE_INC[new_piece]
    else:
        pos[next_ply, piece] ^= to_bit
        mb[next_ply, to] = piece
        key ^= ZOB_PIECE[piece, to]
        mg_score += PST_MG[piece, to]
        eg_score += PST_EG[piece, to]

    if piece == 6 * side:  # a pawn just moved
        pos[next_ply, P_HALFMOVE] = 0
        if flag == FLAG_DOUBLE:
            ep_sq = (frm + to) >> 1
            #only advertise the en-passant square if an enemy pawn is actually there to take it
            if PAWN_ATT[side, ep_sq] & pos[next_ply, 6 * them]:
                pos[next_ply, P_EP] = ep_sq
                key ^= ZOB_EP[ep_sq & 7]
    elif flag == FLAG_CASTLE:
        #the king move is already done above; here we shuffle the matching rook across
        if to == 6:
            rook_from, rook_to = 7, 5
        elif to == 2:
            rook_from, rook_to = 0, 3
        elif to == 62:
            rook_from, rook_to = 63, 61
        else:
            rook_from, rook_to = 56, 59
        rook = 6 * side + 3
        rook_bits = bit(rook_from) | bit(rook_to)
        pos[next_ply, rook] ^= rook_bits
        pos[next_ply, P_OCC_W + side] ^= rook_bits
        mb[next_ply, rook_from] = EMPTY
        mb[next_ply, rook_to] = rook
        key ^= ZOB_PIECE[rook, rook_from] ^ ZOB_PIECE[rook, rook_to]
        mg_score += PST_MG[rook, rook_to] - PST_MG[rook, rook_from]
        eg_score += PST_EG[rook, rook_to] - PST_EG[rook, rook_from]

    #update castling rights: a move touching a king/rook square drops the matching right
    old_rights = pos[ply, P_CASTLE]
    new_rights = old_rights & CASTLE_RIGHTS_MASK[frm] & CASTLE_RIGHTS_MASK[to]
    if new_rights != old_rights:
        key ^= ZOB_CASTLE[old_rights] ^ ZOB_CASTLE[new_rights]
    pos[next_ply, P_CASTLE] = new_rights

    #write back the combined occupancy, hand the turn over, and store the finished key and scores
    pos[next_ply, P_OCC] = pos[next_ply, P_OCC_W] | pos[next_ply, P_OCC_B]
    pos[next_ply, P_SIDE] = them
    pos[next_ply, P_KEY] = key ^ ZOB_SIDE
    pos[next_ply, P_MG] = mg_score
    pos[next_ply, P_EG] = eg_score
    pos[next_ply, P_PHASE] = phase

    #the move is only legal if it does not leave our own king attacked
    king_sq = lsb(pos[next_ply, 6 * side + 5])
    return not attacked(pos, next_ply, king_sq, them)


@njit(
    "boolean(int64[:, ::1], int8[:, ::1], int64, int64, int16[:, :, ::1])",
    cache=False,
    nogil=True,
)
#the version the search actually calls: make the move as above, and if it was legal also roll the
#neural-network accumulator forward so the evaluation is ready without a full recompute
def make_move(pos: np.ndarray, mb: np.ndarray, ply: int, move: int, acc: np.ndarray) -> bool:
    if not make_move_no_acc(pos, mb, ply, move):
        return False
    update_accumulator(pos, mb, ply, move, acc, FT_WEIGHTS, FT_BIASES)
    return True


#a "null move": pass the turn to the opponent without moving anything. the search uses this to ask
#"even if i do nothing, am i still winning?" as a cheap way to prune. only the side, key and en
#passant change, and the accumulator is copied unchanged since no piece moved
@njit("void(int64[:, ::1], int8[:, ::1], int64, int16[:, :, ::1])", cache=False, nogil=True)
def make_null(pos: np.ndarray, mb: np.ndarray, ply: int, acc: np.ndarray) -> None:
    next_ply = ply + 1
    for i in range(P_WIDTH):
        pos[next_ply, i] = pos[ply, i]
    for i in range(64):
        mb[next_ply, i] = mb[ply, i]
    for i in range(acc.shape[2]):
        acc[next_ply, 0, i] = acc[ply, 0, i]
        acc[next_ply, 1, i] = acc[ply, 1, i]
    key = pos[ply, P_KEY] ^ ZOB_SIDE
    old_ep = pos[ply, P_EP]
    if old_ep >= 0:
        key ^= ZOB_EP[old_ep & 7]
    pos[next_ply, P_EP] = -1
    pos[next_ply, P_SIDE] = 1 - pos[ply, P_SIDE]
    pos[next_ply, P_KEY] = key
    pos[next_ply, P_HALFMOVE] = pos[ply, P_HALFMOVE] + 1


#perft: count all legal move sequences to a given depth. it proves the move generator is correct by
#matching known totals (and python-chess), and is only used for that testing, never during a game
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


#allocate the three working arrays once at startup: the stacked positions, the mailbox of piece
#codes per square, and the per-ply scratch space the move generator writes into
def new_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.zeros((MAX_PLY + 2, P_WIDTH), dtype=np.int64)
    mb = np.full((MAX_PLY + 2, 64), EMPTY, dtype=np.int8)
    moves = np.zeros((MAX_PLY + 2, MAX_MOVES), dtype=np.int32)
    return pos, mb, moves


#read a standard FEN string and set it up in row 0: fill the piece bitboards and mailbox, work out
#the hash key, castling rights, en passant square and the running scores, then refresh the network
#accumulator. this is the one entry point that builds a position from scratch
def set_fen(pos: np.ndarray, mb: np.ndarray, fen: str, acc: np.ndarray | None = None) -> None:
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
    #FEN lists ranks from 8 down to 1; a digit means that many empty squares, a letter is a piece
    for rank_idx, row in enumerate(placement.split("/")):
        rank = 7 - rank_idx
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
                continue
            sq = rank * 8 + file
            piece = codes[ch]
            pos[0, piece] |= i64(1 << sq)
            mb[0, sq] = piece
            key ^= int(ZOB_PIECE[piece, sq])
            mg += int(PST_MG[piece, sq])
            eg += int(PST_EG[piece, sq])
            phase += int(PHASE_INC[piece])
            file += 1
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


#turn a packed move integer back into text like "e2e4" or "e7e8q" for the platform and logs
def move_to_uci(move: int) -> str:
    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    s = chr(97 + (frm & 7)) + str((frm >> 3) + 1) + chr(97 + (to & 7)) + str((to >> 3) + 1)
    if promo:
        s += "nbrq"[promo - 1]
    return s


#the reverse of move_to_uci: take a text move, generate the legal moves, and return the matching
#packed integer (or 0 if it is not legal here) - used to turn our chosen move into the engine's form
def encode_uci(pos: np.ndarray, mb: np.ndarray, uci: str) -> int:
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
