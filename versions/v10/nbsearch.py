#built on nbcode as the serarch and evaluation engine of the whole program
#performance critical code is JIT (just in time) coded, compilation occurs at runtime, middle between python and C

from __future__ import annotations

import math

import numpy as np
from numba import njit

from nbcore import (
    BLACK,
    EMPTY,
    FILE_A,
    FLAG_CAPTURE,
    FLAG_EP,
    KING_ATT,
    KNIGHT_ATT,
    MAX_MOVES,
    MAX_PLY,
    NOT_FILE_A,
    NOT_FILE_H,
    P_EG,
    P_HALFMOVE,
    P_KEY,
    P_MG,
    P_OCC,
    P_OCC_B,
    P_OCC_W,
    P_PHASE,
    P_SIDE,
    PAWN_ATT,
    RANK_2,
    RANK_7,
    WHITE,
    bishop_attacks,
    bit,
    gen_moves,
    gen_quiets,
    gives_check,
    i64,
    in_check,
    is_pseudo_legal,
    lsb,
    make_move,
    make_null,
    popcount,
    rook_attacks,
)
from nnue import L1_SIZE, evaluate_nnue

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MATE = 30_000
MATE_BOUND = MATE - 1000
INF = 32_000
DRAW_SCORE = 0
CONTEMPT = 35  # a repetition/fifty-move draw counts this much against us while we are not worse
CONTEMPT_PHASE = 12  # no contempt once the material phase drops below this (24 = full board)

FLAG_EXACT = 0
FLAG_LOWER = 1
FLAG_UPPER = 2

TT_BITS = 23  # 8M entries, 128 MB: the platform allows 2 GB
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1

# ctrl array slots
C_NODES = 0
C_STOP = 1
C_ABORTED = 2
C_ROOT_BEST = 3
C_ROOT_COMPLETED = 4
C_SELDEPTH = 5
C_ROOT_SCORE = 6
C_US = 7  # our colour in the game, for draw contempt

# heur array rows (int32[3, 8192])
H_HISTORY = 0  # side * 4096 + from * 64 + to
H_COUNTER = 1  # side * 4096 + prev_from * 64 + prev_to -> move
H_KILLER = 2  # ply * 2 + slot
H_CORR_PAWN = 3  # side * 8192 + pawn-structure hash -> static eval correction (grain 256)
H_CORR_MAT = 4  # side * 8192 + material hash -> static eval correction (grain 256)
CORR_MASK = 8191
CORR_GRAIN = 256
CORR_MAX = 64 * CORR_GRAIN
CORR_HASH_A = 0x2545F4914F6CDD1D
CORR_HASH_B = 0x369DEA0F31A53F85

# stack array columns (int32[MAX_PLY, 4])
S_EVAL = 0
S_MOVE = 1
S_PT = 2  # piece * 64 + to of the move made at this ply, -1 for a null move

SEE_VAL = np.array(
    [100, 320, 330, 500, 900, 20000, 100, 320, 330, 500, 900, 20000, 0], dtype=np.int64
)
MVV = np.array([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 0], dtype=np.int64)

SCORE_TT = 1_500_000_000
SCORE_GOOD_CAPTURE = 1_000_000_000
SCORE_QUEEN_PROMO = 900_000_000
SCORE_KILLER1 = 800_000_000
SCORE_KILLER2 = 790_000_000
SCORE_COUNTER = 780_000_000
SCORE_BAD_CAPTURE = -1_000_000_000
SCORE_UNDERPROMO = -1_500_000_000

# Evaluation terms
PASSED_MG = np.array([0, 4, 8, 16, 32, 60, 100, 0], dtype=np.int64)
PASSED_EG = np.array([0, 12, 20, 38, 68, 120, 190, 0], dtype=np.int64)
CONNECTED_PASSER_MG, CONNECTED_PASSER_EG = 15, 30
DOUBLED_MG, DOUBLED_EG = -12, -22
ISOLATED_MG, ISOLATED_EG = -12, -16
BISHOP_PAIR_MG, BISHOP_PAIR_EG = 30, 45
ROOK_OPEN_MG, ROOK_OPEN_EG = 22, 12
ROOK_SEMI_MG, ROOK_SEMI_EG = 10, 8
ROOK_SEVENTH_MG, ROOK_SEVENTH_EG = 22, 36
CASTLED_MG = 20
TEMPO = 14
MOB_MG = np.array([0, 4, 4, 2, 1, 0], dtype=np.int64)
MOB_EG = np.array([0, 4, 5, 4, 2, 0], dtype=np.int64)
MOB_TYPICAL = np.array([0, 4, 6, 7, 13, 0], dtype=np.int64)
ATTACK_UNITS = np.array([0, 2, 2, 3, 5, 0], dtype=np.int64)
MOP_UP_MATERIAL = 400
# Enemy pawn advancing on the king's files, indexed by rank distance to the king.
STORM_PENALTY = np.array([0, 25, 30, 18, 8], dtype=np.int64)
PASSER_KING_ENEMY = 5  # endgame weight per square of enemy king distance to the front square
PASSER_KING_OWN = 2
ROOK_BEHIND_PASSER = 15

FILE_MASK = np.array([i64(FILE_A << f) for f in range(8)], dtype=np.int64)
ADJ_FILES = np.zeros(8, dtype=np.int64)
for _f in range(8):
    _m = 0
    if _f > 0:
        _m |= int(FILE_MASK[_f - 1])
    if _f < 7:
        _m |= int(FILE_MASK[_f + 1])
    ADJ_FILES[_f] = i64(_m)
PASSED_MASK = np.zeros((2, 64), dtype=np.int64)
for _sq in range(64):
    _f, _r = _sq % 8, _sq // 8
    _w = _b = 0
    for _file in (_f - 1, _f, _f + 1):
        if 0 <= _file <= 7:
            for _rank in range(_r + 1, 8):
                _w |= 1 << (_rank * 8 + _file)
            for _rank in range(0, _r):
                _b |= 1 << (_rank * 8 + _file)
    PASSED_MASK[WHITE, _sq] = i64(_w)
    PASSED_MASK[BLACK, _sq] = i64(_b)
CENTER_DIST = np.array(
    [int(2 * max(abs((sq & 7) - 3.5), abs((sq >> 3) - 3.5))) - 1 for sq in range(64)],
    dtype=np.int64,
)
LMR_TABLE = np.zeros((64, 64), dtype=np.int64)
for _d in range(1, 64):
    for _m in range(1, 64):
        LMR_TABLE[_d, _m] = int(0.75 + math.log(_d) * math.log(_m) / 2.25)
LMP_LIMITS = np.zeros((2, 8), dtype=np.int64)
for _d in range(8):
    LMP_LIMITS[0, _d] = (3 + _d * _d) // 2
    LMP_LIMITS[1, _d] = 3 + _d * _d
KING_SHIELD_RANK = np.array([8, 48], dtype=np.int64)
LIGHT_SQUARES = i64(0x55AA55AA55AA55AA)


# Signature strings shared by the search functions (kept short for the linter).
_A2 = "int64[:, ::1]"
_M2 = "int8[:, ::1]"
_I2 = "int32[:, ::1]"
_A1 = "int64[::1]"
_R1 = "int32[::1]"
_C3 = "int32[:, :, ::1]"
_ACC = "int16[:, :, ::1]"
_STATE = (
    f"{_A2}, {_M2}, {_I2}, {_I2}, {_A1}, {_A1}, {_I2}, {_I2}, {_A1}, int64, {_A1}, {_C3}, {_ACC}"
)
SIG_SCORE_MOVES = (
    f"void({_A2}, {_M2}, int64, {_I2}, {_I2}, int64, int64, {_I2}, int64, {_C3}, int64, int64)"
)
SIG_SCORE_CAPTURES = f"void({_A2}, {_M2}, int64, {_I2}, {_I2}, int64, int64)"
SIG_SCORE_QUIETS = (
    f"void({_A2}, {_M2}, int64, {_I2}, {_I2}, int64, int64, int64, "
    f"{_I2}, int64, {_C3}, int64, int64)"
)
SIG_UPDATE_HISTORY = (
    f"void({_I2}, int64, {_I2}, {_I2}, int64, int64, int64, int64, {_M2}, {_C3}, int64, int64)"
)
SIG_QSEARCH = f"int64({_STATE}, int64, int64, int64)"
SIG_NEGAMAX = f"int64({_STATE}, int64, int64, int64, int64, boolean, boolean, int64)"
SIG_SEARCH_ROOT = f"int64({_STATE}, {_R1}, int64, int64, int64, int64)"

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@njit("int64(int64, int64, int64)", cache=False, nogil=True)
def king_shield(pawns: int, king_sq: int, shield_rank: int) -> int:
    kf = king_sq & 7
    if kf >= 5:
        lo, hi = 5, 7
    elif kf <= 2:
        lo, hi = 0, 2
    else:
        if (pawns & FILE_MASK[kf]) == 0:
            return -35
        return -15
    penalty = 0
    for f in range(lo, hi + 1):
        if (pawns & FILE_MASK[f]) == 0:
            penalty -= 25
        elif (pawns & bit(shield_rank + f)) == 0:
            penalty -= 10
    return penalty


@njit("int64(int64, int64)", cache=False, nogil=True)
def king_dist(a: int, b: int) -> int:
    return max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3)))


@njit("int64(int64[:, ::1], int8[:, ::1], int64, int16[:, :, ::1])", cache=False, nogil=True)
def evaluate(pos: np.ndarray, mb: np.ndarray, ply: int, acc: np.ndarray) -> int:
    #Static evaluation from the side to move's point of view, in centipawns.
    v = evaluate_nnue(pos, mb, ply, acc)
    phase = pos[ply, P_PHASE]
    if phase <= 8 and v != 0:
        # Known drawish endings after classical Stockfish: scale toward zero, tapered by phase.
        side = pos[ply, P_SIDE]
        strong = side if v > 0 else 1 - side
        weak = 1 - strong
        ps = popcount(pos[ply, 6 * strong])
        bs = popcount(pos[ply, 6 * strong + 2])
        bw = popcount(pos[ply, 6 * weak + 2])
        npm_s = (
            781 * popcount(pos[ply, 6 * strong + 1])
            + 825 * bs
            + 1276 * popcount(pos[ply, 6 * strong + 3])
            + 2538 * popcount(pos[ply, 6 * strong + 4])
        )
        npm_w = (
            781 * popcount(pos[ply, 6 * weak + 1])
            + 825 * bw
            + 1276 * popcount(pos[ply, 6 * weak + 3])
            + 2538 * popcount(pos[ply, 6 * weak + 4])
        )
        sf = 64
        if ps == 0 and npm_s - npm_w <= 825:
            sf = 0 if npm_s < 1276 else (4 if npm_w <= 825 else 14)
        elif (
            bs == 1
            and bw == 1
            and ((pos[ply, 6 * strong + 2] & LIGHT_SQUARES) != 0)
            != ((pos[ply, 6 * weak + 2] & LIGHT_SQUARES) != 0)
        ):
            if npm_s == 825 and npm_w == 825:
                sf = 24 + 3 * ps
            else:
                sf = 22 + 3 * popcount(pos[ply, P_OCC_W + strong])
        elif ps <= 1:
            sf = 36 + 7 * ps
        if sf < 64:
            v = v * (sf * (24 - phase) + 64 * phase) // 1536
    return v


@njit("int64(int64[:, ::1], int8[:, ::1], int64)", cache=False, nogil=True)
def evaluate_pesto(pos: np.ndarray, mb: np.ndarray, ply: int) -> int:
    # Static traditional evaluation from the side to move's point of view, in centipawns based on scoring elements like pawn structure (passed, isolated, doubled), bishop pairs, rook placement, mobility, and king safety.
    mg = pos[ply, P_MG]
    eg = pos[ply, P_EG]
    phase = pos[ply, P_PHASE]
    wp = pos[ply, 0]
    bp = pos[ply, 6]
    wo = pos[ply, P_OCC_W]
    bo = pos[ply, P_OCC_B]
    occ = pos[ply, P_OCC]

    # Pawn structure
    w_passers = 0
    b_passers = 0
    p = wp
    while p:
        sq = lsb(p)
        p &= p - 1
        f = sq & 7
        if (PASSED_MASK[0, sq] & bp) == 0:
            w_passers |= bit(sq)
            r = sq >> 3
            mg += PASSED_MG[r]
            eg += PASSED_EG[r]
            if wp & ADJ_FILES[f]:
                mg += CONNECTED_PASSER_MG
                eg += CONNECTED_PASSER_EG
        if (wp & ADJ_FILES[f]) == 0:
            mg += ISOLATED_MG
            eg += ISOLATED_EG
    p = bp
    while p:
        sq = lsb(p)
        p &= p - 1
        f = sq & 7
        if (PASSED_MASK[1, sq] & wp) == 0:
            b_passers |= bit(sq)
            r = 7 - (sq >> 3)
            mg -= PASSED_MG[r]
            eg -= PASSED_EG[r]
            if bp & ADJ_FILES[f]:
                mg -= CONNECTED_PASSER_MG
                eg -= CONNECTED_PASSER_EG
        if (bp & ADJ_FILES[f]) == 0:
            mg -= ISOLATED_MG
            eg -= ISOLATED_EG
    for f in range(8):
        c = popcount(wp & FILE_MASK[f])
        if c > 1:
            mg += DOUBLED_MG * (c - 1)
            eg += DOUBLED_EG * (c - 1)
        c = popcount(bp & FILE_MASK[f])
        if c > 1:
            mg -= DOUBLED_MG * (c - 1)
            eg -= DOUBLED_EG * (c - 1)

    # Bishop pair
    if popcount(pos[ply, 2]) >= 2:
        mg += BISHOP_PAIR_MG
        eg += BISHOP_PAIR_EG
    if popcount(pos[ply, 8]) >= 2:
        mg -= BISHOP_PAIR_MG
        eg -= BISHOP_PAIR_EG

    # Rooks: open files and the seventh rank
    r = pos[ply, 3]
    if r & RANK_7:
        mg += ROOK_SEVENTH_MG
        eg += ROOK_SEVENTH_EG
    while r:
        sq = lsb(r)
        r &= r - 1
        fm = FILE_MASK[sq & 7]
        if (wp & fm) == 0:
            if (bp & fm) == 0:
                mg += ROOK_OPEN_MG
                eg += ROOK_OPEN_EG
            else:
                mg += ROOK_SEMI_MG
                eg += ROOK_SEMI_EG
    r = pos[ply, 9]
    if r & RANK_2:
        mg -= ROOK_SEVENTH_MG
        eg -= ROOK_SEVENTH_EG
    while r:
        sq = lsb(r)
        r &= r - 1
        fm = FILE_MASK[sq & 7]
        if (bp & fm) == 0:
            if (wp & fm) == 0:
                mg -= ROOK_OPEN_MG
                eg -= ROOK_OPEN_EG
            else:
                mg -= ROOK_SEMI_MG
                eg -= ROOK_SEMI_EG

    # Mobility and king-zone pressure. Squares covered by enemy pawns do not count.
    w_pawn_att = ((wp & NOT_FILE_A) << 7) | ((wp & NOT_FILE_H) << 9)
    b_pawn_att = (((bp & NOT_FILE_A) >> 9) & 0x007FFFFFFFFFFFFF) | (
        ((bp & NOT_FILE_H) >> 7) & 0x01FFFFFFFFFFFFFF
    )
    w_area = ~(wo | b_pawn_att)
    b_area = ~(bo | w_pawn_att)
    wk = lsb(pos[ply, 5])
    bk = lsb(pos[ply, 11])
    w_zone = KING_ATT[wk] | bit(wk)
    b_zone = KING_ATT[bk] | bit(bk)
    w_att = w_pawn_att | KING_ATT[wk]
    b_att = b_pawn_att | KING_ATT[bk]
    w_units = 0
    b_units = 0
    for pt in range(1, 5):
        b = pos[ply, pt]
        while b:
            sq = lsb(b)
            b &= b - 1
            if pt == 1:
                att = KNIGHT_ATT[sq]
            elif pt == 2:
                att = bishop_attacks(sq, occ)
            elif pt == 3:
                att = rook_attacks(sq, occ)
            else:
                att = bishop_attacks(sq, occ) | rook_attacks(sq, occ)
            w_att |= att
            m = popcount(att & w_area) - MOB_TYPICAL[pt]
            mg += MOB_MG[pt] * m
            eg += MOB_EG[pt] * m
            b_units += ATTACK_UNITS[pt] * popcount(att & b_zone)
        b = pos[ply, 6 + pt]
        while b:
            sq = lsb(b)
            b &= b - 1
            if pt == 1:
                att = KNIGHT_ATT[sq]
            elif pt == 2:
                att = bishop_attacks(sq, occ)
            elif pt == 3:
                att = rook_attacks(sq, occ)
            else:
                att = bishop_attacks(sq, occ) | rook_attacks(sq, occ)
            b_att |= att
            m = popcount(att & b_area) - MOB_TYPICAL[pt]
            mg -= MOB_MG[pt] * m
            eg -= MOB_EG[pt] * m
            w_units += ATTACK_UNITS[pt] * popcount(att & w_zone)

    # King safety in the middlegame: pawn shield, castled bonus, and attack pressure
    # that only bites when the attacker still has a queen.
    if phase >= 8:
        if (wk >> 3) <= 1:
            mg += king_shield(wp, wk, 8)
            if (wk == 6 or wk == 2) and (pos[ply, 3] & (bit(3) | bit(5))):
                mg += CASTLED_MG
        if (bk >> 3) >= 6:
            mg -= king_shield(bp, bk, 48)
            if (bk == 62 or bk == 58) and (pos[ply, 9] & (bit(59) | bit(61))):
                mg -= CASTLED_MG
        if pos[ply, 10] != 0:
            u = min(w_units, 40)
            mg -= (u * u) // 6
        if pos[ply, 4] != 0:
            u = min(b_units, 40)
            mg += (u * u) // 6

    # Passed pawns in the endgame: king proximity, a blocked or unsafe front square,
    # and a rook behind the pawn.
    p = w_passers
    while p:
        sq = lsb(p)
        p &= p - 1
        r = sq >> 3
        if r >= 2:
            front = sq + 8
            weight = r - 1
            eg += weight * (
                PASSER_KING_ENEMY * king_dist(bk, front) - PASSER_KING_OWN * king_dist(wk, front)
            )
            fb = bit(front)
            if fb & bo:
                eg -= PASSED_EG[r] // 2
            elif (fb & b_att) and not (fb & w_att):
                eg -= PASSED_EG[r] // 3
            if pos[ply, 3] & FILE_MASK[sq & 7] & (bit(sq) - 1):
                eg += ROOK_BEHIND_PASSER
    p = b_passers
    while p:
        sq = lsb(p)
        p &= p - 1
        r = 7 - (sq >> 3)
        if r >= 2:
            front = sq - 8
            weight = r - 1
            eg -= weight * (
                PASSER_KING_ENEMY * king_dist(wk, front) - PASSER_KING_OWN * king_dist(bk, front)
            )
            fb = bit(front)
            if fb & wo:
                eg += PASSED_EG[r] // 2
            elif (fb & w_att) and not (fb & b_att):
                eg += PASSED_EG[r] // 3
            if pos[ply, 9] & FILE_MASK[sq & 7] & ~(bit(sq + 1) - 1):
                eg -= ROOK_BEHIND_PASSER

    # Mop-up: drive a bare king to the edge when a rook or more ahead.
    w_minors = popcount(pos[ply, 1] | pos[ply, 2])
    b_minors = popcount(pos[ply, 7] | pos[ply, 8])
    w_rooks = popcount(pos[ply, 3])
    b_rooks = popcount(pos[ply, 9])
    w_queens = popcount(pos[ply, 4])
    b_queens = popcount(pos[ply, 10])
    w_mat = 320 * w_minors + 500 * w_rooks + 900 * w_queens
    b_mat = 320 * b_minors + 500 * b_rooks + 900 * b_queens
    kd = abs((wk & 7) - (bk & 7)) + abs((wk >> 3) - (bk >> 3))
    if bp == 0 and w_mat - b_mat >= MOP_UP_MATERIAL:
        eg += 10 * CENTER_DIST[bk] + 4 * (14 - kd)
    elif wp == 0 and b_mat - w_mat >= MOP_UP_MATERIAL:
        eg -= 10 * CENTER_DIST[wk] + 4 * (14 - kd)

    if phase > 24:
        phase = 24
    tapered = mg * phase + eg * (24 - phase)
    score = tapered // 24 if tapered >= 0 else -(-tapered // 24)

    # Drawish material: a lone minor or two knights cannot win.
    if score > 0 and wp == 0 and w_rooks == 0 and w_queens == 0:
        if w_minors <= 1 or (w_minors == 2 and pos[ply, 2] == 0):
            score //= 16
    elif score < 0 and bp == 0 and b_rooks == 0 and b_queens == 0:  # noqa: SIM102
        if b_minors <= 1 or (b_minors == 2 and pos[ply, 8] == 0):
            score = -((-score) // 16)
    if (
        w_minors == 1
        and b_minors == 1
        and (pos[ply, 3] | pos[ply, 9] | pos[ply, 4] | pos[ply, 10] | pos[ply, 1] | pos[ply, 7])
        == 0
        and ((pos[ply, 2] & LIGHT_SQUARES) == 0) != ((pos[ply, 8] & LIGHT_SQUARES) == 0)
    ):
        score = score // 2 if score >= 0 else -((-score) // 2)

    if pos[ply, P_SIDE] == WHITE:
        return int(score + TEMPO)
    return int(-score + TEMPO)


# ---------------------------------------------------------------------------
# Static exchange evaluation
# ---------------------------------------------------------------------------


@njit("int64(int64[:, ::1], int64, int64, int64, int64)", cache=False, nogil=True)
def attackers_to(pos: np.ndarray, ply: int, sq: int, occ: int, side: int) -> int:
    base = 6 * side
    att = PAWN_ATT[1 - side, sq] & pos[ply, base]
    att |= KNIGHT_ATT[sq] & pos[ply, base + 1]
    att |= KING_ATT[sq] & pos[ply, base + 5]
    att |= bishop_attacks(sq, occ) & (pos[ply, base + 2] | pos[ply, base + 4])
    att |= rook_attacks(sq, occ) & (pos[ply, base + 3] | pos[ply, base + 4])
    return int(att & occ)


@njit("int64(int64[:, ::1], int8[:, ::1], int64, int64)", cache=False, nogil=True)
def see(pos: np.ndarray, mb: np.ndarray, ply: int, move: int) -> int: # checks if the trades occuring on a single square result in a material loss or gain
    frm = move & 63
    to = (move >> 6) & 63
    promo = (move >> 12) & 7
    flag = (move >> 15) & 7
    side = pos[ply, P_SIDE]
    piece = mb[ply, frm]
    gain = np.empty(40, dtype=np.int64)
    occ = pos[ply, P_OCC] ^ bit(frm)
    if flag == FLAG_EP:
        gain[0] = 100
        cap_sq = to - 8 if side == WHITE else to + 8
        occ ^= bit(cap_sq)
    else:
        victim = mb[ply, to]
        gain[0] = SEE_VAL[victim] if victim != EMPTY else 0
    attacker_value = SEE_VAL[piece]
    if promo:
        attacker_value = SEE_VAL[promo]
        gain[0] += attacker_value - 100
    side = 1 - side
    d = 0
    while True:
        d += 1
        gain[d] = attacker_value - gain[d - 1]
        if max(-gain[d - 1], gain[d]) < 0:
            break
        att = attackers_to(pos, ply, to, occ, side)
        if att == 0:
            break
        pt = 0
        subset = 0
        for pt in range(6):
            subset = att & pos[ply, 6 * side + pt]
            if subset:
                break
        occ ^= subset & -subset
        attacker_value = SEE_VAL[pt]
        side = 1 - side
        if d >= 38:
            break
    while d > 1:
        d -= 1
        gain[d - 1] = -max(-gain[d - 1], gain[d])
    return int(gain[0])


# ---------------------------------------------------------------------------
# Transposition table
# ---------------------------------------------------------------------------


@njit("int64(int64, int64, int64, int64, int64)", cache=False, nogil=True)
def tt_pack(move: int, score: int, static_eval: int, depth: int, flag: int) -> int: # Packs and stores previously evaluated positions (including the best move, score, depth, and flags) in an 8-million-entry array preventing the engine from recalculating positions it has already reached via different move orders.
    return (
        (move & 0x3FFFF)
        | ((score + 32768) << 18)
        | ((static_eval + 32768) << 34)
        | ((depth & 0xFF) << 50)
        | (flag << 58)
    )


@njit(
    "void(int64[::1], int64[::1], int64, int64, int64, int64, int64, int64)",
    cache=False,
    nogil=True,
)
def tt_store(
    tt_key: np.ndarray,
    tt_data: np.ndarray,
    key: int,
    move: int,
    score: int,
    static_eval: int,
    depth: int,
    flag: int,
) -> None:
    idx = key & TT_MASK
    old = tt_data[idx]
    if tt_key[idx] == key and old != 0:
        old_depth = (old >> 50) & 0xFF
        if depth < old_depth - 2 and flag != FLAG_EXACT:
            return
        if move == 0:
            move = old & 0x3FFFF
    tt_key[idx] = key
    tt_data[idx] = tt_pack(move, score, static_eval, depth, flag)


@njit("int64(int64, int64)", cache=False, nogil=True)
def score_to_tt(score: int, ply: int) -> int:
    if score >= MATE_BOUND:
        return score + ply
    if score <= -MATE_BOUND:
        return score - ply
    return score


@njit("int64(int64, int64)", cache=False, nogil=True)
def score_from_tt(score: int, ply: int) -> int:
    if score >= MATE_BOUND:
        return score - ply
    if score <= -MATE_BOUND:
        return score + ply
    return score


# ---------------------------------------------------------------------------
# Move ordering
# ---------------------------------------------------------------------------


@njit(SIG_SCORE_MOVES, cache=False, nogil=True)
def score_moves( #Ranks generated moves before they are searched to improve the efficiency of alpha beta pruning. It scores moves based on Most Valuable Victim / Least Valuable Attacker, queen promotions, killer moves, and history heuristics.
    pos: np.ndarray,
    mb: np.ndarray,
    ply: int,
    moves: np.ndarray,
    scores: np.ndarray,
    n: int,
    tt_move: int,
    heur: np.ndarray,
    prev_move: int,
    cont: np.ndarray,
    pt1: int,
    pt2: int,
) -> None:
    side = pos[ply, P_SIDE]
    k1 = heur[H_KILLER, ply * 2]
    k2 = heur[H_KILLER, ply * 2 + 1]
    counter = 0
    if prev_move != 0:
        counter = heur[H_COUNTER, side * 4096 + ((prev_move & 63) << 6) + ((prev_move >> 6) & 63)]
    for i in range(n):
        m = moves[ply, i]
        if m == tt_move:
            scores[ply, i] = SCORE_TT
            continue
        frm = m & 63
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7
        if flag == FLAG_CAPTURE or flag == FLAG_EP:  # noqa: SIM109
            victim = mb[ply, to]
            v = SEE_VAL[victim] if flag == FLAG_CAPTURE else 100
            a = SEE_VAL[mb[ply, frm]]
            mvv_lva = 10 * (MVV[victim] if flag == FLAG_CAPTURE else 1) - MVV[mb[ply, frm]]
            if v >= a or promo == 4:
                scores[ply, i] = SCORE_GOOD_CAPTURE + mvv_lva
            else:
                s = see(pos, mb, ply, m)
                if s >= 0:
                    scores[ply, i] = SCORE_GOOD_CAPTURE + mvv_lva
                else:
                    scores[ply, i] = SCORE_BAD_CAPTURE + s
        elif promo:
            scores[ply, i] = SCORE_QUEEN_PROMO if promo == 4 else SCORE_UNDERPROMO
        elif m == k1:
            scores[ply, i] = SCORE_KILLER1
        elif m == k2:
            scores[ply, i] = SCORE_KILLER2
        elif m == counter:
            scores[ply, i] = SCORE_COUNTER
        else:
            idx2 = mb[ply, frm] * 64 + to
            sc = heur[H_HISTORY, side * 4096 + (frm << 6) + to]
            if pt1 >= 0:
                sc += cont[0, pt1, idx2]
            if pt2 >= 0:
                sc += cont[1, pt2, idx2]
            scores[ply, i] = sc


@njit(SIG_SCORE_CAPTURES, cache=False, nogil=True)
def score_captures(
    pos: np.ndarray,
    mb: np.ndarray,
    ply: int,
    moves: np.ndarray,
    scores: np.ndarray,
    n: int,
    tt_move: int,
) -> None:
    for i in range(n):
        m = moves[ply, i]
        if m == tt_move:
            scores[ply, i] = -INF
            continue
        frm = m & 63
        to = (m >> 6) & 63
        promo = (m >> 12) & 7
        flag = (m >> 15) & 7
        if flag == FLAG_CAPTURE or flag == FLAG_EP:  # noqa: SIM109
            victim = mb[ply, to]
            v = SEE_VAL[victim] if flag == FLAG_CAPTURE else 100
            a = SEE_VAL[mb[ply, frm]]
            mvv_lva = 10 * (MVV[victim] if flag == FLAG_CAPTURE else 1) - MVV[mb[ply, frm]]
            if v >= a or promo == 4:
                scores[ply, i] = SCORE_GOOD_CAPTURE + mvv_lva
            else:
                s = see(pos, mb, ply, m)
                if s >= 0:
                    scores[ply, i] = SCORE_GOOD_CAPTURE + mvv_lva
                else:
                    scores[ply, i] = SCORE_BAD_CAPTURE + s
        elif promo == 4:
            scores[ply, i] = SCORE_QUEEN_PROMO
        else:
            scores[ply, i] = SCORE_UNDERPROMO


@njit(SIG_SCORE_QUIETS, cache=False, nogil=True)
def score_quiets( #for moves that don't capture or promote
    pos: np.ndarray,
    mb: np.ndarray,
    ply: int,
    moves: np.ndarray,
    scores: np.ndarray,
    start: int,
    end: int,
    tt_move: int,
    heur: np.ndarray,
    prev_move: int,
    cont: np.ndarray,
    pt1: int,
    pt2: int,
) -> None:
    side = pos[ply, P_SIDE]
    k1 = heur[H_KILLER, ply * 2]
    k2 = heur[H_KILLER, ply * 2 + 1]
    counter = 0
    if prev_move != 0:
        counter = heur[H_COUNTER, side * 4096 + ((prev_move & 63) << 6) + ((prev_move >> 6) & 63)]
    for i in range(start, end):
        m = moves[ply, i]
        if m == tt_move:
            scores[ply, i] = -INF
            continue
        if m == k1:
            scores[ply, i] = SCORE_KILLER1
        elif m == k2:
            scores[ply, i] = SCORE_KILLER2
        elif m == counter:
            scores[ply, i] = SCORE_COUNTER
        else:
            frm = m & 63
            to = (m >> 6) & 63
            idx2 = mb[ply, frm] * 64 + to
            sc = heur[H_HISTORY, side * 4096 + (frm << 6) + to]
            if pt1 >= 0:
                sc += cont[0, pt1, idx2]
            if pt2 >= 0:
                sc += cont[1, pt2, idx2]
            scores[ply, i] = sc


@njit("int64(int32[:, ::1], int32[:, ::1], int64, int64, int64)", cache=False, nogil=True)
def pick_move(moves: np.ndarray, scores: np.ndarray, ply: int, i: int, n: int) -> int:
    """Selection sort step: bring the best remaining move to index i and return it."""
    best = i
    best_score = scores[ply, i]
    for j in range(i + 1, n):
        if scores[ply, j] > best_score:
            best_score = scores[ply, j]
            best = j
    if best != i:
        tm = moves[ply, i]
        moves[ply, i] = moves[ply, best]
        moves[ply, best] = tm
        ts = scores[ply, i]
        scores[ply, i] = scores[ply, best]
        scores[ply, best] = ts
    return int(moves[ply, i])


@njit(SIG_UPDATE_HISTORY, cache=False, nogil=True)
def update_history( #Learns from the search as it runs, updating tables to favor quiet moves that frequently cause cutoffs and correcting static evaluation biases based on pawn structure and material balance.
    heur: np.ndarray,
    side: int,
    moves: np.ndarray,
    scores: np.ndarray,
    ply: int,
    upto: int,
    cutoff: int,
    depth: int,
    mb: np.ndarray,
    cont: np.ndarray,
    pt1: int,
    pt2: int,
) -> None:
    """History with gravity over the quiet moves tried at this node (indices < upto),
    for the plain from-to table and the one- and two-ply continuation tables."""
    bonus = min(1536, 16 * depth * depth)
    for i in range(upto + 1):
        m = moves[ply, i]
        flag = (m >> 15) & 7
        if flag == FLAG_CAPTURE or flag == FLAG_EP or ((m >> 12) & 7) != 0:  # noqa: SIM109
            continue
        frm = m & 63
        to = (m >> 6) & 63
        delta = bonus if m == cutoff else -bonus
        idx = side * 4096 + (frm << 6) + to
        h = heur[H_HISTORY, idx]
        heur[H_HISTORY, idx] = h + delta - (h * bonus) // 16384
        idx2 = mb[ply, frm] * 64 + to
        if pt1 >= 0:
            h = cont[0, pt1, idx2]
            cont[0, pt1, idx2] = h + delta - (h * bonus) // 16384
        if pt2 >= 0:
            h = cont[1, pt2, idx2]
            cont[1, pt2, idx2] = h + delta - (h * bonus) // 16384


@njit("boolean(int64[:, ::1], int64, int64[::1], int64)", cache=False, nogil=True)
def is_repetition(pos: np.ndarray, ply: int, hist_keys: np.ndarray, n_hist: int) -> bool:
    halfmove = pos[ply, P_HALFMOVE]
    if halfmove < 4:
        return False
    key = pos[ply, P_KEY]
    i = ply - 4
    oldest = ply - halfmove
    while i >= 0 and i >= oldest:
        if pos[i, P_KEY] == key:
            return True
        i -= 2
    # Positions before the root: the game history, newest last.
    remaining = halfmove - ply
    j = n_hist - 1
    while j >= 0 and remaining > 0:
        if hist_keys[j] == key:
            return True
        j -= 1
        remaining -= 1
    return False


# ---------------------------------------------------------------------------
# Quiescence
# ---------------------------------------------------------------------------


@njit("int64(int64[:, ::1], int64, int64[::1])", cache=False, nogil=True)
def draw_value(pos: np.ndarray, ply: int, ctrl: np.ndarray) -> int:
    """Score of a repetition/fifty-move draw from the side to move's view.

    Asymmetric contempt: while our last root score is clearly positive (>20 cp)
    and there is still material to play for, a draw counts against us so we keep pressing;
    when equal or worse a draw is a full 0, so perpetuals and fortress swindles stay attractive."""
    if pos[ply, P_PHASE] < CONTEMPT_PHASE or ctrl[C_ROOT_SCORE] <= 20:
        return DRAW_SCORE
    return -CONTEMPT if pos[ply, P_SIDE] == ctrl[C_US] else CONTEMPT


@njit("int64(int64[:, ::1], int64)", cache=False, nogil=True)
def corr_pawn_index(pos: np.ndarray, ply: int) -> int:
    h = pos[ply, 0] * CORR_HASH_A + pos[ply, 6] * CORR_HASH_B
    h ^= h >> 29
    h *= CORR_HASH_A
    return int(pos[ply, P_SIDE] * 8192 + ((h >> 20) & CORR_MASK))


@njit("int64(int64[:, ::1], int64)", cache=False, nogil=True)
def corr_material_index(pos: np.ndarray, ply: int) -> int:
    h = 0
    for p in range(12):
        if p != 5 and p != 11:
            h = h * 11 + popcount(pos[ply, p])
    h *= CORR_HASH_B
    h ^= h >> 29
    h *= CORR_HASH_A
    return int(pos[ply, P_SIDE] * 8192 + ((h >> 20) & CORR_MASK))


@njit("int64(int32[:, ::1], int64[:, ::1], int64)", cache=False, nogil=True)
def eval_correction(heur: np.ndarray, pos: np.ndarray, ply: int) -> int:
    """Learned static-eval bias for this pawn structure and material balance, in centipawns."""
    return int(
        (
            heur[H_CORR_PAWN, corr_pawn_index(pos, ply)]
            + heur[H_CORR_MAT, corr_material_index(pos, ply)]
        )
        >> 9
    )


@njit("void(int32[:, ::1], int64[:, ::1], int64, int64, int64)", cache=False, nogil=True)
def update_correction(heur: np.ndarray, pos: np.ndarray, ply: int, diff: int, depth: int) -> None:
    """Move both tables toward (search score - raw static eval), weighted by depth."""
    w = depth + 1
    if w > 16:
        w = 16
    target = diff * CORR_GRAIN
    if target > CORR_MAX:
        target = CORR_MAX
    elif target < -CORR_MAX:
        target = -CORR_MAX
    i = corr_pawn_index(pos, ply)
    heur[H_CORR_PAWN, i] = (heur[H_CORR_PAWN, i] * (256 - w) + target * w) >> 8
    i = corr_material_index(pos, ply)
    heur[H_CORR_MAT, i] = (heur[H_CORR_MAT, i] * (256 - w) + target * w) >> 8


@njit(SIG_QSEARCH, cache=False, nogil=True)
def qsearch(  #quickly checksfor tactical instability by checking the captures and checks (if they are actually good moves)
    pos: np.ndarray,
    mb: np.ndarray,
    moves: np.ndarray,
    scores: np.ndarray,
    tt_key: np.ndarray,
    tt_data: np.ndarray,
    heur: np.ndarray,
    stack: np.ndarray,
    hist_keys: np.ndarray,
    n_hist: int,
    ctrl: np.ndarray,
    cont: np.ndarray,
    acc: np.ndarray,
    ply: int,
    alpha: int,
    beta: int,
) -> int:
    ctrl[C_NODES] += 1
    if (ctrl[C_NODES] & 2047) == 0 and ctrl[C_STOP] != 0:
        ctrl[C_ABORTED] = 1
        return 0
    if ply > ctrl[C_SELDEPTH]:
        ctrl[C_SELDEPTH] = ply
    if ply >= MAX_PLY - 2:
        return evaluate(pos, mb, ply, acc)
    if pos[ply, P_HALFMOVE] >= 100 or is_repetition(pos, ply, hist_keys, n_hist):
        return draw_value(pos, ply, ctrl)

    key = pos[ply, P_KEY]
    idx = key & TT_MASK
    tt_move = 0
    tt_eval = -INF
    has_eval = False
    if tt_key[idx] == key and tt_data[idx] != 0:
        d = tt_data[idx]
        tt_move = d & 0x3FFFF
        tt_score = score_from_tt(((d >> 18) & 0xFFFF) - 32768, ply)
        tt_eval = ((d >> 34) & 0xFFFF) - 32768
        flag = (d >> 58) & 3
        if (
            flag == FLAG_EXACT
            or (flag == FLAG_LOWER and tt_score >= beta)
            or (flag == FLAG_UPPER and tt_score <= alpha)
        ):
            return tt_score
        has_eval = tt_eval != -INF

    checked = in_check(pos, ply)
    stand_pat = -INF
    raw_eval = -INF
    if checked:
        best = -INF
        n = gen_moves(pos, mb, ply, moves, False)
    else:
        raw_eval = tt_eval if has_eval else evaluate(pos, mb, ply, acc)
        stand_pat = raw_eval + eval_correction(heur, pos, ply)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        best = stand_pat
        n = gen_moves(pos, mb, ply, moves, True)
    score_moves(pos, mb, ply, moves, scores, n, tt_move, heur, 0, cont, -1, -1)

    original_alpha = alpha
    best_move = 0
    legal = 0
    for i in range(n):
        m = pick_move(moves, scores, ply, i, n)
        if not checked:
            flag = (m >> 15) & 7
            promo = (m >> 12) & 7
            if flag == FLAG_CAPTURE or flag == FLAG_EP:  # noqa: SIM109
                victim = mb[ply, (m >> 6) & 63]
                v = SEE_VAL[victim] if flag == FLAG_CAPTURE else 100
                if promo:
                    v += 800
                is_check = gives_check(pos, mb, ply, m)
                if not is_check:
                    if stand_pat + v + 120 <= alpha:
                        continue
                    if scores[ply, i] < 0 and scores[ply, i] > SCORE_UNDERPROMO:
                        continue  # losing capture by SEE
            elif promo != 4:
                continue  # only queen promotions among the quiet moves
        if not make_move(pos, mb, ply, m, acc):
            continue
        legal += 1
        score = -qsearch(
            pos,
            mb,
            moves,
            scores,
            tt_key,
            tt_data,
            heur,
            stack,
            hist_keys,
            n_hist,
            ctrl,
            cont,
            acc,
            ply + 1,
            -beta,
            -alpha,
        )
        if ctrl[C_ABORTED] != 0:
            return 0
        if score > best:
            best = score
            best_move = m
            if score > alpha:
                alpha = score
                if score >= beta:
                    break
    if checked and legal == 0:
        return -MATE + ply
    flag = FLAG_EXACT
    if best >= beta:
        flag = FLAG_LOWER
    elif best <= original_alpha:
        flag = FLAG_UPPER
    tt_store(tt_key, tt_data, key, best_move, score_to_tt(best, ply), raw_eval, 0, flag)
    return best


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------


@njit(SIG_NEGAMAX, cache=False, nogil=True)
def negamax( #negamax algo with alpha beta pruning (which reduces the number of brancehs to be searched, pruning when alpha(max) is bigger than beta(min) so the move of the opponent leaves you in a worse position than your move) to navigate the game tree and finds the optimal move. A transposition table is used to check a move in cache. If that move has been played before then it quickly returns the optimal move. It assumes the first move is the best and then runs through the rest checking only if they are better than the current best move. Only then does it do a full search through that branch. It also gives static evaluation given on preknown pawn positions or material balance. Also shorter nforced mates are prefered to longer ones. The search depth is also dynamically altered depending on factors like there being a transposition table. End game moves are searched at a much lower depth.
    pos: np.ndarray,
    mb: np.ndarray,
    moves: np.ndarray,
    scores: np.ndarray,
    tt_key: np.ndarray,
    tt_data: np.ndarray,
    heur: np.ndarray,
    stack: np.ndarray,
    hist_keys: np.ndarray,
    n_hist: int,
    ctrl: np.ndarray,
    cont: np.ndarray,
    acc: np.ndarray,
    ply: int,
    depth: int,
    alpha: int,
    beta: int,
    is_pv: bool,
    can_null: bool,
    excluded: int,
) -> int:
    ctrl[C_NODES] += 1
    if (ctrl[C_NODES] & 2047) == 0 and ctrl[C_STOP] != 0:
        ctrl[C_ABORTED] = 1
        return 0
    if ply >= MAX_PLY - 2:
        return evaluate(pos, mb, ply, acc)

    checked = in_check(pos, ply)
    if checked:
        depth += 1
    if depth <= 0:
        return qsearch(
            pos,
            mb,
            moves,
            scores,
            tt_key,
            tt_data,
            heur,
            stack,
            hist_keys,
            n_hist,
            ctrl,
            cont,
            acc,
            ply,
            alpha,
            beta,
        )

    if pos[ply, P_HALFMOVE] >= 100 or is_repetition(pos, ply, hist_keys, n_hist):
        return draw_value(pos, ply, ctrl)

    # Mate distance pruning
    if alpha < -MATE + ply:
        alpha = -MATE + ply
    if beta > MATE - ply - 1:
        beta = MATE - ply - 1
    if alpha >= beta:
        return alpha

    key = pos[ply, P_KEY]
    idx = key & TT_MASK
    tt_move = 0
    tt_eval = -INF
    tt_score = 0
    tt_flag = -1
    tt_depth = 0
    if tt_key[idx] == key and tt_data[idx] != 0:
        d = tt_data[idx]
        tt_move = d & 0x3FFFF
        tt_score = score_from_tt(((d >> 18) & 0xFFFF) - 32768, ply)
        tt_eval = ((d >> 34) & 0xFFFF) - 32768
        tt_depth = (d >> 50) & 0xFF
        tt_flag = (d >> 58) & 3
        if (
            tt_depth >= depth
            and not is_pv
            and excluded == 0
            and (
                tt_flag == FLAG_EXACT
                or (tt_flag == FLAG_LOWER and tt_score >= beta)
                or (tt_flag == FLAG_UPPER and tt_score <= alpha)
            )
        ):
            return tt_score

    # Non-literal flags for recursive calls: a literal argument would compile another
    # specialisation of this function.
    pv_false = is_pv and not is_pv  # noqa: SIM220
    null_true = can_null or not can_null  # noqa: SIM221
    null_false = can_null and not can_null  # noqa: SIM220
    pv_true = is_pv or not is_pv  # noqa: SIM221
    no_excl = excluded - excluded

    raw_eval = -INF
    corrected = -INF
    if checked:
        static_eval = -INF
        improving = False
    else:
        raw_eval = tt_eval if tt_eval != -INF else evaluate(pos, mb, ply, acc)
        corrected = raw_eval + eval_correction(heur, pos, ply)
        static_eval = corrected
        if (
            tt_flag == FLAG_EXACT
            or (tt_flag == FLAG_LOWER and tt_score > static_eval)
            or (tt_flag == FLAG_UPPER and tt_score < static_eval)
        ):
            static_eval = tt_score
        improving = ply >= 2 and static_eval > stack[ply - 2, S_EVAL]
    stack[ply, S_EVAL] = static_eval

    if not is_pv and not checked and abs(beta) < MATE_BOUND and excluded == 0:
        # Reverse futility pruning
        if depth <= 7 and static_eval - (80 * depth - (40 if improving else 0)) >= beta:
            return static_eval
        # Razoring
        if depth <= 3 and static_eval + 240 * depth <= alpha:
            score = qsearch(
                pos,
                mb,
                moves,
                scores,
                tt_key,
                tt_data,
                heur,
                stack,
                hist_keys,
                n_hist,
                ctrl,
                cont,
                acc,
                ply,
                alpha,
                beta,
            )
            if ctrl[C_ABORTED] != 0:
                return 0
            if score <= alpha:
                return score
        # Null move pruning
        side = pos[ply, P_SIDE]
        non_pawn = pos[ply, P_OCC_W + side] & ~(pos[ply, 6 * side] | pos[ply, 6 * side + 5])
        if can_null and depth >= 3 and static_eval >= beta and non_pawn != 0:
            reduction = 3 + depth // 3 + min(3, (static_eval - beta) // 200)
            make_null(pos, mb, ply, acc)
            stack[ply, S_MOVE] = 0
            stack[ply, S_PT] = -1
            score = -negamax(
                pos,
                mb,
                moves,
                scores,
                tt_key,
                tt_data,
                heur,
                stack,
                hist_keys,
                n_hist,
                ctrl,
                cont,
                acc,
                ply + 1,
                depth - 1 - reduction,
                -beta,
                -beta + 1,
                pv_false,
                null_false,
                no_excl,
            )
            if ctrl[C_ABORTED] != 0:
                return 0
            if score >= beta:
                return beta

    # Internal iterative reduction
    if tt_move == 0 and depth >= 4:
        depth -= 1

    # Singular extension: is the table move the only move that holds its score?
    extension = 0
    if (
        excluded == 0
        and depth >= 8
        and tt_move != 0
        and tt_flag != FLAG_UPPER
        and tt_depth >= depth - 3
        and abs(tt_score) < MATE_BOUND
    ):
        s_beta = tt_score - 2 * depth
        s_score = negamax(
            pos,
            mb,
            moves,
            scores,
            tt_key,
            tt_data,
            heur,
            stack,
            hist_keys,
            n_hist,
            ctrl,
            cont,
            acc,
            ply,
            (depth - 1) // 2,
            s_beta - 1,
            s_beta,
            pv_false,
            null_false,
            tt_move,
        )
        if ctrl[C_ABORTED] != 0:
            return 0
        if s_score < s_beta:
            extension = 1
        elif s_beta >= beta:
            return s_beta  # multi-cut

    side = pos[ply, P_SIDE]
    prev_move = stack[ply - 1, S_MOVE] if ply > 0 else 0
    pt1 = stack[ply - 1, S_PT] if ply > 0 else -1
    pt2 = stack[ply - 2, S_PT] if ply > 1 else -1

    best_score = -INF
    best_move = 0
    original_alpha = alpha
    searched = 0
    quiet_count = 0
    lmp_limit = LMP_LIMITS[1 if improving else 0, depth] if depth < 8 else 10000
    futility = static_eval + 100 + 110 * depth

    if checked:
        moves_cnt = gen_moves(pos, mb, ply, moves, False)
        score_moves(
            pos, mb, ply, moves, scores, moves_cnt, tt_move, heur, prev_move, cont, pt1, pt2
        )
        stage = 99
        moves_idx = 0
    else:
        stage = 0
        moves_idx = 0
        moves_cnt = 0
    bad_caps_start = 0
    start_quiets = 0

    while True:
        if stage == 0:
            stage = 1
            if (
                tt_move != 0
                and tt_move != excluded
                and is_pseudo_legal(pos, mb, ply, tt_move)
            ):
                m = tt_move
                move_score = SCORE_TT
                moves[ply, 0] = tt_move
                scores[ply, 0] = SCORE_TT
            else:
                continue
        elif stage == 1:
            moves_cnt = gen_moves(pos, mb, ply, moves, True)
            score_captures(pos, mb, ply, moves, scores, moves_cnt, tt_move)
            moves_idx = 0
            stage = 2
            continue
        elif stage == 2:
            if moves_idx < moves_cnt:
                m = pick_move(moves, scores, ply, moves_idx, moves_cnt)
                move_score = scores[ply, moves_idx]
                if move_score < SCORE_QUEEN_PROMO:
                    bad_caps_start = moves_idx
                    stage = 3
                    continue
                moves_idx += 1
                if m == tt_move or m == excluded:  # noqa: SIM109
                    continue
            else:
                bad_caps_start = moves_cnt
                stage = 3
                continue
        elif stage == 3:
            start_quiets = moves_cnt
            moves_cnt = gen_quiets(pos, mb, ply, moves, moves_cnt)
            score_quiets(
                pos,
                mb,
                ply,
                moves,
                scores,
                start_quiets,
                moves_cnt,
                tt_move,
                heur,
                prev_move,
                cont,
                pt1,
                pt2,
            )
            moves_idx = start_quiets
            stage = 4
            continue
        elif stage == 4:
            if moves_idx < moves_cnt:
                m = pick_move(moves, scores, ply, moves_idx, moves_cnt)
                move_score = scores[ply, moves_idx]
                moves_idx += 1
                if m == tt_move or m == excluded:  # noqa: SIM109
                    continue
            else:
                moves_idx = bad_caps_start
                moves_cnt = start_quiets
                stage = 5
                continue
        elif stage == 5:
            if moves_idx < moves_cnt:
                m = pick_move(moves, scores, ply, moves_idx, moves_cnt)
                move_score = scores[ply, moves_idx]
                moves_idx += 1
                if m == tt_move or m == excluded:  # noqa: SIM109
                    continue
            else:
                break
        elif stage == 99:
            if moves_idx < moves_cnt:
                m = pick_move(moves, scores, ply, moves_idx, moves_cnt)
                move_score = scores[ply, moves_idx]
                moves_idx += 1
                if m == excluded:
                    continue
            else:
                break

        flag = (m >> 15) & 7
        promo = (m >> 12) & 7
        is_capture = flag in (FLAG_CAPTURE, FLAG_EP)
        is_quiet = not is_capture and promo == 0

        if searched > 0 and not is_pv and not checked and best_score > -MATE_BOUND:
            is_check = gives_check(pos, mb, ply, m)
            if not is_check:
                if is_quiet:
                    if depth <= 4 and quiet_count >= lmp_limit:
                        continue
                    if depth <= 4 and futility <= alpha:
                        continue
                    if depth <= 2 and move_score < -3000 and move_score > SCORE_BAD_CAPTURE:
                        continue
                elif is_capture and move_score < 0 and move_score > SCORE_UNDERPROMO and depth <= 4:
                    if (move_score - SCORE_BAD_CAPTURE) < -90 * depth:
                        continue

        if not make_move(pos, mb, ply, m, acc):
            continue
        stack[ply, S_MOVE] = m
        stack[ply, S_PT] = mb[ply, m & 63] * 64 + ((m >> 6) & 63)
        new_depth = depth - 1
        if m == tt_move:
            new_depth += extension
        if searched == 0:
            score = -negamax(
                pos,
                mb,
                moves,
                scores,
                tt_key,
                tt_data,
                heur,
                stack,
                hist_keys,
                n_hist,
                ctrl,
                cont,
                acc,
                ply + 1,
                new_depth,
                -beta,
                -alpha,
                is_pv,
                null_true,
                no_excl,
            )
        else:
            reduction = 0
            if depth >= 3 and searched >= 2:
                if is_quiet:
                    reduction = LMR_TABLE[min(depth, 63), min(searched, 63)]
                    if is_pv:
                        reduction -= 1
                    if not improving:
                        reduction += 1
                    if move_score >= SCORE_COUNTER and move_score <= SCORE_KILLER1:
                        reduction -= 1
                    if in_check(pos, ply + 1):
                        reduction -= 2
                    if move_score < SCORE_COUNTER:
                        reduction -= max(-2, min(2, move_score // 8192))
                elif is_capture and move_score < 0 and move_score > SCORE_UNDERPROMO:
                    reduction = 0 if in_check(pos, ply + 1) else 1
                if reduction > new_depth - 1:
                    reduction = new_depth - 1
                if reduction < 0:
                    reduction = 0
            score = -negamax(
                pos,
                mb,
                moves,
                scores,
                tt_key,
                tt_data,
                heur,
                stack,
                hist_keys,
                n_hist,
                ctrl,
                cont,
                acc,
                ply + 1,
                new_depth - reduction,
                -alpha - 1,
                -alpha,
                pv_false,
                null_true,
                no_excl,
            )
            if reduction > 0 and score > alpha and ctrl[C_ABORTED] == 0:
                score = -negamax(
                    pos,
                    mb,
                    moves,
                    scores,
                    tt_key,
                    tt_data,
                    heur,
                    stack,
                    hist_keys,
                    n_hist,
                    ctrl,
                    cont,
                    acc,
                    ply + 1,
                    new_depth,
                    -alpha - 1,
                    -alpha,
                    pv_false,
                    null_true,
                    no_excl,
                )
            if is_pv and score > alpha and score < beta and ctrl[C_ABORTED] == 0:
                score = -negamax(
                    pos,
                    mb,
                    moves,
                    scores,
                    tt_key,
                    tt_data,
                    heur,
                    stack,
                    hist_keys,
                    n_hist,
                    ctrl,
                    cont,
                    acc,
                    ply + 1,
                    new_depth,
                    -beta,
                    -alpha,
                    pv_true,
                    null_true,
                    no_excl,
                )
        if ctrl[C_ABORTED] != 0:
            return 0

        searched += 1
        if is_quiet:
            quiet_count += 1
        if score > best_score:
            best_score = score
            best_move = m
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if is_quiet:
                        k = ply * 2
                        if heur[H_KILLER, k] != m:
                            heur[H_KILLER, k + 1] = heur[H_KILLER, k]
                            heur[H_KILLER, k] = m
                        if prev_move != 0:
                            heur[
                                H_COUNTER,
                                side * 4096 + ((prev_move & 63) << 6) + ((prev_move >> 6) & 63),
                            ] = m
                        upto = (moves_idx - 1) if stage != 1 else 0
                        if upto < 0:
                            upto = 0
                        update_history(
                            heur, side, moves, scores, ply, upto, m, depth, mb, cont, pt1, pt2
                        )
                    break

    if searched == 0:
        return -MATE + ply if checked else DRAW_SCORE

    flag = FLAG_EXACT
    if best_score >= beta:
        flag = FLAG_LOWER
    elif best_score <= original_alpha:
        flag = FLAG_UPPER
    if excluded == 0:
        best_flag = (best_move >> 15) & 7
        if (
            not checked
            and abs(best_score) < MATE_BOUND
            and best_flag != FLAG_CAPTURE
            and best_flag != FLAG_EP
            and (
                flag == FLAG_EXACT
                or (flag == FLAG_LOWER and best_score > corrected)
                or (flag == FLAG_UPPER and best_score < corrected)
            )
        ):
            update_correction(heur, pos, ply, best_score - raw_eval, depth)
        tt_store(
            tt_key, tt_data, key, best_move, score_to_tt(best_score, ply), raw_eval, depth, flag
        )
    return best_score


@njit(SIG_SEARCH_ROOT, cache=False, nogil=True)
def search_root(
    pos: np.ndarray,
    mb: np.ndarray,
    moves: np.ndarray,
    scores: np.ndarray,
    tt_key: np.ndarray,
    tt_data: np.ndarray,
    heur: np.ndarray,
    stack: np.ndarray,
    hist_keys: np.ndarray,
    n_hist: int,
    ctrl: np.ndarray,
    cont: np.ndarray,
    acc: np.ndarray,
    root_moves: np.ndarray,
    n_root: int,
    depth: int,
    alpha: int,
    beta: int,
) -> int:
    """Search the root moves in the given order. Records best move and progress in ctrl."""
    ctrl[C_ABORTED] = 0
    ctrl[C_ROOT_COMPLETED] = 0
    zero_excl = n_root - n_root
    ctrl[C_ROOT_BEST] = 0
    checked = in_check(pos, 0)
    stack[0, S_EVAL] = -INF if checked else evaluate(pos, mb, 0, acc)
    best_score = -INF
    best_move = 0
    one = int(np.int64(1))
    yes = depth >= 0
    no = depth < 0
    for i in range(n_root):
        m = root_moves[i]
        if not make_move(pos, mb, 0, m, acc):
            continue
        stack[0, S_MOVE] = m
        stack[0, S_PT] = mb[0, m & 63] * 64 + ((m >> 6) & 63)
        if i == 0:
            score = -negamax(
                pos,
                mb,
                moves,
                scores,
                tt_key,
                tt_data,
                heur,
                stack,
                hist_keys,
                n_hist,
                ctrl,
                cont,
                acc,
                one,
                depth - 1,
                -beta,
                -alpha,
                yes,
                yes,
                zero_excl,
            )
        else:
            score = -negamax(
                pos,
                mb,
                moves,
                scores,
                tt_key,
                tt_data,
                heur,
                stack,
                hist_keys,
                n_hist,
                ctrl,
                cont,
                acc,
                one,
                depth - 1,
                -alpha - 1,
                -alpha,
                no,
                yes,
                zero_excl,
            )
            if ctrl[C_ABORTED] == 0 and score > alpha and score < beta:
                score = -negamax(
                    pos,
                    mb,
                    moves,
                    scores,
                    tt_key,
                    tt_data,
                    heur,
                    stack,
                    hist_keys,
                    n_hist,
                    ctrl,
                    cont,
                    acc,
                    one,
                    depth - 1,
                    -beta,
                    -alpha,
                    yes,
                    yes,
                    zero_excl,
                )
        if ctrl[C_ABORTED] != 0:
            return best_score
        ctrl[C_ROOT_COMPLETED] = i + 1
        if score > best_score:
            best_score = score
            best_move = m
            ctrl[C_ROOT_BEST] = m
            ctrl[C_ROOT_SCORE] = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    flag = FLAG_EXACT
    if best_score >= beta:
        flag = FLAG_LOWER
    elif best_score <= alpha and best_move == 0:
        flag = FLAG_UPPER
    tt_store(
        tt_key,
        tt_data,
        pos[0, P_KEY],
        best_move,
        score_to_tt(best_score, 0),
        stack[0, S_EVAL],
        depth,
        flag,
    )
    return best_score


_SIG_LEGAL_ROOT = (
    "int64(int64[:, ::1], int8[:, ::1], int32[:, ::1], int32[::1], int16[:, :, ::1])"
)


@njit(_SIG_LEGAL_ROOT, cache=False, nogil=True)
def legal_root_moves(
    pos: np.ndarray,
    mb: np.ndarray,
    moves: np.ndarray,
    out: np.ndarray,
    acc: np.ndarray,
) -> int:
    n = gen_moves(pos, mb, 0, moves, False)
    k = 0
    for i in range(n):
        if make_move(pos, mb, 0, moves[0, i], acc):
            out[k] = moves[0, i]
            k += 1
    return k


def new_search_arrays() -> dict[str, np.ndarray]:
    return {
        "scores": np.zeros((MAX_PLY + 2, MAX_MOVES), dtype=np.int32),
        "tt_key": np.zeros(TT_SIZE, dtype=np.int64),
        "tt_data": np.zeros(TT_SIZE, dtype=np.int64),
        "heur": np.zeros((5, 16384), dtype=np.int32),
        "stack": np.zeros((MAX_PLY + 2, 4), dtype=np.int32),
        "hist_keys": np.zeros(1024, dtype=np.int64),
        "ctrl": np.zeros(8, dtype=np.int64),
        "root_moves": np.zeros(MAX_MOVES, dtype=np.int32),
        "cont": np.zeros((2, 768, 768), dtype=np.int32),
        "acc": np.zeros((MAX_PLY + 2, 2, L1_SIZE), dtype=np.int16),
    }
