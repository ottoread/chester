"""The AI Chessathon engine submission.

An optimized master-level classical chess engine implementing:
- PeSTO's tapered piece-square tables with game-phase evaluation
- Positional heuristics: King safety pawn shields, rooks on 7th rank,
  connected passed pawns, bishop pair advantage, and open files
- Negamax search with Alpha-Beta pruning & Principal Variation Search (PVS)
- Check extensions to resolve tactical and mating sequences
- Reverse Futility Pruning (RFP / Static Null Move Pruning) at low depth
- Futility Pruning (FP) at depth 1 for hopeless quiet moves
- Static Exchange Evaluation (SEE) pruning in quiescence and move ordering
- Null Move Pruning (NMP) and Late Move Reductions (LMR)
- Transposition table (Zobrist keys) persisting across moves
- Killer move heuristic and history heuristic for move ordering
- Repetition tracking to prevent accidental threefold draws
"""

import math
import time
from collections import Counter
from collections.abc import Hashable

import chess

# --- Evaluation Constants & Tables ---

MATE: int = 30_000
MAX_PLY: int = 64
TT_LIMIT: int = 300_000

FLAG_EXACT: int = 0
FLAG_LOWERBOUND: int = 1
FLAG_UPPERBOUND: int = 2

# PeSTO Piece-Square Tables (Tomasz Michniewski)
# Orientation: row 0 is rank 8 (squares 56..63), row 7 is rank 1 (squares 0..7)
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
PHASE_WEIGHT: tuple[int, ...] = (0, 0, 1, 1, 2, 4, 0)
SEE_VALS: tuple[int, ...] = (0, 100, 320, 330, 500, 900, 20_000)

# Precomputed combined tables: TABLE_MG[color][piece_type][sq]
# color 0 = BLACK (negative values for easy addition), color 1 = WHITE
TABLE_MG: list[list[list[int]]] = [
    [[-(PIECE_MG[pt] + RAW_MG[pt][sq]) for sq in range(64)] for pt in range(7)],
    [[(PIECE_MG[pt] + RAW_MG[pt][sq ^ 56]) for sq in range(64)] for pt in range(7)],
]
TABLE_EG: list[list[list[int]]] = [
    [[-(PIECE_EG[pt] + RAW_EG[pt][sq]) for sq in range(64)] for pt in range(7)],
    [[(PIECE_EG[pt] + RAW_EG[pt][sq ^ 56]) for sq in range(64)] for pt in range(7)],
]

# Passed pawns, rank masks, and open files
PASSED_MG: tuple[int, ...] = (0, 5, 10, 20, 35, 60, 100, 0)
PASSED_EG: tuple[int, ...] = (0, 10, 20, 40, 70, 120, 200, 0)

RANK_7_WHITE: int = 0x00FF000000000000
RANK_2_BLACK: int = 0x000000000000FF00

FILE_MASKS: list[int] = [0] * 8
for f in range(8):
    mask = 0
    for r in range(8):
        mask |= 1 << (r * 8 + f)
    FILE_MASKS[f] = mask

PASSED_MASK_WHITE: list[int] = [0] * 64
PASSED_MASK_BLACK: list[int] = [0] * 64
for sq in range(64):
    f = sq % 8
    r = sq // 8
    w_m = 0
    for file_idx in (f - 1, f, f + 1):
        if 0 <= file_idx <= 7:
            for rank_idx in range(r + 1, 8):
                w_m |= 1 << (rank_idx * 8 + file_idx)
    PASSED_MASK_WHITE[sq] = w_m
    b_m = 0
    for file_idx in (f - 1, f, f + 1):
        if 0 <= file_idx <= 7:
            for rank_idx in range(0, r):
                b_m |= 1 << (rank_idx * 8 + file_idx)
    PASSED_MASK_BLACK[sq] = b_m


# --- Transposition Table & Game State ---

TT: dict[Hashable, tuple[int, int, int, chess.Move | None]] = {}
GAME_HISTORY: Counter[Hashable] = Counter()

# Search heuristics
killers: list[list[chess.Move | None]] = [[None, None] for _ in range(MAX_PLY)]
history: list[list[list[int]]] = [
    [[0 for _ in range(64)] for _ in range(64)],
    [[0 for _ in range(64)] for _ in range(64)],
]

# Search control globals
nodes: int = 0
time_aborted: bool = False
soft_stop_time: float = 0.0
hard_stop_time: float = 0.0


def score_to_tt(score: int, ply: int) -> int:
    """Adjust mate score relative to current search root."""
    if score > MATE - 1000:
        return score + ply
    if score < -MATE + 1000:
        return score - ply
    return score


def score_from_tt(score: int, ply: int) -> int:
    """Adjust mate score from TT relative to current ply."""
    if score > MATE - 1000:
        return score - ply
    if score < -MATE + 1000:
        return score + ply
    return score


# --- Static Exchange Evaluation (SEE) ---


def see_capture(board: chess.Board, move: chess.Move) -> int:
    """Fast Static Exchange Evaluation (SEE) approximation."""
    victim = board.piece_type_at(move.to_square)
    attacker = board.piece_type_at(move.from_square)
    v_val = SEE_VALS[victim] if victim is not None else 100
    a_val = SEE_VALS[attacker] if attacker is not None else 100

    if move.promotion == chess.QUEEN:
        v_val += 800

    # If victim >= attacker, capture is guaranteed winning or equal
    if v_val >= a_val:
        return v_val - a_val

    # Check if target square is defended by opponent
    opp_attackers = board.attackers_mask(not board.turn, move.to_square)
    if not opp_attackers:
        return v_val

    # If target is defended and our attacker is more valuable than victim
    opp_color = not board.turn
    opp_pawns = board.pieces_mask(chess.PAWN, opp_color) & opp_attackers
    if opp_pawns and a_val > 100:
        return v_val - a_val

    return v_val - a_val


# --- Board Evaluation ---


def evaluate(board: chess.Board) -> int:
    """Tapered PeSTO evaluation + pawn structure + king safety + rook activity."""
    mg: int = 0
    eg: int = 0
    phase: int = 0

    # 1. Material and PeSTO piece-square values via bitboards
    for pt in range(1, 7):
        w = board.pieces_mask(pt, chess.WHITE)
        while w:
            sq = (w & -w).bit_length() - 1
            w &= w - 1
            mg += TABLE_MG[1][pt][sq]
            eg += TABLE_EG[1][pt][sq]
            phase += PHASE_WEIGHT[pt]

        b = board.pieces_mask(pt, chess.BLACK)
        while b:
            sq = (b & -b).bit_length() - 1
            b &= b - 1
            mg += TABLE_MG[0][pt][sq]
            eg += TABLE_EG[0][pt][sq]
            phase += PHASE_WEIGHT[pt]

    w_pawns = board.pieces_mask(chess.PAWN, chess.WHITE)
    b_pawns = board.pieces_mask(chess.PAWN, chess.BLACK)

    # 2. Passed pawns & connected passed pawns
    w_passers = 0
    p = w_pawns
    while p:
        sq = (p & -p).bit_length() - 1
        p &= p - 1
        if not (PASSED_MASK_WHITE[sq] & b_pawns):
            w_passers |= 1 << sq
            rank = sq >> 3
            mg += PASSED_MG[rank]
            eg += PASSED_EG[rank]
            # Connected passer bonus
            file_idx = sq & 7
            adj_mask = 0
            if file_idx > 0:
                adj_mask |= FILE_MASKS[file_idx - 1]
            if file_idx < 7:
                adj_mask |= FILE_MASKS[file_idx + 1]
            if w_pawns & adj_mask:
                mg += 15
                eg += 30

    b_passers = 0
    p = b_pawns
    while p:
        sq = (p & -p).bit_length() - 1
        p &= p - 1
        if not (PASSED_MASK_BLACK[sq] & w_pawns):
            b_passers |= 1 << sq
            rank = 7 - (sq >> 3)
            mg -= PASSED_MG[rank]
            eg -= PASSED_EG[rank]
            file_idx = sq & 7
            adj_mask = 0
            if file_idx > 0:
                adj_mask |= FILE_MASKS[file_idx - 1]
            if file_idx < 7:
                adj_mask |= FILE_MASKS[file_idx + 1]
            if b_pawns & adj_mask:
                mg -= 15
                eg -= 30

    # 3. Doubled pawns
    for fm in FILE_MASKS:
        wc = w_pawns & fm
        if wc & (wc - 1):
            mg -= 15
            eg -= 20
        bc = b_pawns & fm
        if bc & (bc - 1):
            mg += 15
            eg += 20

    # 4. Bishop pair bonus
    wb = board.pieces_mask(chess.BISHOP, chess.WHITE)
    if wb & (wb - 1):
        mg += 30
        eg += 45
    bb = board.pieces_mask(chess.BISHOP, chess.BLACK)
    if bb & (bb - 1):
        mg -= 30
        eg -= 45

    # 5. Open and semi-open files for rooks & Rook on 7th rank
    wr = board.pieces_mask(chess.ROOK, chess.WHITE)
    if wr & RANK_7_WHITE:
        mg += 25
        eg += 40
    while wr:
        sq = (wr & -wr).bit_length() - 1
        wr &= wr - 1
        f_mask = FILE_MASKS[sq & 7]
        if not (w_pawns & f_mask):
            if not (b_pawns & f_mask):
                mg += 20
                eg += 15
            else:
                mg += 10
                eg += 10

    br = board.pieces_mask(chess.ROOK, chess.BLACK)
    if br & RANK_2_BLACK:
        mg -= 25
        eg -= 40
    while br:
        sq = (br & -br).bit_length() - 1
        br &= br - 1
        f_mask = FILE_MASKS[sq & 7]
        if not (b_pawns & f_mask):
            if not (w_pawns & f_mask):
                mg -= 20
                eg -= 15
            else:
                mg -= 10
                eg -= 10

    # 6. King Safety (pawn shield & open files near king in middlegame)
    if phase >= 8:
        w_ksq = board.king(chess.WHITE)
        if w_ksq is not None:
            kf = w_ksq & 7
            kr = w_ksq >> 3
            if kr <= 1:
                if kf >= 5:  # Kingside castled
                    for f in (5, 6, 7):
                        if not (w_pawns & FILE_MASKS[f]):
                            mg -= 25
                        elif not (w_pawns & (1 << (8 + f))):
                            mg -= 10
                elif kf <= 2:  # Queenside castled
                    for f in (0, 1, 2):
                        if not (w_pawns & FILE_MASKS[f]):
                            mg -= 25
                        elif not (w_pawns & (1 << (8 + f))):
                            mg -= 10
                elif kf in (3, 4):  # Uncastled in center
                    if not (w_pawns & FILE_MASKS[kf]):
                        mg -= 35
                    else:
                        mg -= 15

        b_ksq = board.king(chess.BLACK)
        if b_ksq is not None:
            kf = b_ksq & 7
            kr = b_ksq >> 3
            if kr >= 6:
                if kf >= 5:  # Kingside castled
                    for f in (5, 6, 7):
                        if not (b_pawns & FILE_MASKS[f]):
                            mg += 25
                        elif not (b_pawns & (1 << (48 + f))):
                            mg += 10
                elif kf <= 2:  # Queenside castled
                    for f in (0, 1, 2):
                        if not (b_pawns & FILE_MASKS[f]):
                            mg += 25
                        elif not (b_pawns & (1 << (48 + f))):
                            mg += 10
                elif kf in (3, 4):  # Uncastled in center
                    if not (b_pawns & FILE_MASKS[kf]):
                        mg += 35
                    else:
                        mg += 15

    # Interpolate between middlegame and endgame
    capped_phase = min(24, phase)
    score = (mg * capped_phase + eg * (24 - capped_phase)) // 24

    # Tempo bonus for side to move
    score += 15 if board.turn == chess.WHITE else -15

    return score if board.turn == chess.WHITE else -score


# --- Move Ordering ---


def score_move(
    board: chess.Board,
    move: chess.Move,
    tt_move: chess.Move | None,
    ply: int,
    turn: chess.Color,
) -> int:
    """Assign an ordering score to prioritize strong candidate moves."""
    if move == tt_move:
        return 20_000_000

    if board.is_capture(move):
        see = see_capture(board, move)
        if see >= 0:
            return 12_000_000 + see
        else:
            return 1_000_000 + see

    if move.promotion:
        return 9_000_000 if move.promotion == chess.QUEEN else 1_000_000

    if ply < MAX_PLY:
        if move == killers[ply][0]:
            return 8_000_000
        if move == killers[ply][1]:
            return 7_000_000

    h = history[1 if turn else 0][move.from_square][move.to_square]
    return h if h < 5_000_000 else 5_000_000


def score_qmove(board: chess.Board, move: chess.Move) -> int:
    """Fast MVV-LVA move scoring for quiescence search captures."""
    victim = board.piece_type_at(move.to_square)
    attacker = board.piece_type_at(move.from_square)
    victim_val = victim if victim is not None else 1
    attacker_val = attacker if attacker is not None else 1
    score = victim_val * 10 - attacker_val
    if move.promotion == chess.QUEEN:
        score += 500
    return score


# --- Quiescence Search ---


def qsearch(board: chess.Board, alpha: int, beta: int, ply: int) -> int:
    """Quiescence search to resolve captures and avoid the horizon effect."""
    global nodes, time_aborted
    nodes += 1
    if (nodes & 127) == 0 and time.perf_counter() >= hard_stop_time:
        time_aborted = True
        return alpha

    in_check = board.is_check()
    if in_check:
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply
        moves.sort(key=lambda m: score_qmove(board, m), reverse=True)
        for move in moves:
            board.push(move)
            score = -qsearch(board, -beta, -alpha, ply + 1)
            board.pop()
            if time_aborted:
                return alpha
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    stand_pat = evaluate(board)
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    # Delta pruning
    if stand_pat + 1100 < alpha:
        return alpha

    captures = list(board.generate_legal_captures())
    if not captures:
        return alpha

    captures.sort(key=lambda m: score_qmove(board, m), reverse=True)

    for move in captures:
        # Prune clearly losing captures in quiescence search
        if see_capture(board, move) < 0:
            continue

        board.push(move)
        score = -qsearch(board, -beta, -alpha, ply + 1)
        board.pop()

        if time_aborted:
            return alpha
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score

    return alpha


# --- Negamax Search with Alpha-Beta, PVS & Pruning ---


def negamax(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    is_pv: bool,
) -> int:
    """Alpha-beta negamax search with PVS, RFP, FP, NMP, LMR, and TT."""
    global nodes, time_aborted
    nodes += 1
    if (nodes & 127) == 0 and time.perf_counter() >= hard_stop_time:
        time_aborted = True
        return alpha

    # Draw detection (threefold repetition, 50-move rule, insufficient material)
    if ply > 0 and (
        board.is_repetition(2) or board.is_fifty_moves() or board.is_insufficient_material()
    ):
        return -10 if is_pv else 0

    in_check = board.is_check()

    # Check extension: search 1 ply deeper when under check
    if in_check and ply < MAX_PLY:
        depth += 1

    if depth <= 0:
        return qsearch(board, alpha, beta, ply)

    key = board._transposition_key()
    tt_entry = TT.get(key)
    tt_move: chess.Move | None = None
    if tt_entry is not None:
        tt_depth, tt_score, tt_flag, tt_move = tt_entry
        if tt_depth >= depth and not is_pv:
            real_score = score_from_tt(tt_score, ply)
            if (
                tt_flag == FLAG_EXACT
                or (tt_flag == FLAG_LOWERBOUND and real_score >= beta)
                or (tt_flag == FLAG_UPPERBOUND and real_score <= alpha)
            ):
                return real_score

    # Reverse Futility Pruning (Static Null Move Pruning)
    if depth <= 2 and not in_check and not is_pv:
        margin = 120 * depth
        static_eval = evaluate(board)
        if static_eval - margin >= beta:
            return static_eval

    # Null Move Pruning (NMP)
    if depth >= 3 and not in_check and not is_pv:
        turn = board.turn
        has_pieces = bool(board.occupied_co[turn] & ~board.pawns & ~board.kings)
        if has_pieces:
            board.push(chess.Move.null())
            r = 2 if depth <= 6 else 3
            null_score = -negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, False)
            board.pop()
            if time_aborted:
                return alpha
            if null_score >= beta:
                return beta

    moves = list(board.legal_moves)
    if not moves:
        if in_check:
            return -MATE + ply
        return 0

    moves.sort(key=lambda m: score_move(board, m, tt_move, ply, board.turn), reverse=True)

    best_score: float = -math.inf
    best_move: chess.Move | None = None
    original_alpha: int = alpha
    eval_for_fp: int | None = None

    for i, move in enumerate(moves):
        is_capture = board.is_capture(move)
        gives_check = board.gives_check(move)

        # Futility Pruning at depth 1 for quiet non-checking moves
        if (
            depth == 1
            and not in_check
            and i > 0
            and not is_capture
            and not move.promotion
            and not gives_check
        ):
            if eval_for_fp is None:
                eval_for_fp = evaluate(board)
            if eval_for_fp + 150 <= alpha:
                continue

        board.push(move)

        if i == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, is_pv)
        else:
            do_lmr = (
                depth >= 3
                and i >= 3
                and not in_check
                and not gives_check
                and not move.promotion
                and not is_capture
            )
            reduction = 1 if do_lmr else 0

            # Late Move Reduction + Zero-window search (PVS)
            score = -negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, False)

            if do_lmr and score > alpha:
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, False)

            if alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, True)

        board.pop()

        if time_aborted:
            return alpha

        if score > best_score:
            best_score = score
            best_move = move

        if score > alpha:
            alpha = score
            if alpha >= beta:
                # Beta cutoff: store killer and history heuristics
                if not is_capture and not move.promotion and ply < MAX_PLY:
                    if killers[ply][0] != move:
                        killers[ply][1] = killers[ply][0]
                        killers[ply][0] = move
                    turn_idx = 1 if board.turn else 0
                    history[turn_idx][move.from_square][move.to_square] += depth * depth
                break

    if not time_aborted:
        flag = FLAG_EXACT
        if best_score <= original_alpha:
            flag = FLAG_UPPERBOUND
        elif best_score >= beta:
            flag = FLAG_LOWERBOUND
        TT[key] = (depth, score_to_tt(int(best_score), ply), flag, best_move)
        if len(TT) > TT_LIMIT:
            TT.clear()

    return int(best_score)


# --- Platform Entrypoint ---


def get_move(fen: str, time_left_ms: int) -> str:
    """Return the engine's best move in UCI format within time limits."""
    global nodes, time_aborted, soft_stop_time, hard_stop_time

    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return "0000"
    if len(legal_moves) == 1:
        return legal_moves[0].uci()

    # Track position in game history
    key = board._transposition_key()
    GAME_HISTORY[key] += 1

    # Dynamic time allocation (120s + 0.5s increment per side)
    start_time = time.perf_counter()
    if time_left_ms > 60_000:
        alloc_ms = time_left_ms / 26.0 + 400.0
    elif time_left_ms > 15_000:
        alloc_ms = time_left_ms / 22.0 + 350.0
    elif time_left_ms > 3_000:
        alloc_ms = time_left_ms / 15.0 + 250.0
    else:
        alloc_ms = max(50.0, time_left_ms / 5.0)

    # Strict hard ceiling to never flag against the watchdog
    hard_limit_ms = min(alloc_ms * 2.5, time_left_ms - 250.0)
    hard_limit_ms = max(hard_limit_ms, 50.0)

    soft_stop_time = start_time + (alloc_ms / 1000.0)
    hard_stop_time = start_time + (hard_limit_ms / 1000.0)

    nodes = 0
    time_aborted = False

    # Reset killers for root search
    for i in range(MAX_PLY):
        killers[i][0] = None
        killers[i][1] = None

    best_move: chess.Move = legal_moves[0]
    best_score: int = 0

    # Iterative Deepening
    for depth in range(1, 30):
        if time.perf_counter() >= soft_stop_time:
            break

        score = negamax(board, depth, -MATE, MATE, 0, True)

        if time_aborted:
            if depth == 1 and key in TT:
                entry = TT[key]
                if entry[3] is not None:
                    best_move = entry[3]
            break

        if key in TT:
            entry = TT[key]
            if entry[3] is not None:
                best_move = entry[3]
                best_score = score

        # If forced checkmate found, terminate early
        if best_score >= MATE - 100 or best_score <= -MATE + 100:
            break

    return best_move.uci()
