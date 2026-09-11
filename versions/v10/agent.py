"""The AI Chessathon engine submission, version 2: a numba bitboard engine.

Everything on the hot path is compiled with numba at import time (inside the 90 s init
budget): bitboard move generation, copy-make, a tapered PeSTO evaluation with pawn
structure, mobility, king safety and endgame knowledge, and a principal variation
search with a transposition table, staged move ordering, null move, futility, late
move reductions and a capture-only quiescence search. See nbcore.py and nbsearch.py.

This file is the Python shell around it: parsing the FEN, iterative deepening with
aspiration windows, time management, a stop-flag timer, pondering on the opponent's
clock, a Syzygy probe at the root for 3-4 piece endings, and a final legality check
with python-chess before any move is returned.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("NUMBA_OPT", "3")

import chess
import chess.syzygy

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fallback  # noqa: E402

ENGINE_OK = False
try:
    import nbcore as core
    import nbsearch as search

    ENGINE_OK = True
except Exception as _exc:  # the numba engine is optional: fall back to the python engine
    print(f"numba engine unavailable, using fallback: {_exc!r}", flush=True)

# The platform increment is fixed at 500 ms; local arenas at other controls set this
# variable so time management sees the truth.


def _env_ms(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


INCREMENT_MS = _env_ms("CHESSATHON_INCREMENT_MS", 500.0)
MAX_DEPTH = 64

# ---------------------------------------------------------------------------
# Engine state (one process per game)
# ---------------------------------------------------------------------------

if ENGINE_OK:
    POS, MB, MOVES = core.new_arrays()
    ARR = search.new_search_arrays()
    SCORES = ARR["scores"]
    TT_KEY = ARR["tt_key"]
    TT_DATA = ARR["tt_data"]
    HEUR = ARR["heur"]
    STACK = ARR["stack"]
    HIST_KEYS = ARR["hist_keys"]
    CTRL = ARR["ctrl"]
    ROOT_MOVES = ARR["root_moves"]
    CONT = ARR["cont"]
    ACC = ARR["acc"]
n_hist = 0

ponder_thread: threading.Thread | None = None
search_lock = threading.Lock()

TABLEBASE: chess.syzygy.Tablebase | None = None
try:
    _tb_dir = _HERE / "syzygy"
    if _tb_dir.is_dir():
        TABLEBASE = chess.syzygy.open_tablebase(str(_tb_dir))
except Exception as exc:  # tablebases are optional
    print(f"syzygy load notice: {exc!r}")
    TABLEBASE = None


def run_root(depth: int, alpha: int, beta: int, n_root: int) -> int:
    return int(
        search.search_root(
            POS,
            MB,
            MOVES,
            SCORES,
            TT_KEY,
            TT_DATA,
            HEUR,
            STACK,
            HIST_KEYS,
            n_hist,
            CTRL,
            CONT,
            ACC,
            ROOT_MOVES,
            n_root,
            depth,
            alpha,
            beta,
        )
    )


def promote(move: int, n_root: int) -> None:
    """Move `move` to the front of the root move list, keeping the rest in order."""
    for i in range(n_root):
        if int(ROOT_MOVES[i]) == move:
            if i:
                ROOT_MOVES[1 : i + 1] = ROOT_MOVES[0:i].copy()
                ROOT_MOVES[0] = move
            return


def iterative_deepening( #main search process, pushing the search deeper
    soft_seconds: float, verbose: bool, may_extend: bool = True, hard_seconds: float = 0.0
) -> int:
    """Deepen until the soft budget says another iteration will not fit, or stop is set."""
    start = time.perf_counter()
    n_root = int(search.legal_root_moves(POS, MB, MOVES, ROOT_MOVES, ACC))
    if n_root == 0:
        return 0
    # Hash move first if we have one.
    idx = int(POS[0, core.P_KEY]) & search.TT_MASK
    if int(TT_KEY[idx]) == int(POS[0, core.P_KEY]) and int(TT_DATA[idx]) != 0:
        promote(int(TT_DATA[idx]) & 0x3FFFF, n_root)
    best_move = int(ROOT_MOVES[0])
    best_score = 0
    prev_score = 0
    stable = 0
    elapsed = 0.0
    CTRL[search.C_NODES] = 0
    CTRL[search.C_SELDEPTH] = 0
    STACK[:, :] = 0
    for depth in range(1, MAX_DEPTH + 1):
        if depth >= 4:
            delta = 20
            alpha = max(-search.INF, best_score - delta)
            beta = min(search.INF, best_score + delta)
        else:
            delta = search.INF
            alpha, beta = -search.INF, search.INF
        while True:
            score = run_root(depth, alpha, beta, n_root)
            if CTRL[search.C_ABORTED]:
                break
            if alpha <= -search.INF and beta >= search.INF:
                break
            if score <= alpha:
                alpha = max(-search.INF, alpha - delta)
                delta *= 2
            elif score >= beta:
                beta = min(search.INF, beta + delta)
                delta *= 2
                promote(int(CTRL[search.C_ROOT_BEST]), n_root)
            else:
                break
        if CTRL[search.C_ABORTED]:
            found = int(CTRL[search.C_ROOT_BEST])
            # A later root move that beat the first one with a completed search is real.
            if found and int(CTRL[search.C_ROOT_COMPLETED]) > 1 and found != int(ROOT_MOVES[0]):
                best_move = found
            break
        found = int(CTRL[search.C_ROOT_BEST])
        if found:
            stable = stable + 1 if found == best_move else 0
            best_move = found
            prev_score = best_score
            best_score = score
            promote(found, n_root)
        now = time.perf_counter()
        elapsed = now - start
        if verbose and depth % 5 == 0:  # keep the platform log short
            print(
                f"depth {depth}/{int(CTRL[search.C_SELDEPTH])} score {score} "
                f"nodes {int(CTRL[search.C_NODES])} time {elapsed * 1000:.0f}ms "
                f"move {core.move_to_uci(best_move)}",
                flush=True,
            )
        if abs(score) >= search.MATE_BOUND and depth >= 8:
            break
        budget = soft_seconds
        if depth >= 12 and stable >= 4:
            budget *= 0.85
        elif depth >= 5 and may_extend:
            if stable == 0:
                budget *= 1.35
            elif prev_score - best_score >= 25:
                budget *= 1.25
        if hard_seconds > 0:
            budget = min(budget, hard_seconds * 0.75)

        if elapsed >= 0.70 * budget:
            break
    return best_move


# ---------------------------------------------------------------------------
# Time management, stop timer, pondering
# ---------------------------------------------------------------------------


def time_budget(board: chess.Board, time_left_ms: int) -> tuple[float, float]: #
    """Return (soft - ideal, hard - absolute maximum) budgets in seconds.

    Sized to spend appropriately in the opening/middlegame (~3.5-5.5s)
    while preserving a healthy 20-30s reserve for endgames.
    If the remaining clock time drops below 3 seconds (3000 ms), the engine goes into a panic mode where the hard budget is strictly capped at 18% of the remaining time, and the soft budget is reduced to a maximum of 50% of that new hard budget.
    """
    non_pawn = (board.occupied & ~board.pawns & ~board.kings).bit_count()
    moves_to_go = max(14, 8 + non_pawn)
    base = time_left_ms / moves_to_go
    inc = min(0.8 * INCREMENT_MS, 0.08 * time_left_ms)
    soft = base + inc
    soft = min(soft, time_left_ms * 0.22)
    fraction = 0.30 if time_left_ms > 10000 else 0.20
    hard = min(2.5 * soft, time_left_ms * fraction, time_left_ms - 150.0)
    if time_left_ms < 3000:
        hard = min(hard, time_left_ms * 0.18)
        soft = min(soft, hard * 0.5)
    hard = max(hard, 20.0)
    soft = min(soft, hard)
    return soft / 1000.0, hard / 1000.0


def stop_search() -> None:
    CTRL[search.C_STOP] = 1


def stop_pondering() -> None:
    global ponder_thread
    if ponder_thread is not None:
        CTRL[search.C_STOP] = 1
        ponder_thread.join()
        ponder_thread = None
    CTRL[search.C_STOP] = 0


def ponder() -> None:
    """Keep searching the position after our move until the next request arrives."""
    try:
        with search_lock:
            if CTRL[search.C_STOP]:
                return
            iterative_deepening(1e9, False, False, 1e9)
    except Exception as exc:  # a ponder failure must never take the game down
        print(f"ponder error: {exc!r}")


def start_pondering() -> None:
    global ponder_thread
    CTRL[search.C_STOP] = 0
    CTRL[search.C_US] = POS[0, core.P_SIDE]
    ponder_thread = threading.Thread(target=ponder, daemon=True)
    ponder_thread.start()


# ---------------------------------------------------------------------------
# Tablebase probe at the root (3-5 pieces)
# ---------------------------------------------------------------------------


def tablebase_move(board: chess.Board) -> chess.Move | None: #endgame tablebase check
    if TABLEBASE is None or board.occupied.bit_count() > 5:
        return None
    try:
        if TABLEBASE.get_wdl(board) is None:
            return None
        best: chess.Move | None = None
        best_rank: tuple[int, int, int] | None = None
        for move in board.legal_moves:
            board.push(move)
            if board.is_checkmate():
                board.pop()
                return move
            opp_wdl: int | None
            opp_dtz: int | None
            if board.is_stalemate() or board.is_insufficient_material():
                opp_wdl, opp_dtz = 0, 0
            else:
                opp_wdl = TABLEBASE.get_wdl(board)
                opp_dtz = TABLEBASE.get_dtz(board)
            board.pop()
            if opp_wdl is None:
                continue
            my_wdl = -opp_wdl
            zeroing = board.is_capture(move) or board.piece_type_at(move.from_square) == chess.PAWN
            dtz = int(opp_dtz) if opp_dtz is not None else 0
            if my_wdl > 0:
                rank = (my_wdl, 1 if zeroing else 0, dtz)
            elif my_wdl == 0:
                rank = (0, 1 if zeroing else 0, 0)
            else:
                rank = (my_wdl, 0, dtz)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = move
        return best
    except Exception as exc:
        print(f"tablebase probe error: {exc!r}")
        return None


# ---------------------------------------------------------------------------
# Platform entrypoint
# ---------------------------------------------------------------------------


def fallback_move(board: chess.Board) -> chess.Move: #never lose to a crash, always submit a valid move
    captures = list(board.generate_legal_captures())
    if captures:
        return captures[0]
    return next(iter(board.legal_moves))


def get_move(fen: str, time_left_ms: int) -> str:
    """Platform entrypoint: the numba engine, or the python fallback if it is unavailable."""
    if not ENGINE_OK:
        return fallback.get_move(fen, time_left_ms)
    try:
        return numba_move(fen, time_left_ms)
    except Exception as exc:  # never lose a game to a crash
        print(f"numba engine error, falling back for this move: {exc!r}", flush=True)
        return fallback.get_move(fen, time_left_ms)


def numba_move(fen: str, time_left_ms: int) -> str:
    global n_hist
    start = time.perf_counter()
    stop_pondering()

    board = chess.Board(fen)
    legal = list(board.legal_moves)
    if not legal:
        return "0000"

    core.set_fen(POS, MB, fen, ACC)
    CTRL[search.C_US] = POS[0, core.P_SIDE]
    if time_left_ms < 25_000:
        CTRL[search.C_ROOT_SCORE] = 0
    if n_hist < len(HIST_KEYS):
        HIST_KEYS[n_hist] = POS[0, core.P_KEY]
        n_hist += 1

    best: chess.Move | None = None
    search_ms = 0.0
    last_score = 0
    best = legal[0] if len(legal) == 1 else tablebase_move(board)
    if best is None:
        soft, hard = time_budget(board, time_left_ms)
        CTRL[search.C_STOP] = 0
        timer = threading.Timer(hard, stop_search)
        timer.daemon = True
        timer.start()
        try:
            with search_lock:
                move_int = iterative_deepening(soft, True, time_left_ms > 30_000, hard)
            search_ms = (time.perf_counter() - start) * 1000
            last_score = int(CTRL[search.C_ROOT_SCORE])
            if move_int:
                candidate = chess.Move.from_uci(core.move_to_uci(move_int)) #checks that the given move is legal
                if candidate in legal:
                    best = candidate
        except Exception as exc:  # never lose a game to a crash
            print(f"search error: {exc!r}")
        finally:
            timer.cancel()
        if best is None:
            best = fallback_move(board)

    # Record the position after our move for repetition detection, then ponder on it.
    move_int = core.encode_uci(POS, MB, best.uci())
    if move_int and core.make_move(POS, MB, 0, move_int, ACC):
        if n_hist < len(HIST_KEYS):
            HIST_KEYS[n_hist] = POS[1, core.P_KEY]
            n_hist += 1
        POS[0, :] = POS[1, :]
        MB[0, :] = MB[1, :]
        ACC[0, :, :] = ACC[1, :, :]
        board.push(best)
        if not board.is_game_over():
            start_pondering()
    elapsed = (time.perf_counter() - start) * 1000
    print(
        f"played {best.uci()} score {last_score} in {elapsed:.0f}ms (search {search_ms:.0f}ms)",
        flush=True,
    )
    return best.uci()


# ---------------------------------------------------------------------------
# Warm-up: compile every jitted function inside the init budget.
# ---------------------------------------------------------------------------


def _warm_up() -> None: #executes a warm-up routine at import time to ensure all performance-critical functions are JIT-compiled by Numba within 90 seconds and allocates numpy arrays for game state, history and search
    t0 = time.perf_counter()
    core.set_fen(POS, MB, chess.STARTING_FEN, ACC)
    n_root = int(search.legal_root_moves(POS, MB, MOVES, ROOT_MOVES, ACC))
    CTRL[:] = 0
    core.gives_check(POS, MB, 0, ROOT_MOVES[0])
    for depth in range(1, 4):
        run_root(depth, -search.INF, search.INF, n_root)
    CTRL[:] = 0
    TT_KEY[:] = 0
    TT_DATA[:] = 0
    HEUR[:] = 0
    print(f"warm-up done in {time.perf_counter() - t0:.1f}s", flush=True)


if ENGINE_OK:
    try:
        _warm_up()
    except Exception as _exc:
        print(f"numba warm-up failed, using fallback: {_exc!r}", flush=True)
        ENGINE_OK = False
