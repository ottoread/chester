# Chester

**A Python chess engine combining compiled search, neural position evaluation, and practical time management.**

Chester was developed for [AI Chessathon](https://aichessathon.com). Give it a board position and the time left on its clock, and it returns a legal chess move. Behind that small interface are a Numba-compiled bitboard engine, an efficiently updatable neural network (NNUE), endgame tablebases, and tools for playing matches and investigating mistakes.

<p align="center">
  <img src="docs/images/chester-mate.svg" width="920" alt="A recorded Chester v4_6 game ends with 59. Raf7 checkmate: White's rooks on f7 and g7 trap the black king on f8." />
</p>

<p align="center">
  A finish from the archive: <strong>59. Raf7#</strong> in game 3 of the
  <a href="eval_tool/reports/report_20260908_232633.md">8 September evaluation report</a>.
  The diagram is reconstructed from the recorded PGN.
</p>

[Quick start](#quick-start) · [How it works](#how-chester-chooses-a-move) · [Evaluation](#evaluate-and-improve) · [Packaging](#build-a-submission) · [Project map](#project-map)

## What Chester does

- **Searches ahead.** Iterative deepening explores progressively deeper lines, while move ordering and pruning focus effort on promising continuations.
- **Evaluates positions with a neural network.** NNUE updates its internal representation as pieces move, avoiding a full rebuild at every search node.
- **Uses the clock.** Soft and hard search budgets adapt to the remaining time and position, with an emergency mode when time is low.
- **Handles small endgames.** Available Syzygy tablebases can supply exact endgame information at the root. Other positions go through search.
- **Checks its answer.** The Python wrapper checks the selected move against `python-chess` legal moves and has a separate Python fallback engine.
- **Supports measured iteration.** Local matches, saved PGNs, Stockfish analysis, and harvested blunder positions help compare changes and reproduce failures.

This repository contains the engine and development tools. The main interface is a Python function; it is not a standalone graphical chess application.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Use Python **3.12** for the environment expected by the competition; uv can provision it during setup.

```bash
git clone https://github.com/ottoread/chester.git
cd chester
uv sync --python 3.12

# Play the root engine as White against the greedy baseline; save the game.
uv run python -m harness.play --white . --black baselines/greedy --pgn game.pgn
```

The first engine import compiles its Numba functions and loads `weights.npz`, so startup takes longer than a move. Keep the checked-in weights alongside the root Python files. A missing or unreadable weights file triggers dummy weights, which are not suitable for meaningful evaluation.

The harness prints the result and engine output. Open the saved PGN in a chess viewer to replay the game.

With `make` installed, the repository also provides these shortcuts:

| Command | Purpose |
| --- | --- |
| `make setup` | Synchronize dependencies with uv. |
| `make play` | Play one game against `baselines/greedy`. |
| `make arena` | Run 20 fast games against that baseline. |
| `make gate` | Run Ruff, mypy, and two smoke games against the random baseline. |

For packaging the current neural engine, use the explicit command in [Build a submission](#build-a-submission).

## How Chester chooses a move

The public entry point lives in [`agent.py`](agent.py):

```python
def get_move(fen: str, time_left_ms: int) -> str:
    ...
```

**FEN** describes the board, whose turn it is, and other game state. `time_left_ms` is the remaining clock in milliseconds. The result uses **UCI move notation**, such as `e2e4` or `e7e8q` for a promotion. Returning a UCI move string does not make this a complete UCI-protocol engine.

```mermaid
flowchart TD
    A["Board position + remaining clock"] --> B["Parse position and legal moves"]
    B --> C{"Forced move or available tablebase answer?"}
    C -->|Yes| G["Check move legality"]
    C -->|No| D["Set search time budget"]
    D --> E["Iterative deepening + principal variation search"]
    E <--> F["NNUE position evaluation + transposition table"]
    E --> G
    G --> H["Return a UCI move"]
    B -. "Engine unavailable or error" .-> I["Python fallback"]
    I --> H
```

The main pieces are:

| Component | What it contributes |
| --- | --- |
| [`nbcore.py`](nbcore.py) | Bitboards, attack tables, move generation, position updates, and hashing. A bitboard represents a set of board squares in one integer. |
| [`nbsearch.py`](nbsearch.py) | Principal variation search, a transposition table for reusing previous results, move-ordering heuristics, pruning, late move reductions, and quiescence search for tactical positions. |
| [`nnue.py`](nnue.py) | Quantized neural evaluation with incremental accumulators, eight material-dependent network buckets, and an AVX2 path where supported. |
| [`agent.py`](agent.py) | FEN parsing, iterative deepening, aspiration windows, timing, tablebase probes, and final move selection. |
| [`fallback.py`](fallback.py) | A separate Python engine used if the compiled engine cannot initialize or a move request fails. |

The root engine also contains background pondering. The published competition contract suspends an agent while its opponent thinks, so that code should not be treated as extra competition thinking time.

## Evaluate and improve

### Compare agents locally

```bash
# A fast match against the two-ply minimax baseline.
uv run python -m harness.arena --agent . --opponent baselines/minimax --games 20

# Compare the root engine with a saved version.
uv run python -m harness.arena --agent . --opponent versions/v4_6 --games 20

# Play as Black and save the result for inspection.
uv run python -m harness.play --white baselines/minimax --black . --pgn game.pgn
```

The baselines range from random legal moves to greedy material play, shallow minimax, and a Numba-backed shallow engine. The harness starts from the standard position unless a supported `--fen` option is supplied. The evaluation tool below uses opening positions from [`tools/openings.py`](tools/openings.py).

### Find mistakes with Stockfish

Install a local [Stockfish executable](https://stockfishchess.org/download/) for this development workflow. The evaluation tool plays matches against a configured Stockfish opponent, analyzes Chester's moves afterward, and writes reports with FEN positions, suggested continuations, and Lichess analysis links.

```bash
# Explicitly select the root engine; the tool otherwise defaults to versions/v2_4.
uv run python -m eval_tool.run_eval --agent . --elo 1950 --games 6

# Supply the executable path if Stockfish is not found automatically.
uv run python -m eval_tool.run_eval --agent . --stockfish /path/to/stockfish --games 6

# Revisit positions harvested by the evaluation run.
uv run python -m eval_tool.test_blunders --agent . --budget-ms 1000
```

Reports and regression positions are written to [`eval_tool/reports/`](eval_tool/reports/). See the [evaluation tool guide](eval_tool/README.md) for the full workflow. Stockfish is an external development opponent and analysis tool; the submitted agent does not launch it to choose moves.

**Reading results:** an opponent's configured `--elo` value is not Chester's rating. Archived reports describe particular engine versions and small local samples. Use comparable time controls, openings, both colors, and larger matches before drawing strength conclusions.

## Build a submission

From the repository root:

```bash
uv run python -m harness.package --include weights.npz --include syzygy --out submission.zip
uv run python -m zipfile -l submission.zip
```

The packager includes the root Python modules automatically. The command above explicitly adds the root `weights.npz` and the `syzygy/` directory. **The current `make zip` target includes Syzygy but omits the root `weights.npz`**, so use this command for the current neural engine.

Check that `agent.py` and `weights.npz` are at the archive root, and review the uncompressed size printed by the packager. The published competition cap is **50 MB uncompressed**, including weights and tablebases. Rebuild the archive from the intended source version rather than assuming a checked-in ZIP is current.

Read the official [agent contract](https://aichessathon.com/docs/agent-contract.md) and [rules](https://aichessathon.com/docs/rules.md) before preparing an entry. The local harness is an older snapshot: for example, its rules use a 300-ply cap, while the published contract specifies a draw at 600 plies. Local results and `make gate` do not certify acceptance by the platform.

## Project map

```text
agent.py          Competition entry point and engine orchestration
nbcore.py         Compiled board representation and move generation
nbsearch.py       Compiled search and move ordering
nnue.py           Incremental, quantized neural evaluation
weights.npz       Weights loaded by the root NNUE evaluator
fallback.py       Python fallback engine
syzygy/           Endgame tablebase files
baselines/        Simple opponents for local checks
harness/          Runner, referee, match tools, and ZIP packaging
eval_tool/        Stockfish matches, analysis, and blunder regression
tools/            Match scripts, data generation, training, and parity audits
versions/         Saved engine versions and experiments
docs/             Design notes and checkpoint investigations
```

### Versions and neural-network experiments

The engine at the repository root and the snapshots under `versions/` are separate builds. A result for `v4_6`, `v7`, or `v10` does not automatically describe the root engine. Pass the intended directory explicitly when running comparisons.

Some utilities also belong to earlier experiments: [`tools/train_nnue.py`](tools/train_nnue.py) trains a smaller architecture and exports `weights/nnue.npz`, rather than the root evaluator's current `weights.npz` format. The [v4_6 checkpoint audit](docs/v4_6_checkpoint/ROUND82.md) documents a later export and numerical-parity investigation. Match the architecture, weights, and engine version before using a training or audit workflow.

## Credits and license

Chester builds on the [AI Chessathon starter](https://github.com/advitrocks9/aichessathon-starter) by Advit Arora, retaining its local harness and baselines. See the [contributors](https://github.com/ottoread/chester/graphs/contributors) for the project's development history.

The repository carries the [MIT license](LICENSE).
