# Chester Evaluation & Blunder Analysis Tool (`eval_tool`)

This tool automates the process of:
1. **Calibrated Benchmarking**: Pits Chester against Stockfish calibrated to realistic rating levels (`UCI_Elo` 1800–2200) from neutral tournament opening positions.
2. **Automated Blunder Harvesting**: Evaluates every move Chester made using full-strength Stockfish post-game analysis, calculating centipawn drops and finding missed tactical refutations.
3. **Interactive Reporting**: Generates a Markdown report with 1-click **Lichess Analysis links**, FENs, and evaluation swings.
4. **Regression Test Suite**: Automatically exports blunders into an EPD suite (`blunders.epd`) so you can run `python -m eval_tool.test_blunders` in 5 seconds after code tweaks to ensure fixes stick.

---

## 1. What to Download

### A. Stockfish Binary
You need the standard Stockfish executable for your OS:
1. Go to **[https://stockfishchess.org/download/](https://stockfishchess.org/download/)**
2. Download the package for your system:
   * **Windows**: Download the `AVX2` or `modern` 64-bit Windows `.zip` (e.g. `stockfish-windows-x86-64-avx2.zip`).
   * **Linux/Mac**: Download the corresponding binary or install via package manager (`brew install stockfish` or `sudo apt install stockfish`).
3. Extract the `.zip`. You will see `stockfish.exe` (or `stockfish-windows-x86-64-avx2.exe`).
4. **Where to put it**:
   * Simply rename it to `stockfish.exe` and drop it directly into the [`eval_tool/stockfish/`](file:///C:/Users/otto/Documents/GitHub/chester/eval_tool/stockfish) folder.
   * *Alternatively*, you can leave it anywhere and pass `--stockfish C:/path/to/stockfish.exe`, or put it on your system PATH.

### B. Opening Books
* **No download needed!** The tool automatically uses the 40 tournament-curated neutral opening positions from [`tools/openings.py`](file:///C:/Users/otto/Documents/GitHub/chester/tools/openings.py).
* Each opening is played twice with colors swapped to guarantee an honest, balanced matchup.

---

## 2. How to Run

### Run an Evaluation Match & Harvest Blunders
```bash
# Basic 6-game blitz match against Stockfish 1950 Elo (5s + 0.1s per move)
python -m eval_tool.run_eval --elo 1950 --games 6

# Test against a tougher 2050 Elo opponent over 10 games
python -m eval_tool.run_eval --elo 2050 --games 10

# Test with specific time controls (e.g., 10s + 0.5s)
python -m eval_tool.run_eval --elo 2000 --games 10 --base-ms 10000 --inc-ms 500

# Test a different agent directory
python -m eval_tool.run_eval --agent versions/v2_3 --elo 1900 --games 8
```

### CLI Arguments
| Flag | Default | Description |
|---|---|---|
| `--agent` | `versions/v2_4` | Path to the Chester agent directory |
| `--stockfish` | auto-detected | Path to Stockfish binary (checks `eval_tool/stockfish/` then `PATH`) |
| `--elo` | `1950` | Stockfish calibrated Elo rating (e.g. 1800, 1950, 2100) |
| `--games` | `10` | Total games to play (pairs of openings with swapped colors) |
| `--base-ms` | `5000` | Base time control in milliseconds (default 5000ms = 5s) |
| `--inc-ms` | `100` | Increment per move in milliseconds (default 100ms = 0.1s) |
| `--depth` | `14` | Stockfish search depth for post-game blunder analysis |
| `--blunder-threshold` | `100` | Centipawn evaluation drop to classify as a blunder (default 100 cp) |

---

## 3. Viewing the Reports

After every run, the tool outputs:
1. **Markdown Report**: Saved to [`eval_tool/reports/latest_report.md`](file:///C:/Users/otto/Documents/GitHub/chester/eval_tool/reports/latest_report.md) (and timestamped copies).
   * **Summary Table**: Lists every mistake and blunder sorted by worst evaluation drop.
   * **1-Click Lichess Link**: Click any move to open Lichess analysis on that exact position with the engine board ready.
   * **Best Move & PV**: Shows what Stockfish wanted to play and why.
2. **EPD Test Suite**: Saved to [`eval_tool/reports/blunders.epd`](file:///C:/Users/otto/Documents/GitHub/chester/eval_tool/reports/blunders.epd).

---

## 4. Running Regression Tests on Harvested Blunders

Once blunders have been harvested, you can test if code changes (like evaluation tweaks or search fixes) solve them **without playing full games**:

```bash
# Tests Chester on all positions in blunders.epd (2 seconds per position)
python -m eval_tool.test_blunders

# Test with a 1-second budget per position
python -m eval_tool.test_blunders --budget-ms 1000
```
It outputs:
```
[ 1/12] Round29_Move43_PassedPawnTrap -> PASS [OK] (played: c5f5 , best: c5f5 ) in 340ms
[ 2/12] G2_m24_BLUNDER                 -> FAIL [X ] (played: a3c4 , best: a3b5 ) in 410ms
...
Results: 10/12 Passed (83.3%)
```
