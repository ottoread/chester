"""Formats match results and harvested blunders into Markdown and EPD test suites."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from eval_tool.blunder_analyzer import BlunderRecord

_REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def format_cp(cp: int | None) -> str:
    if cp is None:
        return "N/A"
    if abs(cp) >= 29000:
        mate_in = (30000 - abs(cp)) // 100
        return f"+M{mate_in}" if cp > 0 else f"-M{mate_in}"
    return f"{cp / 100:+.2f}"


def generate_report(
    agent_name: str,
    opponent_name: str,
    target_elo: int,
    wins: int,
    draws: int,
    losses: int,
    blunders: list[BlunderRecord],
    total_moves: int,
    pgns: list[str] | None = None,
) -> Path:
    """Write markdown analysis report and return the report path."""
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = _REPORTS_DIR / f"report_{timestamp}.md"
    latest_file = _REPORTS_DIR / "latest_report.md"
    epd_file = _REPORTS_DIR / "blunders.epd"
    json_file = _REPORTS_DIR / "blunders.json"

    total_games = wins + draws + losses
    score = (wins + 0.5 * draws) / max(1, total_games)
    total_blunders = sum(1 for b in blunders if b.severity == "BLUNDER")
    total_mistakes = sum(1 for b in blunders if b.severity == "MISTAKE")

    lines: list[str] = [
        f"# Evaluation Report: {agent_name} vs {opponent_name} ({target_elo} Elo)",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Match Score:** +{wins} ={draws} -{losses} ({score:.1%}) over {total_games} games  ",
        f"**Total Agent Moves Analyzed:** {total_moves}  ",
        f"**Blunders ($\\ge 100$ cp drop):** {total_blunders}  ",
        f"**Mistakes ($60–99$ cp drop):** {total_mistakes}  ",
        "",
        "---",
        "",
        "## Blunder Summary Table",
        "",
    ]

    if not blunders:
        lines.append("*No blunders detected! Excellent performance across all games.*")
    else:
        # Sort blunders by swing descending (worst first)
        sorted_blunders = sorted(blunders, key=lambda b: b.swing_cp, reverse=True)

        lines.extend(
            [
                "| # | Game | Move | Side | Played | Best | Eval Drop | Severity | Lichess Link |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for i, b in enumerate(sorted_blunders, 1):
            before_s = format_cp(b.eval_before_cp)
            after_s = format_cp(b.eval_after_cp)
            drop_s = f"-{b.swing_cp / 100:.2f}"
            link_md = f"[Analyze on Lichess]({b.lichess_url})"
            lines.append(
                f"| {i} | #{b.game_id} | {b.move_number} | {b.side} | `{b.played_move}` | **`{b.best_move}`** | {before_s} $\\to$ {after_s} ({drop_s}) | **{b.severity}** | {link_md} |"
            )

        lines.extend(["", "---", "", "## Detailed Blunder Breakdown", ""])

        for i, b in enumerate(sorted_blunders, 1):
            before_s = format_cp(b.eval_before_cp)
            after_s = format_cp(b.eval_after_cp)
            pv_str = " ".join(b.pv_uci) if b.pv_uci else "N/A"
            lines.extend(
                [
                    f"### #{i}: Game {b.game_id} — Move {b.move_number} ({b.side})",
                    f"- **Severity:** `{b.severity}` (dropped {b.swing_cp / 100:.2f} pawns: {before_s} $\\to$ {after_s})",
                    f"- **Played Move:** `{b.played_move}`",
                    f"- **Stockfish Best Move:** **`{b.best_move}`**",
                    f"- **Stockfish Line:** `{pv_str}`",
                    f"- **[Click to Open in Lichess Analysis]({b.lichess_url})**",
                    "- **FEN:**",
                    f"  ```text\n  {b.fen}\n  ```",
                    "",
                ]
            )

    if pgns:
        lines.extend(["---", "", "## Game PGNs (for Lichess Import)", ""])
        for idx, pgn in enumerate(pgns, 1):
            lines.extend(
                [
                    f"<details><summary><b>Game #{idx} PGN (Click to expand)</b></summary>",
                    "",
                    "```pgn",
                    pgn,
                    "```",
                    "",
                    f"[Import to Lichess](https://lichess.org/paste)",
                    "",
                    "</details>",
                    "",
                ]
            )

    content = "\n".join(lines)
    report_file.write_text(content, encoding="utf-8")
    latest_file.write_text(content, encoding="utf-8")

    # Save to EPD file for automated regression testing
    epd_lines: list[str] = []
    for b in blunders:
        epd_lines.append(f"{b.fen} bm {b.best_move}; id \"G{b.game_id}_m{b.move_number}_{b.severity}\";")
    epd_file.write_text("\n".join(epd_lines), encoding="utf-8")

    # Save JSON data
    raw_data = [
        {
            "game_id": b.game_id,
            "move": b.move_number,
            "side": b.side,
            "fen": b.fen,
            "played": b.played_move,
            "best": b.best_move,
            "swing_cp": b.swing_cp,
            "severity": b.severity,
        }
        for b in blunders
    ]
    json_file.write_text(json.dumps(raw_data, indent=2), encoding="utf-8")

    return report_file
