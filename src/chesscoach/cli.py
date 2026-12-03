"""Command-line interface: ``chesscoach review | facts | concepts | extract``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess

from .concepts import VOCABULARY, color_name, find_facts
from .engine import EngineNotFound, StockfishEngine
from .extract import AnthropicLLM, extract_file
from .games import fetch_lichess_games, player_color, read_pgn_file
from .review import review_game


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chesscoach",
                                     description="Explain chess games in human concepts.")
    sub = parser.add_subparsers(dest="command", required=True)

    review = sub.add_parser("review", help="Find and explain the critical moments of games.")
    source = review.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path, help="PGN file with one or more games.")
    source.add_argument("--lichess", metavar="USERNAME", help="Fetch recent games of a Lichess user.")
    review.add_argument("--player", help="Only review this player's moves (name as in the PGN). "
                                         "Defaults to the Lichess username.")
    review.add_argument("--max-games", type=int, default=5)
    review.add_argument("--depth", type=int, default=16, help="Stockfish search depth.")
    review.add_argument("--threshold", type=float, default=10.0,
                        help="Minimum drop in winning chances, in percentage points.")
    review.add_argument("--engine", help="Path to Stockfish (default: $STOCKFISH_PATH or on PATH).")
    review.add_argument("--json", action="store_true", help="Print JSON instead of text.")

    facts = sub.add_parser("facts", help="List the rule-checked concepts present in a position.")
    facts.add_argument("fen", help="Position in FEN, in quotes.")

    sub.add_parser("concepts", help="List the concept vocabulary.")

    extract = sub.add_parser("extract", help="Label commentary with concepts using an LLM and keep "
                                             "only labels that check out on the board.")
    extract.add_argument("input", type=Path, help="JSONL file: fen, optional move, comment per line.")
    extract.add_argument("output", type=Path, help="Where to write the labelled JSONL.")
    extract.add_argument("--model", help="Model name (default: $CHESSCOACH_MODEL or a Claude Sonnet model).")
    extract.add_argument("--limit", type=int, help="Only label the first N comments.")
    return parser


def _cmd_review(args: argparse.Namespace) -> int:
    if args.pgn:
        games = read_pgn_file(args.pgn)[: args.max_games]
        player_name = args.player
    else:
        games = fetch_lichess_games(args.lichess, max_games=args.max_games)
        player_name = args.player or args.lichess
    if not games:
        print("No games found.", file=sys.stderr)
        return 1
    reviews = []
    with StockfishEngine(args.engine, depth=args.depth) as engine:
        for game in games:
            color = player_color(game, player_name) if player_name else None
            if player_name and color is None:
                print(f"Skipping a game without {player_name}.", file=sys.stderr)
                continue
            review = review_game(game, engine, player=color, threshold=args.threshold)
            reviews.append(review)
            if not args.json:
                _print_review(review)
    if args.json:
        print(json.dumps([r.to_dict() for r in reviews], indent=2))
    return 0


def _print_review(review) -> None:
    print(f"\n== {review.title()} ==")
    if review.player is not None:
        print(f"Reviewing {color_name(review.player)}'s moves.")
    if not review.moments:
        print("No critical moments found.")
    for moment in review.moments:
        print(f"\n{moment.played}: {moment.classification} "
              f"({moment.win_before:.0f}% -> {moment.win_after:.0f}%)")
        print(f"  {moment.explanation()}")


def _cmd_facts(args: argparse.Namespace) -> int:
    board = chess.Board(args.fen)
    facts = find_facts(board)
    if not facts:
        print("No rule-checked concepts found.")
    for fact in facts:
        print(f"- [{fact.concept}] {fact.text}")
    return 0


def _cmd_concepts(_: argparse.Namespace) -> int:
    for concept in VOCABULARY:
        rule = "rule" if concept.checkable else "no rule"
        print(f"{concept.id:22} {concept.category:15} ({rule}) {concept.description}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    counts = extract_file(args.input, args.output, AnthropicLLM(model=args.model), limit=args.limit)
    print(f"Labelled {counts['comments']} comments: {counts['verified']} labels verified, "
          f"{counts['unchecked']} without a rule, {counts['dropped']} dropped, {counts['errors']} errors.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    commands = {"review": _cmd_review, "facts": _cmd_facts, "concepts": _cmd_concepts, "extract": _cmd_extract}
    try:
        return commands[args.command](args)
    except EngineNotFound as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
