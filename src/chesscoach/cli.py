"""Command-line interface: ``chesscoach review | facts | concepts | extract``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import chess

from .concepts import VOCABULARY, color_name, find_facts
from .data import comments_from_games, fetch_lichess_studies, fetch_lichess_study
from .engine import EngineNotFound, StockfishEngine
from .extract import EXTRACTION_MODEL, candidate_concepts, extract_file
from .games import PlayerNotFound, fetch_chesscom_games, fetch_lichess_games, player_color, read_pgn_file
from .llm import MissingAPIKey, make_llm
from .narrate import NARRATION_MODEL, narrate
from .review import review_game
from .story import game_summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chesscoach",
                                     description="Explain chess games in human concepts.")
    sub = parser.add_subparsers(dest="command", required=True)

    review = sub.add_parser("review", help="Find and explain the critical moments of games.")
    source = review.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path, help="PGN file with one or more games.")
    source.add_argument("--lichess", metavar="USERNAME", help="Fetch recent games of a Lichess user.")
    source.add_argument("--chesscom", metavar="USERNAME", help="Fetch recent games of a Chess.com user.")
    review.add_argument("--player", help="Only review this player's moves (name as in the PGN). "
                                         "Defaults to the Lichess or Chess.com username.")
    review.add_argument("--max-games", type=int, default=5)
    review.add_argument("--depth", type=int, default=16, help="Stockfish search depth.")
    review.add_argument("--threshold", type=float, default=10.0,
                        help="Minimum drop in winning chances, in percentage points.")
    review.add_argument("--engine", help="Path to Stockfish (default: $STOCKFISH_PATH or on PATH).")
    review.add_argument("--max-moments", type=int, default=5,
                        help="Explain at most this many moments per game, the largest losses (default 5).")
    review.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    review.add_argument("--narrate", action="store_true",
                        help="Commentary written by an LLM and checked against the evidence "
                             "(needs ANTHROPIC_API_KEY).")
    review.add_argument("--model", help=f"Model for --narrate (default with the Anthropic API: {NARRATION_MODEL}).")
    review.add_argument("--llm-url", help="Use an open-weight model on an OpenAI-compatible server, e.g. http://localhost:11434/v1 for Ollama "
                             "(default: $CHESSCOACH_LLM_URL; otherwise the Anthropic API).")

    facts = sub.add_parser("facts", help="List the rule-checked concepts present in a position.")
    facts.add_argument("fen", help="Position in FEN, in quotes.")

    sub.add_parser("concepts", help="List the concept vocabulary.")

    candidates = sub.add_parser("candidates", help="Recurring commentary phrases outside the vocabulary: "
                                                    "candidates for new concepts.")
    candidates.add_argument("labelled", type=Path, help="Output of `chesscoach extract`.")
    candidates.add_argument("--min-count", type=int, default=2)

    comments = sub.add_parser("comments", help="Extract human commentary from annotated PGNs into JSONL "
                                                "(input for `chesscoach extract`).")
    comment_source = comments.add_mutually_exclusive_group(required=True)
    comment_source.add_argument("--pgn", type=Path, help="Annotated PGN file.")
    comment_source.add_argument("--lichess-studies", metavar="USERNAME", help="All public studies of a Lichess user.")
    comment_source.add_argument("--study", metavar="STUDY_ID", help="One Lichess study (8-character id from its URL).")
    comments.add_argument("output", type=Path, help="Where to write the JSONL (appends if it exists).")
    comments.add_argument("--min-length", type=int, default=15, help="Skip comments shorter than this.")

    extract = sub.add_parser("extract", help="Label commentary with concepts using an LLM and keep "
                                             "only labels that check out on the board.")
    extract.add_argument("input", type=Path, help="JSONL file: fen, optional move, comment per line.")
    extract.add_argument("output", type=Path, help="Where to write the labelled JSONL.")
    extract.add_argument("--model", help=f"Model name (default with the Anthropic API: {EXTRACTION_MODEL}).")
    extract.add_argument("--llm-url", help="Use an open-weight model on an OpenAI-compatible server, e.g. http://localhost:11434/v1 for Ollama "
                             "(default: $CHESSCOACH_LLM_URL; otherwise the Anthropic API).")
    extract.add_argument("--limit", type=int, help="Only label the first N comments.")
    return parser


class MissingModel(RuntimeError):
    pass


def _llm(args: argparse.Namespace, anthropic_default: str):
    """The LLM client for this command: an open model if --llm-url is given, else the Anthropic API."""
    url = args.llm_url or os.environ.get("CHESSCOACH_LLM_URL")
    if url and not args.model:
        raise MissingModel("With --llm-url, also give --model (the model's name on that server, "
                           "e.g. qwen2.5:7b-instruct for Ollama).")
    return make_llm(args.model or anthropic_default, llm_url=url)


def _cmd_review(args: argparse.Namespace) -> int:
    if args.pgn:
        games = read_pgn_file(args.pgn)[: args.max_games]
        player_name = args.player
    elif args.lichess:
        games = fetch_lichess_games(args.lichess, max_games=args.max_games)
        player_name = args.player or args.lichess
    else:
        games = fetch_chesscom_games(args.chesscom, max_games=args.max_games)
        player_name = args.player or args.chesscom
    if not games:
        print("No games found.", file=sys.stderr)
        return 1
    llm = _llm(args, NARRATION_MODEL) if args.narrate else None
    reviews = []
    with StockfishEngine(args.engine, depth=args.depth) as engine:
        for game in games:
            color = player_color(game, player_name) if player_name else None
            if player_name and color is None:
                print(f"Skipping a game without {player_name}.", file=sys.stderr)
                continue
            review = review_game(game, engine, player=color, threshold=args.threshold,
                                 max_moments=args.max_moments)
            narrations = [narrate(m, llm) for m in review.moments] if llm else None
            reviews.append((review, narrations))
            if not args.json:
                _print_review(review, narrations)
    if args.json:
        print(json.dumps([_review_json(r, n) for r, n in reviews], indent=2))
    return 0


def _review_json(review, narrations) -> dict:
    data = review.to_dict()
    if narrations:
        for moment, narration in zip(data["moments"], narrations):
            moment["narration"] = narration.text
            moment["narration_fallback"] = narration.fallback
    return data


def _print_review(review, narrations=None) -> None:
    print(f"\n== {review.title()} ==")
    print(game_summary(review))
    if review.player is not None:
        print(f"Reviewing {color_name(review.player)}'s moves.")
    if not review.moments:
        print("No critical moments found.")
    for i, moment in enumerate(review.moments):
        print(f"\n{moment.played}: {moment.classification} "
              f"({moment.win_before:.0f}% -> {moment.win_after:.0f}%)")
        text = narrations[i].text if narrations else moment.explanation()
        print(f"  {text}")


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


def _cmd_candidates(args: argparse.Namespace) -> int:
    found = candidate_concepts(args.labelled, min_count=args.min_count)
    if not found:
        print("No recurring phrases outside the vocabulary yet.")
    for phrase, count in found:
        print(f"{count:5}  {phrase}")
    return 0


def _cmd_comments(args: argparse.Namespace) -> int:
    if args.pgn:
        games = read_pgn_file(args.pgn)
    elif args.lichess_studies:
        games = fetch_lichess_studies(args.lichess_studies)
    else:
        games = fetch_lichess_study(args.study)
    rows = comments_from_games(games, min_length=args.min_length)
    with open(args.output, "a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} comments from {len(games)} games or chapters to {args.output}.")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    counts = extract_file(args.input, args.output, _llm(args, EXTRACTION_MODEL), limit=args.limit)
    print(f"Labelled {counts['comments']} comments: {counts['verified']} labels verified, "
          f"{counts['unchecked']} without a rule, {counts['dropped']} dropped, {counts['errors']} errors.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    commands = {"review": _cmd_review, "facts": _cmd_facts, "concepts": _cmd_concepts,
                "candidates": _cmd_candidates, "comments": _cmd_comments, "extract": _cmd_extract}
    try:
        return commands[args.command](args)
    except (EngineNotFound, MissingAPIKey, MissingModel, PlayerNotFound) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
