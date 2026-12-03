"""Game review: find critical moments and explain them with verified facts.

A *critical moment* is a move after which the mover's winning chances drop by at
least ``threshold`` percentage points compared with the engine's best move.

The explanation compares two lines from the position before the move:

* the *played line*: the move played, then the engine's best play for both sides;
* the *best line*: the engine's principal variation.

Each line is followed for a few moves (longer while captures or checks continue),
and the rule-based concept checkers are run on both end positions. Facts that
appear only at the end of the played line and are bad for the mover are what the
move *allowed*; facts that appear only at the end of the best line and are good
for the mover are what it *missed*. Every fact comes from a checker, so it is true
of the position it describes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess
import chess.pgn

from .concepts import CONCEPTS, PIECE_VALUES, Fact, color_name, find_facts
from .engine import Analysis, Engine

CLASSIFICATIONS = ((30.0, "blunder"), (20.0, "mistake"), (10.0, "inaccuracy"))

_CATEGORY_ORDER = {"tactics": 0, "king safety": 1, "development": 2, "squares": 3,
                   "pawn structure": 4, "pieces": 5, "plans": 6}


def classify(loss: float) -> str:
    for threshold, name in CLASSIFICATIONS:
        if loss >= threshold:
            return name
    return "ok"


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Material of ``color`` minus material of the opponent, in pawns."""
    total = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        total += value if piece.color == color else -value
    return total


def move_label(board: chess.Board, move: chess.Move) -> str:
    """Move in SAN with its number, e.g. ``12. Nf3`` or ``12... Nf6``."""
    dots = "." if board.turn == chess.WHITE else "..."
    return f"{board.fullmove_number}{dots} {board.san(move)}"


def play_line(board: chess.Board, moves: list[chess.Move], horizon: int = 4,
              extension: int = 4) -> tuple[chess.Board, list[str]]:
    """Play ``moves`` from ``board`` for ``horizon`` plies, longer while captures or checks continue.

    Returns the final board and the moves in SAN. Stops early at an illegal move.
    """
    current = board.copy(stack=False)
    sans: list[str] = []
    last_forcing = False
    for i, move in enumerate(moves):
        if i >= horizon and (not last_forcing or i >= horizon + extension):
            break
        if move not in current.legal_moves:
            break
        last_forcing = current.is_capture(move) or current.gives_check(move)
        sans.append(current.san(move))
        current.push(move)
    return current, sans


def describe_move(board: chess.Board, move: chess.Move) -> str:
    """Short factual description of a move: captures, checks and forks it creates."""
    san = board.san(move)
    parts = []
    if board.is_capture(move):
        captured = "pawn" if board.is_en_passant(move) else chess.piece_name(board.piece_type_at(move.to_square))
        parts.append(f"capturing the {captured} on {chess.square_name(move.to_square)}")
    if board.gives_check(move):
        parts.append("giving check")
    after = board.copy(stack=False)
    after.push(move)
    for fact in find_facts(after, colors=(board.turn,), concepts=("fork",)):
        if fact.squares[0] == chess.square_name(move.to_square):
            parts.append("forking " + " and ".join(
                f"the {chess.piece_name(after.piece_type_at(chess.parse_square(sq)))} on {sq}"
                for sq in fact.squares[1:]))
    if not parts:
        return san
    if len(parts) > 1:
        return f"{san}, {', '.join(parts[:-1])} and {parts[-1]}"
    return f"{san}, {parts[0]}"


def _fact_order(fact: Fact) -> int:
    return _CATEGORY_ORDER.get(CONCEPTS[fact.concept].category, 99)


def _touched_squares(end: chess.Board) -> set[str]:
    """Squares the moves of a line came from or went to (``end`` must hold the line in its move stack)."""
    names = set()
    for move in end.move_stack:
        names.add(chess.square_name(move.from_square))
        names.add(chess.square_name(move.to_square))
    return names


def compare_facts(before: chess.Board, played_end: chess.Board, best_end: chess.Board, mover: chess.Color,
                  limit: int = 3) -> tuple[list[Fact], list[Fact]]:
    """Facts the played line allowed (bad for mover) and the best line would have given (good for mover).

    A fact counts only if it is *new*: absent before the move and absent at the end of the other
    line. Facts on squares the line itself touched come first, then by category.
    """
    existing = {f.key for f in find_facts(before)}
    played = {f.key: f for f in find_facts(played_end)}
    best = {f.key: f for f in find_facts(best_end)}

    def select(facts: dict, other: dict, end: chess.Board, good_for_mover: bool) -> list[Fact]:
        touched = _touched_squares(end)
        new = [f for k, f in facts.items()
               if k not in other and k not in existing and (f.beneficiary == mover) == good_for_mover]
        return sorted(new, key=lambda f: (not touched.intersection(f.squares), _fact_order(f)))[:limit]

    return select(played, best, played_end, False), select(best, played, best_end, True)


@dataclass
class Moment:
    ply: int
    color: chess.Color
    fen_before: str
    played: str
    best: str
    win_before: float
    win_after: float
    played_line: list[str]
    best_line: list[str]
    mate_allowed: int | None = None
    material_swing: int = 0
    threat: str | None = None
    allowed: list[Fact] = field(default_factory=list)
    missed: list[Fact] = field(default_factory=list)

    @property
    def loss(self) -> float:
        return self.win_before - self.win_after

    @property
    def classification(self) -> str:
        return classify(self.loss)

    def explanation(self) -> str:
        who = color_name(self.color)
        article = "an" if self.classification[0] in "aeiou" else "a"
        sentences = [
            f"{self.played} was {article} {self.classification}: {who}'s winning chances went from "
            f"{self.win_before:.0f}% to {self.win_after:.0f}%."
        ]
        if self.mate_allowed is not None:
            sentences.append(f"It allows mate in {self.mate_allowed}: {' '.join(self.played_line[1:])}.")
        elif self.threat:
            sentences.append(f"The strongest reply is {self.threat}.")
        if self.material_swing >= 2:
            sentences.append(
                f"After {' '.join(self.played_line)}, {who} is {self.material_swing} points of material "
                f"worse off than in the best line."
            )
        if self.allowed:
            sentences.append("It allowed: " + "; ".join(f.text for f in self.allowed) + ".")
        sentences.append(f"Better was {self.best} ({' '.join(self.best_line)}).")
        if self.missed:
            sentences.append("That line would have given: " + "; ".join(f.text for f in self.missed) + ".")
        return " ".join(sentences)

    def to_dict(self) -> dict:
        return {
            "ply": self.ply,
            "color": chess.COLOR_NAMES[self.color],
            "fen_before": self.fen_before,
            "played": self.played,
            "best": self.best,
            "win_before": round(self.win_before, 1),
            "win_after": round(self.win_after, 1),
            "classification": self.classification,
            "played_line": self.played_line,
            "best_line": self.best_line,
            "mate_allowed": self.mate_allowed,
            "material_swing": self.material_swing,
            "threat": self.threat,
            "allowed": [f.to_dict() for f in self.allowed],
            "missed": [f.to_dict() for f in self.missed],
            "explanation": self.explanation(),
        }


@dataclass
class GameReview:
    headers: dict[str, str]
    player: chess.Color | None
    moments: list[Moment]

    def title(self) -> str:
        h = self.headers
        return f"{h.get('White', '?')} vs {h.get('Black', '?')} ({h.get('Result', '*')})"

    def to_dict(self) -> dict:
        return {
            "headers": self.headers,
            "player": None if self.player is None else chess.COLOR_NAMES[self.player],
            "moments": [m.to_dict() for m in self.moments],
        }


def evaluate(engine: Engine, board: chess.Board) -> Analysis:
    """Engine analysis, with finished games handled without the engine."""
    if board.is_checkmate():
        return Analysis(mate=0)
    if board.is_game_over():
        return Analysis(cp=0)
    return engine.analyse(board)


def select_moments(moments: list[Moment], max_moments: int | None) -> list[Moment]:
    """The ``max_moments`` largest losses, kept in game order."""
    if max_moments is None or len(moments) <= max_moments:
        return moments
    keep = sorted(moments, key=lambda m: m.loss, reverse=True)[:max_moments]
    return sorted(keep, key=lambda m: m.ply)


def review_game(game: chess.pgn.Game, engine: Engine, player: chess.Color | None = None,
                threshold: float = 10.0, horizon: int = 4, max_moments: int | None = None) -> GameReview:
    """Find and explain the critical moments of ``game`` (only ``player``'s moves if given).

    With ``max_moments``, only the largest losses are explained, in game order.
    """
    boards = [game.board()]
    moves = list(game.mainline_moves())
    for move in moves:
        nxt = boards[-1].copy(stack=False)
        nxt.push(move)
        boards.append(nxt)

    cache: dict[int, Analysis] = {}

    def analysis(i: int) -> Analysis:
        if i not in cache:
            cache[i] = evaluate(engine, boards[i])
        return cache[i]

    moments = []
    for i, move in enumerate(moves):
        before = boards[i]
        mover = before.turn
        if player is not None and mover != player:
            continue
        a_before, a_after = analysis(i), analysis(i + 1)
        win_before = a_before.win_percent()
        win_after = 100.0 - a_after.win_percent()
        if win_before - win_after < threshold or not a_before.pv or a_before.pv[0] == move:
            continue
        best_move = a_before.pv[0]
        played_end, played_line = play_line(before, [move, *a_after.pv], horizon)
        best_end, best_line = play_line(before, list(a_before.pv), horizon)
        allowed, missed = compare_facts(before, played_end, best_end, mover)
        reply = a_after.pv[0] if a_after.pv else None
        threat = describe_move(boards[i + 1], reply) if reply is not None and reply in boards[i + 1].legal_moves else None
        mate_allowed = a_after.mate if a_after.mate is not None and a_after.mate > 0 else None
        swing = material_balance(best_end, mover) - material_balance(played_end, mover)
        moments.append(Moment(
            ply=i,
            color=mover,
            fen_before=before.fen(),
            played=move_label(before, move),
            best=move_label(before, best_move),
            win_before=win_before,
            win_after=win_after,
            played_line=played_line,
            best_line=best_line,
            mate_allowed=mate_allowed,
            material_swing=max(swing, 0),
            threat=threat,
            allowed=allowed,
            missed=missed,
        ))
    return GameReview(headers=dict(game.headers), player=player, moments=select_moments(moments, max_moments))
