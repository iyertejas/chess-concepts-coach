"""Explanations that read like a commentator, built by rules from the evidence.

Every critical moment is told as one of four stories, with the point first:

* **mate**: the move walks into a forced mate, or misses one;
* **material**: the move lets the opponent win material (which pieces fall, in which order);
* **missed tactic**: the best move would have won material;
* **positional**: neither; the checked concept facts carry the explanation.

Evaluations become words ("slightly better", "clearly worse"), the move gets a
conventional mark (?!, ?, ??), duplicate facts are merged, and the better move gets a
short reason. Phrasings vary between moments but are deterministic for a position.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import chess

from .concepts import CONCEPTS, Fact, color_name

MARKS = {"blunder": "??", "mistake": "?", "inaccuracy": "?!"}

AMOUNTS = {1: "a pawn", 2: "two pawns", 3: "a piece", 4: "a piece and a pawn", 5: "a rook",
           6: "a rook and a pawn", 9: "the queen"}


def standing(win_percent: float) -> str:
    """A human verdict for winning chances (0 to 100) from one side's point of view."""
    if win_percent >= 90:
        return "winning"
    if win_percent >= 70:
        return "clearly better"
    if win_percent >= 55:
        return "slightly better"
    if win_percent > 45:
        return "about equal"
    if win_percent > 30:
        return "slightly worse"
    if win_percent > 10:
        return "clearly worse"
    return "lost"


def amount(points: int) -> str:
    return AMOUNTS.get(points, f"material worth {points} pawns")


def _pick(options: list[str], key: str) -> str:
    """One of ``options``, chosen by a hash of ``key`` so the same position always reads the same."""
    index = int(hashlib.md5(key.encode()).hexdigest(), 16) % len(options)
    return options[index]


def numbered(board: chess.Board, sans: list[str]) -> str:
    """A line in SAN with move numbers, e.g. ``19...Qxc2 20. Na3 Qxb2``."""
    current = board.copy(stack=False)
    parts = []
    for i, san in enumerate(sans):
        try:
            move = current.parse_san(san)
        except ValueError:
            break
        if current.turn == chess.WHITE:
            parts.append(f"{current.fullmove_number}. {san}")
        elif i == 0:
            parts.append(f"{current.fullmove_number}...{san}")
        else:
            parts.append(san)
        current.push(move)
    return " ".join(parts)


@dataclass
class Capture:
    by: chess.Color
    piece: int
    square: str
    ply: int


def captures_in_line(board: chess.Board, sans: list[str]) -> list[Capture]:
    current = board.copy(stack=False)
    found = []
    for ply, san in enumerate(sans):
        try:
            move = current.parse_san(san)
        except ValueError:
            break
        if current.is_capture(move):
            piece = chess.PAWN if current.is_en_passant(move) else current.piece_type_at(move.to_square)
            found.append(Capture(current.turn, piece, chess.square_name(move.to_square), ply))
        current.push(move)
    return found


def _describe_captures(captures: list[Capture]) -> str:
    """'the pawns on c2 and b2' or 'the knight on e5 and then the pawn on f7'."""
    if len({c.piece for c in captures}) == 1 and len(captures) > 1:
        name = chess.piece_name(captures[0].piece) + "s"
        squares = [c.square for c in captures]
        return f"the {name} on {', '.join(squares[:-1])} and {squares[-1]}"
    parts = [f"the {chess.piece_name(c.piece)} on {c.square}" for c in captures]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and then " + parts[-1]


def net_exchange(losses: list[Capture], gains: list[Capture]) -> tuple[list[str], list[Capture], list[Capture]]:
    """Cancel captures of equal piece types (trades) between the two sides.

    Returns the names of traded piece types, and what each side really lost and won.
    """
    lost, won, traded = list(losses), list(gains), []
    for capture in list(lost):
        match = next((g for g in won if g.piece == capture.piece), None)
        if match is not None:
            lost.remove(capture)
            won.remove(match)
            traded.append(chess.piece_name(capture.piece))
    return traded, lost, won


def _describe_exchange(board: chess.Board, played_line: list[str]) -> str:
    """What the opponent wins in the played line, net of trades, e.g. 'wins the rook on h7 for a pawn'."""
    mover = board.turn
    captures = captures_in_line(board, played_line)
    traded, lost, won = net_exchange([c for c in captures if c.by != mover], [c for c in captures if c.by == mover])
    prefix = ""
    if traded:
        names = sorted(set(traded))
        prefix = f"after the {' and '.join(n + 's' for n in names)} come off, "
    text = f"{prefix}wins {_describe_captures(lost)}" if lost else "wins material"
    if won:
        text += " for " + " and ".join(f"a {chess.piece_name(c.piece)}" for c in won)
    return text


def _why_material_falls(board: chess.Board, move: chess.Move, first: Capture) -> str:
    """Why the opponent's first capture works: a defender left, or the moved piece is exposed."""
    target = chess.parse_square(first.square)
    after = board.copy(stack=False)
    after.push(move)
    if target == move.to_square:
        return f"puts the {chess.piece_name(first.piece)} on {first.square} where it can be taken"
    if board.attackers(board.turn, target) and not after.attackers(board.turn, target):
        return f"leaves the {chess.piece_name(first.piece)} on {first.square} unprotected"
    return f"allows the {chess.piece_name(first.piece)} on {first.square} to fall"


def merge_facts(facts: list[Fact]) -> list[Fact]:
    """Drop a weak square when the same square is listed as the opponent's outpost (same idea, said twice)."""
    outposts = {(f.squares[0], f.color) for f in facts if f.concept == "outpost"}
    return [f for f in facts
            if not (f.concept == "weak_square" and (f.squares[0], not f.color) in outposts)]


def _best_reason(board: chess.Board, best_line: list[str], story: str, gains: list[Capture]) -> str:
    if story == "missed" and gains:
        return f"winning {_describe_captures(gains)}"
    if story == "material":
        reason = "keeping everything protected"
    else:
        reason = ""
    try:
        first = board.parse_san(best_line[0])
    except (ValueError, IndexError):
        return reason
    if board.gives_check(first) and not reason:
        reason = "with check"
    follow_up = [san for i, san in enumerate(best_line[1:], start=1) if i % 2 == 0]  # mover's next moves
    if follow_up and not reason:
        reason = f"with {follow_up[0]} to follow"
    elif follow_up:
        reason += f", with {follow_up[0]} to follow"
    return reason


def tell(moment) -> str:
    """The commentator-style explanation of a critical moment (a :class:`chesscoach.review.Moment`)."""
    board = chess.Board(moment.fen_before)
    mover = board.turn
    who, them = color_name(mover), color_name(not mover)
    played_san = moment.played_line[0] if moment.played_line else moment.played.split()[-1]
    move = board.parse_san(played_san)
    label = (numbered(board, [played_san]) or moment.played) + MARKS.get(moment.classification, "")
    best_label = moment.best
    before, after = standing(moment.win_before), standing(moment.win_after)
    swing = (f"{who} goes from {before} to {after}" if before != after
             else f"{who}'s chances drop sharply")
    key = moment.fen_before

    losses = [c for c in captures_in_line(board, moment.played_line) if c.by != mover]
    gains = [c for c in captures_in_line(board, moment.best_line) if c.by == mover]
    mate_missed = getattr(moment, "mate_missed", None)

    if moment.mate_allowed is not None:
        after_move = board.copy(stack=False)
        after_move.push(move)
        mate_line = numbered(after_move, moment.played_line[1:])
        opener = _pick([f"{label} walks straight into mate", f"{label} allows a forced mate",
                        f"After {label} there is no defence against mate"], key)
        sentences = [f"{opener}: {mate_line}."]
        story = "mate"
    elif mate_missed is not None:
        sentences = [f"{label} misses a forced mate: {numbered(board, moment.best_line)}."]
        story = "missed"
    elif moment.material_swing >= 1 and losses:
        why = _why_material_falls(board, move, losses[0])
        exchange = _describe_exchange(board, moment.played_line)
        sentences = [f"{label} {why}.",
                     f"{them} {exchange[0].lower() + exchange[1:]}: {numbered(board, moment.played_line)}.",
                     f"{swing}."]
        story = "material"
    elif moment.material_swing >= 1 and gains:
        sentences = [f"{label} misses a tactic.",
                     f"{swing}."]
        story = "missed"
    else:
        facts = merge_facts(moment.allowed)[:2]
        if facts:
            consequence = "; ".join(f.text for f in facts)
            tactical = any(CONCEPTS[f.concept].category == "tactics" for f in facts)
            opener = (_pick(["runs into a tactical problem", "lets a tactic in"], key) if tactical else
                      _pick(["changes the character of the position", "is a strategic slip",
                             "lets the position drift"], key))
            sentences = [f"{label} {opener}: {consequence}.", f"{swing}."]
        else:
            sentences = [f"{label} looks harmless, but {swing}.",
                         f"The engine line shows why: {numbered(board, moment.played_line)}."]
        story = "positional"

    reason = _best_reason(board, moment.best_line, story, gains)
    better = _pick(["Instead,", "Better was", "The right idea was"], key + "best")
    best_sentence = f"{better} {best_label}" + (f", {reason}" if reason else "") + "."
    sentences.append(best_sentence)
    if story == "positional":
        good = merge_facts(moment.missed)[:1]
        if good:
            sentences.append(f"That would have given: {good[0].text}.")
    return " ".join(sentences)


def game_summary(review) -> str:
    """One line on the game: players, opening, the decisive moment and the result."""
    h = review.headers

    def player(side: str) -> str:
        elo = h.get(f"{side}Elo")
        return f"{h.get(side, '?')}" + (f" ({elo})" if elo and elo != "?" else "")

    parts = [f"{player('White')} vs {player('Black')}"]
    if h.get("Opening") and h["Opening"] != "?":
        parts[0] += f", {h['Opening']}"
    parts[0] += "."
    if review.moments:
        decisive = max(review.moments, key=lambda m: m.loss)
        board = chess.Board(decisive.fen_before)
        san = decisive.played_line[0] if decisive.played_line else decisive.played.split()[-1]
        parts.append(f"The turning point was {numbered(board, [san])}{MARKS.get(decisive.classification, '')}.")
    result = {"1-0": "White won.", "0-1": "Black won.", "1/2-1/2": "Drawn."}.get(h.get("Result", ""), "")
    if result:
        parts.append(result)
    return " ".join(parts)
