"""Commentary for critical moments, written by an LLM and checked against the evidence.

The review computes the evidence: engine lines, winning chances and rule-checked
facts. The narrator turns it into commentary in the style of a good chess video,
free to use any chess language. One rule: show, don't assert. The claim checker
enforces it:

* every move the commentary mentions must appear in a computed line;
* every piece it places on a square must stand there in some position along those lines;
* every square it names must be part of the evidence;
* it may only talk about winning or losing material if the evidence shows a material swing or a mate.

If a draft fails, the narrator retries once with the problems listed, then falls
back to the plain template explanation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import chess

from .concepts import color_name
from .llm import LLM
from .review import Moment

# SAN moves that cannot be confused with a bare square: piece moves, captures, castling, promotions.
SAN_MOVE = re.compile(
    r"(?<![\w-])(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?|[a-h][18]=[QRBN])"
)
SQUARE = re.compile(r"\b([a-h][1-8])\b")
PIECE_ON_SQUARE = re.compile(r"\b(king|queen|rook|bishop|knight|pawn)s?\s+on\s+([a-h][1-8])\b", re.IGNORECASE)
# "the g5 bishop", "the d5-knight"
SQUARE_PIECE = re.compile(r"\b([a-h][1-8])[\s-](king|queen|rook|bishop|knight|pawn)s?\b", re.IGNORECASE)
_PIECE = (r"(?:the|a|an|your|their|his|her|its|White's|Black's)?\s*"
          r"(?:free\s+|loose\s+|hanging\s+|undefended\s+)?(king|queen|rook|bishop|knight|pawn)")
_TAKE = r"(?:grab|captur|tak|win|snatch|collect|pick|gobbl|eat|swallow)\w*(?:\s+up)?"
_CAPTURE_SAN = r"([KQRBN]?[a-h]?[1-8]?x[a-h][1-8](?:=[QRBN])?)[+#]?"
# "Qxg5, grabbing the bishop" and "grabs the bishop with Qxg5"
CAPTURE_THEN_PIECE = re.compile(_CAPTURE_SAN + r"\s*,?\s+" + _TAKE + r"\s+" + _PIECE, re.IGNORECASE)
PIECE_THEN_CAPTURE = re.compile(_TAKE + r"\s+" + _PIECE + r"(?:\s+on\s+[a-h][1-8])?\s+(?:with|by|via)\s+"
                                + _CAPTURE_SAN, re.IGNORECASE)
MAX_WORDS = 110

# Haiku's commentary was as good as Sonnet's in our comparison, at about a twentieth of the price.
NARRATION_MODEL = "claude-haiku-5-5"
MATERIAL_CLAIM = re.compile(
    r"\b(win|wins|winning|won|lose|loses|losing|lost|drops?|dropping|hangs?|hanging)\s+"
    r"(?:a|an|the|his|her|its|their|White's|Black's)?\s*(pawn|knight|bishop|rook|queen|piece|exchange|material)\b",
    re.IGNORECASE,
)

PROMPT = """You are a chess commentator in the style of a friendly, enthusiastic YouTube analyst: \
vivid, clear and human. Explain this critical moment to the player who made the move ({who}).

Evidence, computed by Stockfish and rule-based checks. It is the only source of truth:
{evidence}

Rules:
- Write 3 or 4 sentences of plain prose, at most 90 words: no headings, no lists.
- Vary how you open; do not start with an exclamation such as "Oh" or "Ouch".
- Say what went wrong and what the better idea was, in ideas a club player understands. \
Use any chess vocabulary and vivid description you like.
- Show, don't assert: only mention moves that appear in the lines above, in the same notation. \
Only put a piece on a square if it stands there in the position or along those lines.
- Only say material is won or lost if the evidence shows it.
- Mention the winning chances at most once.
"""


def _norm(san: str) -> str:
    return san.rstrip("+#!?")


def evidence(moment: Moment) -> dict:
    return {
        "position_before_move_fen": moment.fen_before,
        "player": color_name(moment.color),
        "move_played": moment.played,
        "verdict": moment.classification,
        "winning_chances_before_and_after": [round(moment.win_before), round(moment.win_after)],
        "engine_best_move": moment.best,
        "line_after_move_played": moment.played_line,
        "engine_line": moment.best_line,
        "mate_allowed_in": moment.mate_allowed,
        "material_lost_compared_with_engine_line": moment.material_swing,
        "opponent_best_reply": moment.threat,
        "facts_after_line_played": [f.text for f in moment.allowed],
        "facts_after_engine_line": [f.text for f in moment.missed],
        "concepts": sorted({f.concept for f in moment.allowed + moment.missed}),
    }


def build_prompt(moment: Moment) -> str:
    return PROMPT.format(who=color_name(moment.color), evidence=json.dumps(evidence(moment), indent=2))


def _positions(moment: Moment) -> tuple[list[chess.Board], dict[str, set[int]]]:
    """Every position along the two computed lines, and what each capture in them takes.

    The second value maps a capture in SAN (without check marks) to the piece types it captures.
    """
    boards = [chess.Board(moment.fen_before)]
    captures: dict[str, set[int]] = {}
    for line in (moment.played_line, moment.best_line):
        board = chess.Board(moment.fen_before)
        for san in line:
            try:
                move = board.parse_san(san)
            except ValueError:
                break
            if board.is_capture(move):
                taken = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
                captures.setdefault(_norm(san), set()).add(taken)
            board.push(move)
            boards.append(board.copy(stack=False))
    return boards, captures


def check_narration(text: str, moment: Moment) -> list[str]:
    """Problems with a draft commentary; an empty list means every checkable claim holds."""
    problems: list[str] = []
    stripped = text.strip()
    if not stripped:
        return ["the commentary is empty"]
    if stripped[-1] not in ".!?)\"'":
        problems.append("the commentary stops mid-sentence")
    allowed_moves = {_norm(s) for s in moment.played_line + moment.best_line}
    allowed_moves |= {_norm(moment.played.split()[-1]), _norm(moment.best.split()[-1])}
    for move in SAN_MOVE.findall(text):
        if _norm(move) not in allowed_moves:
            problems.append(f"the move {move} is not in the computed lines")

    if len(stripped.split()) > MAX_WORDS:
        problems.append(f"the commentary is longer than {MAX_WORDS} words")

    boards, captures = _positions(moment)
    occupied: set[tuple[str, int]] = set()
    squares: set[str] = set()
    for board in boards:
        for square, piece in board.piece_map().items():
            occupied.add((chess.square_name(square), piece.piece_type))
            squares.add(chess.square_name(square))
    for fact in moment.allowed + moment.missed:
        squares.update(fact.squares)
    for name, square in PIECE_ON_SQUARE.findall(text):
        piece_type = chess.PIECE_NAMES.index(name.lower())
        if (square.lower(), piece_type) not in occupied:
            problems.append(f"there is no {name.lower()} on {square} in the position or the computed lines")
    for square, name in SQUARE_PIECE.findall(text):
        if (square.lower(), chess.PIECE_NAMES.index(name.lower())) not in occupied:
            problems.append(f"there is no {name.lower()} on {square} in the position or the computed lines")
    capture_claims = [(san, name) for san, name in CAPTURE_THEN_PIECE.findall(text)]
    capture_claims += [(san, name) for name, san in PIECE_THEN_CAPTURE.findall(text)]
    for san, name in capture_claims:
        taken = captures.get(_norm(san))
        if taken is not None and chess.PIECE_NAMES.index(name.lower()) not in taken:
            actual = " or ".join(sorted(chess.piece_name(t) for t in taken))
            problems.append(f"{san} captures a {actual}, not a {name.lower()}")
    for square in SQUARE.findall(text):
        if square not in squares:
            problems.append(f"the square {square} is not part of the evidence")

    if MATERIAL_CLAIM.search(text) and moment.material_swing == 0 and moment.mate_allowed is None:
        problems.append("the commentary talks about winning or losing material, but the evidence shows no material swing")
    return list(dict.fromkeys(problems))


@dataclass
class Narration:
    text: str
    fallback: bool = False
    problems: list[str] = field(default_factory=list)


def narrate(moment: Moment, llm: LLM, retries: int = 1) -> Narration:
    """Commentary for ``moment``; falls back to the template explanation if the claims don't check out."""
    prompt = build_prompt(moment)
    current = prompt
    problems: list[str] = []
    for _ in range(retries + 1):
        draft = llm(current).strip()
        problems = check_narration(draft, moment)
        if not problems:
            return Narration(draft)
        current = (prompt + "\n\nYour previous draft:\n" + draft + "\n\nIt had these problems:\n- "
                   + "\n- ".join(problems) + "\nRewrite it, fixing every problem.")
    return Narration(moment.explanation(), fallback=True, problems=problems)
