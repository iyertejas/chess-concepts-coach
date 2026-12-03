"""Label human commentary with concepts using an LLM, keeping only labels that check out.

This is the Stage 1 pilot. The LLM only *reads* the comment: it translates what
the human said into the concept vocabulary. It never judges the position itself.
Each label is then checked against the board with the rule-based checkers:

* ``verified: true``  - the concept is present on the board as labelled;
* ``verified: null``  - the concept has no rule (e.g. a plan), so it is kept unchecked;
* ``verified: false`` - the concept is not on the board, so the label is dropped.

Input is JSON Lines, one comment per line::

    {"fen": "<position before the move>", "move": "Nd5", "comment": "The knight lands on the hole."}

``move`` is optional (SAN or UCI). Labels are checked on the position after the
move and, failing that, before it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import chess
import requests

from .concepts import CHECKERS, CONCEPTS, VOCABULARY

LLM = Callable[[str], str]

DEFAULT_MODEL = "claude-sonnet-5-5"

PROMPT = """You label chess commentary with concepts from a fixed vocabulary.

Position before the move (FEN): {fen}
Move played: {move}
Comment: "{comment}"

Vocabulary (id: meaning):
{vocabulary}

List only the concepts that the comment states or clearly implies. Do not add concepts \
that the comment does not mention, even if they are present on the board.
For each concept give:
- "color": the side it belongs to ("white" or "black"): whose pawn is isolated, whose piece \
is pinned, who has the outpost, who is attacking;
- "squares": the squares the comment refers to (an empty list if none).
Put short phrases that express a chess idea missing from the vocabulary under "other".

Answer with JSON only, in exactly this form:
{{"concepts": [{{"concept": "isolated_pawn", "color": "white", "squares": ["d4"]}}], "other": []}}
"""


def build_prompt(fen: str, move: str | None, comment: str) -> str:
    vocabulary = "\n".join(f"{c.id}: {c.description}" for c in VOCABULARY)
    return PROMPT.format(fen=fen, move=move or "(none)", comment=comment, vocabulary=vocabulary)


def parse_response(text: str) -> tuple[list[dict], list[str]]:
    """Concept labels and 'other' phrases from the LLM's answer (tolerates code fences and prose)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in LLM response: {text[:200]!r}")
    data = json.loads(text[start:end + 1])
    concepts = [c for c in data.get("concepts", []) if isinstance(c, dict)]
    other = [str(o) for o in data.get("other", [])]
    return concepts, other


@dataclass
class Label:
    concept: str
    color: str
    squares: tuple[str, ...]
    verified: bool | None
    reason: str

    def to_dict(self) -> dict:
        return {"concept": self.concept, "color": self.color, "squares": list(self.squares),
                "verified": self.verified, "reason": self.reason}


def verify_label(raw: dict, boards: Iterable[chess.Board]) -> Label:
    concept_id = str(raw.get("concept", ""))
    color_text = str(raw.get("color", "")).lower()
    squares = tuple(str(s).lower() for s in (raw.get("squares") or ()))

    def label(verified: bool | None, reason: str) -> Label:
        return Label(concept_id, color_text, squares, verified, reason)

    concept = CONCEPTS.get(concept_id)
    if concept is None:
        return label(False, "unknown concept")
    if color_text not in ("white", "black"):
        return label(False, "invalid colour")
    if any(s not in chess.SQUARE_NAMES for s in squares):
        return label(False, "invalid square")
    if not concept.checkable:
        return label(None, "no rule for this concept")
    color = chess.WHITE if color_text == "white" else chess.BLACK
    for board in boards:
        for fact in CHECKERS[concept_id](board, color):
            if set(squares) <= set(fact.squares):
                return label(True, fact.text)
    return label(False, "not found on the board")


def _parse_move(board: chess.Board, text: str) -> chess.Move:
    try:
        return board.parse_san(text)
    except ValueError:
        move = chess.Move.from_uci(text)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {text!r} in {board.fen()}")
        return move


def label_comment(row: dict, llm: LLM) -> dict:
    """Label one comment and verify the labels. Returns a JSON-serialisable record."""
    before = chess.Board(row["fen"])
    move_san = None
    boards = [before]
    if row.get("move"):
        move = _parse_move(before, row["move"])
        move_san = before.san(move)
        after = before.copy(stack=False)
        after.push(move)
        boards = [after, before]
    raw_labels, other = parse_response(llm(build_prompt(before.fen(), move_san, row["comment"])))
    labels = [verify_label(raw, boards) for raw in raw_labels]
    return {
        "fen": before.fen(),
        "move": move_san,
        "comment": row["comment"],
        "labels": [l.to_dict() for l in labels if l.verified is not False],
        "dropped": [l.to_dict() for l in labels if l.verified is False],
        "other": other,
    }


def extract_file(input_path: str | Path, output_path: str | Path, llm: LLM,
                 limit: int | None = None) -> dict[str, int]:
    """Label every comment in a JSONL file; write results as JSONL; return counts."""
    counts = {"comments": 0, "verified": 0, "unchecked": 0, "dropped": 0, "errors": 0}
    with open(input_path, encoding="utf-8") as src, open(output_path, "w", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            if limit is not None and counts["comments"] >= limit:
                break
            counts["comments"] += 1
            row = json.loads(line)
            try:
                record = label_comment(row, llm)
            except (ValueError, KeyError, requests.RequestException) as error:
                counts["errors"] += 1
                record = {**row, "error": str(error)}
            else:
                counts["verified"] += sum(1 for l in record["labels"] if l["verified"])
                counts["unchecked"] += sum(1 for l in record["labels"] if l["verified"] is None)
                counts["dropped"] += len(record["dropped"])
            out.write(json.dumps(record) + "\n")
    return counts


class AnthropicLLM:
    """Minimal client for the Anthropic Messages API (needs ANTHROPIC_API_KEY)."""

    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 max_tokens: int = 512, timeout: float = 60.0):
        self.model = model or os.environ.get("CHESSCOACH_MODEL", DEFAULT_MODEL)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to use LLM extraction.")
        self.max_tokens = max_tokens
        self.timeout = timeout

    def __call__(self, prompt: str) -> str:
        response = requests.post(
            self.url,
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": self.max_tokens,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=self.timeout,
        )
        response.raise_for_status()
        blocks = response.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
