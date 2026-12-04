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
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chess
import requests

from .concepts import CHECKERS, CONCEPTS, VOCABULARY
from .llm import LLM

# Labelling comments is reading comprehension in bulk: the small model is the default.
EXTRACTION_MODEL = "claude-haiku-5-5"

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
- "squares": the squares the comment refers to (an empty list if none);
- "evidence": the exact words from the comment that express the concept, copied character for character.
Put short phrases that express a chess idea missing from the vocabulary under "other".

Answer with JSON only, in exactly this form:
{{"concepts": [{{"concept": "isolated_pawn", "color": "white", "squares": ["d4"], "evidence": "the lonely d-pawn"}}], "other": []}}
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
    evidence: str = ""

    def to_dict(self) -> dict:
        return {"concept": self.concept, "color": self.color, "squares": list(self.squares),
                "evidence": self.evidence, "verified": self.verified, "reason": self.reason}


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def evidence_in_comment(evidence: str, comment: str) -> bool:
    """Whether the quoted words occur in the comment, ignoring case, punctuation and spacing."""
    quote = _normalise(evidence)
    return bool(quote) and quote in _normalise(comment)


def verify_label(raw: dict, boards: Iterable[chess.Board], comment: str | None = None) -> Label:
    """Check one label: known concept, valid colour and squares, quoted in the comment, true on the board.

    The quote check applies only when ``comment`` is given. It is the only guard for concepts
    without a rule, such as plans.
    """
    concept_id = str(raw.get("concept", ""))
    color_text = str(raw.get("color", "")).lower()
    squares = tuple(str(s).lower() for s in (raw.get("squares") or ()))
    evidence = str(raw.get("evidence") or "")

    def label(verified: bool | None, reason: str) -> Label:
        return Label(concept_id, color_text, squares, verified, reason, evidence)

    concept = CONCEPTS.get(concept_id)
    if concept is None:
        return label(False, "unknown concept")
    if color_text not in ("white", "black"):
        return label(False, "invalid colour")
    if any(s not in chess.SQUARE_NAMES for s in squares):
        return label(False, "invalid square")
    if comment is not None and not evidence_in_comment(evidence, comment):
        return label(False, "no supporting words in the comment")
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
    labels = [verify_label(raw, boards, row["comment"]) for raw in raw_labels]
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


def candidate_concepts(labelled_path: str | Path, min_count: int = 2) -> list[tuple[str, int]]:
    """Recurring phrases outside the vocabulary ("other" in extraction output), most frequent first.

    These are candidates for new concepts. A candidate joins the vocabulary only once it has a
    description, a checker that picks out its examples, and evidence that it helps.
    """
    counts: Counter[str] = Counter()
    with open(labelled_path, encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            for phrase in json.loads(line).get("other", []):
                key = re.sub(r"[^a-z0-9 '-]", "", str(phrase).lower()).strip()
                key = re.sub(r"\s+", " ", key)
                if key:
                    counts[key] += 1
    return [(phrase, n) for phrase, n in counts.most_common() if n >= min_count]
