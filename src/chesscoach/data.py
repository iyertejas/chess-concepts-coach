"""Data for learning concepts.

* :func:`encode_board` turns a position into planes for a neural network, from the point of view
  of the side to move (the board is mirrored when Black is to move).
* :func:`encode_line` stacks the planes of a position and the positions along a line of moves,
  all from one side's point of view.
* :func:`rule_labels` labels a position with the rule-based concepts, as "us" (side to move)
  and "them".
* :func:`iter_puzzles` reads the Lichess puzzle database (public domain, with theme tags).
* :func:`comments_from_games` extracts human commentary from annotated PGNs, e.g. Lichess studies,
  in the format ``chesscoach extract`` expects.

numpy is only needed for :func:`encode_board`.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import chess
import chess.pgn
import requests

from .concepts import CHECKERS, find_facts
from .games import USER_AGENT, PlayerNotFound, read_games

# ---------------------------------------------------------------- encoding

PIECE_PLANES = 12  # our pawn..king, then their pawn..king
NUM_PLANES = 27    # + 4 castling + en passant + move from/to + 4 attack + 2 pawn reach + 2 mobility

# Value of the cheapest attacker, for the attack planes (the king counts as 10).
_ATTACK_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10}


def oriented(board: chess.Board) -> chess.Board:
    """The position seen from the side to move: mirrored (colours and ranks swapped) if Black is to move."""
    return board if board.turn == chess.WHITE else board.mirror()


def _pawn_reach(board: chess.Board, color: chess.Color) -> int:
    """Squares some pawn of ``color`` attacks now or could attack after advancing (blockers ignored).

    A permanent fact in the making: a square outside this set can never be attacked by those pawns.
    """
    reach = 0
    for pawn in board.pieces(chess.PAWN, color):
        file, rank = chess.square_file(pawn), chess.square_rank(pawn)
        ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
        for r in ranks:
            for f in (file - 1, file + 1):
                if 0 <= f < 8:
                    reach |= chess.BB_SQUARES[chess.square(f, r)]
    return reach


def _destinations(board: chess.Board, color: chess.Color) -> list[int]:
    """How many moves of ``color`` land on each square: legal moves for the side to move,
    pseudo-legal moves (as if it were their turn) for the other side."""
    counts = [0] * 64
    if board.turn == color:
        moves = board.legal_moves
    else:
        probe = board.copy(stack=False)
        probe.turn = color
        probe.ep_square = None
        moves = probe.generate_pseudo_legal_moves()
    for move in moves:
        counts[move.to_square] += 1
    return counts


def encode_board(board: chess.Board, move: chess.Move | None = None, color: chess.Color | None = None):
    """A ``(27, 8, 8)`` float32 array; indices are ``[plane, rank, file]``.

    The view is that of ``color`` (default: the side to move): the board is mirrored for Black, so
    "our" pieces always start on ranks 1-2.

    Planes 0-5: our pawns, knights, bishops, rooks, queens, king; 6-11: the opponent's;
    12-15: castling rights (our king side, our queen side, theirs, theirs), constant planes;
    16: en passant square; 17-18: from- and to-square of ``move``, if given;
    19-20: how many of our / their pieces attack each square;
    21-22: value of our / their cheapest attacker of each square (pawn 1, knight and bishop 3,
    rook 5, queen 9, king 10; 0 if none);
    23-24: squares our / their pawns could ever attack (now or after advancing);
    25-26: how many of our / their moves land on each square (legal for the side to move,
    pseudo-legal for the other).

    All entries are whole numbers, so the array can be stored as uint8.
    """
    import numpy as np

    if color is None:
        color = board.turn
    flip = color == chess.BLACK
    b = board.mirror() if flip else board
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    for square, piece in b.piece_map().items():
        index = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        planes[index, chess.square_rank(square), chess.square_file(square)] = 1.0
    rights = (b.has_kingside_castling_rights(chess.WHITE), b.has_queenside_castling_rights(chess.WHITE),
              b.has_kingside_castling_rights(chess.BLACK), b.has_queenside_castling_rights(chess.BLACK))
    for i, right in enumerate(rights):
        planes[12 + i] = float(right)
    if b.ep_square is not None:
        planes[16, chess.square_rank(b.ep_square), chess.square_file(b.ep_square)] = 1.0
    reach = {side: _pawn_reach(b, side) for side in (chess.WHITE, chess.BLACK)}
    moves = {side: _destinations(b, side) for side in (chess.WHITE, chess.BLACK)}
    for square in chess.SQUARES:
        rank, file = chess.square_rank(square), chess.square_file(square)
        for side, (count_plane, value_plane, reach_plane, move_plane) in ((chess.WHITE, (19, 21, 23, 25)),
                                                                         (chess.BLACK, (20, 22, 24, 26))):
            attackers = b.attackers(side, square)
            if attackers:
                planes[count_plane, rank, file] = len(attackers)
                planes[value_plane, rank, file] = min(_ATTACK_VALUE[b.piece_type_at(a)] for a in attackers)
            if reach[side] & chess.BB_SQUARES[square]:
                planes[reach_plane, rank, file] = 1.0
            planes[move_plane, rank, file] = moves[side][square]
    if move is not None:
        for plane, square in ((17, move.from_square), (18, move.to_square)):
            if flip:
                square = chess.square_mirror(square)
            planes[plane, chess.square_rank(square), chess.square_file(square)] = 1.0
    return planes


def encode_line(board: chess.Board, moves: list[chess.Move], steps: int = 4):
    """A ``(steps * 27, 8, 8)`` array: the position and the positions after each of the first
    ``steps - 1`` moves of ``moves``, all seen from the side to move in ``board``. Each frame marks
    the move played from it; frames past the end of the line are zero.
    """
    import numpy as np

    color = board.turn
    frames = np.zeros((steps, NUM_PLANES, 8, 8), dtype=np.float32)
    b = board.copy(stack=False)
    for k in range(steps):
        move = moves[k] if k < len(moves) else None
        frames[k] = encode_board(b, move, color=color)
        if move is None:
            break
        b.push(move)
    return frames.reshape(steps * NUM_PLANES, 8, 8)


# ---------------------------------------------------------------- rule labels

RULE_LABELS: list[str] = [f"{concept}:{side}" for concept in sorted(CHECKERS) for side in ("us", "them")]


def rule_labels(board: chess.Board) -> list[int]:
    """0/1 for each entry of :data:`RULE_LABELS`; "us" is the side to move."""
    b = oriented(board)
    present = {(f.concept, "us" if f.color == chess.WHITE else "them") for f in find_facts(b)}
    return [int((concept, side) in present) for concept in sorted(CHECKERS) for side in ("us", "them")]


# ---------------------------------------------------------------- Lichess puzzles

PUZZLE_FIELDS = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity",
                 "NbPlays", "Themes", "GameUrl", "OpeningTags"]


@dataclass
class Puzzle:
    id: str
    board: chess.Board  # the position the solver faces
    solution: list[chess.Move]
    rating: int
    themes: list[str] = field(default_factory=list)


def parse_puzzle(row: dict) -> Puzzle:
    """One row of the Lichess puzzle CSV. Its FEN is *before* the opponent's move, which comes first in Moves."""
    board = chess.Board(row["FEN"])
    moves = [chess.Move.from_uci(u) for u in row["Moves"].split()]
    board.push(moves[0])
    return Puzzle(row["PuzzleId"], board, moves[1:], int(row["Rating"]), row["Themes"].split())


def iter_puzzles(lines: Iterable[str], limit: int | None = None) -> Iterator[Puzzle]:
    """Puzzles from the CSV (with or without a header row)."""
    reader = csv.reader(lines)
    count = 0
    for values in reader:
        if not values or values[0] == "PuzzleId":
            continue
        if limit is not None and count >= limit:
            return
        yield parse_puzzle(dict(zip(PUZZLE_FIELDS, values)))
        count += 1


# ---------------------------------------------------------------- commentary

_ANNOTATION = re.compile(r"\[%[^\]]*\]")  # [%clk 0:03:00], [%eval 0.3], [%csl ...], [%cal ...]


def clean_comment(text: str) -> str:
    return re.sub(r"\s+", " ", _ANNOTATION.sub("", text)).strip()


def comments_from_games(games: Iterable[chess.pgn.Game], min_length: int = 15) -> list[dict]:
    """Human comments on main-line moves, as rows with the position before the move, the move and the comment."""
    rows = []
    for game in games:
        source = game.headers.get("Site") or game.headers.get("Event", "")
        for node in game.mainline():
            comment = clean_comment(node.comment)
            if len(comment) < min_length:
                continue
            before = node.parent.board()
            rows.append({"fen": before.fen(), "move": before.san(node.move), "comment": comment,
                         "source": source})
    return rows


LICHESS_STUDIES_URL = "https://lichess.org/api/study/by/{username}/export.pgn"
LICHESS_STUDY_URL = "https://lichess.org/api/study/{study_id}.pgn"


def _fetch_pgn(url: str, timeout: float, session) -> str:
    http = session or requests
    response = http.get(url, params={"comments": "true", "variations": "false", "clocks": "false"},
                        headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if response.status_code == 404:
        raise PlayerNotFound(f"Nothing found at {url}.")
    response.raise_for_status()
    return response.text


def fetch_lichess_studies(username: str, timeout: float = 120.0, session=None) -> list[chess.pgn.Game]:
    """All public study chapters of a Lichess user, as games."""
    return read_games(_fetch_pgn(LICHESS_STUDIES_URL.format(username=username), timeout, session))


def fetch_lichess_study(study_id: str, timeout: float = 60.0, session=None) -> list[chess.pgn.Game]:
    """All chapters of one Lichess study (the 8-character id in its URL)."""
    return read_games(_fetch_pgn(LICHESS_STUDY_URL.format(study_id=study_id), timeout, session))
