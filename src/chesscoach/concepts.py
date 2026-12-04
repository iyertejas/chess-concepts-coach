"""Concept vocabulary and rule-based checkers.

A *concept* is a human chess idea ("isolated pawn", "outpost", "kingside attack").
Some concepts can be checked on a board by a rule; those have a checker here.
A checker takes a board and a colour and returns the *facts* it finds: concrete
instances of the concept, owned by that colour, with the squares involved.

The checkers do three jobs in the project:

* explaining critical moments in game reviews (every fact is true by construction);
* verifying concept labels that an LLM extracts from human commentary;
* later, scoring the "thoughts" of the concept policy during training.

Concepts without a rule (plans such as "minority attack") are part of the
vocabulary so that commentary can be labelled with them, but they cannot be
verified by rule.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable

import chess

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

# Value used when a piece acts as an attacker: a king can only capture undefended pieces.
_ATTACKER_VALUE = {**PIECE_VALUES, chess.KING: 100}


def color_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


@dataclass(frozen=True)
class Concept:
    id: str
    name: str
    category: str
    good_for_owner: bool
    description: str
    checkable: bool = True


@dataclass(frozen=True)
class Fact:
    """One instance of a concept on a board.

    ``color`` is the side the feature belongs to: whose pawn is isolated, whose
    knight sits on the outpost, whose piece is pinned. ``squares`` lists the
    squares involved, most important first.
    """

    concept: str
    color: chess.Color
    squares: tuple[str, ...]
    text: str = field(compare=False)

    @property
    def key(self) -> tuple[str, chess.Color, tuple[str, ...]]:
        return (self.concept, self.color, self.squares)

    @property
    def beneficiary(self) -> chess.Color:
        """The side this fact is good for."""
        return self.color if CONCEPTS[self.concept].good_for_owner else not self.color

    def to_dict(self) -> dict:
        return {
            "concept": self.concept,
            "color": chess.COLOR_NAMES[self.color],
            "squares": list(self.squares),
            "text": self.text,
        }


VOCABULARY: list[Concept] = [
    # Tactics
    Concept("hanging_piece", "hanging piece", "tactics", False,
            "A piece that is attacked and either undefended or attacked by a less valuable piece."),
    Concept("pinned_piece", "pin", "tactics", False,
            "A piece that cannot move without exposing its own king."),
    Concept("fork", "fork", "tactics", True,
            "One piece attacks two or more enemy pieces that are more valuable than it or undefended."),
    Concept("trapped_piece", "trapped piece", "tactics", False,
            "A threatened piece with no safe square to go to."),
    # King safety
    Concept("back_rank_weakness", "back-rank weakness", "king safety", False,
            "The king on its back rank has no escape square and no rook or queen guards that rank."),
    Concept("weak_king_shelter", "weak king shelter", "king safety", False,
            "Pawns are missing in front of a castled king while the enemy queen is on the board."),
    Concept("uncastled_king", "king in the centre", "king safety", False,
            "The king is still on its starting square after move 12 with the enemy queen on the board."),
    # Development
    Concept("development_lag", "lagging development", "development", False,
            "In the opening, at least two fewer knights and bishops developed than the opponent."),
    # Pawn structure
    Concept("isolated_pawn", "isolated pawn", "pawn structure", False,
            "A pawn with no friendly pawns on the neighbouring files."),
    Concept("doubled_pawns", "doubled pawns", "pawn structure", False,
            "Two or more friendly pawns on the same file."),
    Concept("backward_pawn", "backward pawn", "pawn structure", False,
            "A pawn that its neighbours can no longer support and whose advance square is covered by an enemy pawn."),
    Concept("passed_pawn", "passed pawn", "pawn structure", True,
            "A pawn with no enemy pawns in front of it on its own or neighbouring files."),
    # Squares
    Concept("weak_square", "weak square", "squares", False,
            "A square in your own half that your pawns can never cover again, already covered by an enemy pawn."),
    Concept("outpost", "outpost", "squares", True,
            "A square in the enemy half (4th to 6th rank), supported by your pawn, that enemy pawns can never "
            "attack: an ideal post for a knight or bishop, whether or not one stands there yet."),
    # Pieces
    Concept("rook_open_file", "rook on an open file", "pieces", True,
            "A rook on a file with no pawns."),
    Concept("rook_semi_open_file", "rook on a half-open file", "pieces", True,
            "A rook on a file with enemy pawns but none of its own."),
    Concept("bad_bishop", "bad bishop", "pieces", False,
            "A bishop with most of its own pawns, at least three, fixed on its square colour."),
    Concept("bishop_pair", "bishop pair", "pieces", True,
            "Both bishops, when the opponent does not have both."),
    # Plans and dynamic ideas: no rule; labelled from commentary, checked later by learned models.
    Concept("kingside_attack", "kingside attack", "plans", True,
            "Pieces and pawns directed at the enemy king on the kingside.", checkable=False),
    Concept("queenside_attack", "queenside attack", "plans", True,
            "Play aimed at the enemy position on the queenside.", checkable=False),
    Concept("minority_attack", "minority attack", "plans", True,
            "Advancing fewer pawns against a pawn majority to create weaknesses in it.", checkable=False),
    Concept("pawn_break", "pawn break", "plans", True,
            "A pawn advance that challenges the enemy pawn chain to open lines.", checkable=False),
    Concept("initiative", "initiative", "plans", True,
            "Making threats that force the opponent to react.", checkable=False),
    Concept("prophylaxis", "prophylaxis", "plans", True,
            "A move that prevents the opponent's plan before it starts.", checkable=False),
    Concept("piece_activity", "piece activity", "plans", True,
            "Pieces on squares where they control many important squares.", checkable=False),
    Concept("space_advantage", "space advantage", "plans", True,
            "Controlling more of the board, usually through advanced pawns.", checkable=False),
    Concept("simplification", "simplifying", "plans", True,
            "Exchanging pieces to reach a favourable endgame or reduce danger.", checkable=False),
    Concept("king_activity", "active king", "plans", True,
            "Using the king as a fighting piece, typically in the endgame.", checkable=False),
]

CONCEPTS: dict[str, Concept] = {c.id: c for c in VOCABULARY}

Checker = Callable[[chess.Board, chess.Color], list[Fact]]
CHECKERS: dict[str, Checker] = {}


def _checker(concept_id: str) -> Callable[[Checker], Checker]:
    def register(fn: Checker) -> Checker:
        CHECKERS[concept_id] = fn
        return fn

    return register


def find_facts(
    board: chess.Board,
    colors: Iterable[chess.Color] = (chess.WHITE, chess.BLACK),
    concepts: Iterable[str] | None = None,
) -> list[Fact]:
    """All facts on ``board`` for the given colours and concepts (default: all checkable)."""
    ids = list(concepts) if concepts is not None else list(CHECKERS)
    colors = list(colors)
    facts: list[Fact] = []
    for concept_id in ids:
        checker = CHECKERS.get(concept_id)
        if checker is None:
            continue
        for color in colors:
            facts.extend(checker(board, color))
    return facts


# ---------------------------------------------------------------- helpers


def _sq(square: chess.Square) -> str:
    return chess.square_name(square)


def _piece(board: chess.Board, square: chess.Square) -> str:
    return chess.piece_name(board.piece_type_at(square))


def _forward(color: chess.Color) -> int:
    return 1 if color == chess.WHITE else -1


def _rel_rank(square: chess.Square, color: chess.Color) -> int:
    """Rank counted from ``color``'s side, 0 to 7."""
    rank = chess.square_rank(square)
    return rank if color == chess.WHITE else 7 - rank


def _min_attacker_value(board: chess.Board, color: chess.Color, square: chess.Square) -> int | None:
    attackers = board.attackers(color, square)
    if not attackers:
        return None
    return min(_ATTACKER_VALUE[board.piece_type_at(a)] for a in attackers)


def _is_threatened(board: chess.Board, square: chess.Square) -> bool:
    """Whether the piece on ``square`` can be won: attacked and undefended, or attacked by a cheaper piece."""
    piece = board.piece_at(square)
    min_att = _min_attacker_value(board, not piece.color, square)
    if min_att is None:
        return False
    defended = bool(board.attackers(piece.color, square))
    return (not defended) or min_att < PIECE_VALUES[piece.piece_type]


def _pawns_could_attack(board: chess.Board, color: chess.Color, square: chess.Square) -> bool:
    """Whether some pawn of ``color`` attacks ``square`` now or could after advancing (ignoring blockers)."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    for pawn in board.pieces(chess.PAWN, color):
        if abs(chess.square_file(pawn) - file) != 1:
            continue
        pawn_rank = chess.square_rank(pawn)
        if color == chess.WHITE and pawn_rank <= rank - 1:
            return True
        if color == chess.BLACK and pawn_rank >= rank + 1:
            return True
    return False


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- tactics


@_checker("hanging_piece")
def _hanging_piece(board: chess.Board, color: chess.Color) -> list[Fact]:
    facts = []
    for square in chess.SquareSet(board.occupied_co[color]):
        if board.piece_type_at(square) in (chess.KING, chess.PAWN):
            continue
        if not _is_threatened(board, square):
            continue
        how = "attacked by a less valuable piece" if board.attackers(color, square) else "attacked and undefended"
        facts.append(Fact("hanging_piece", color, (_sq(square),),
                          f"{color_name(color)}'s {_piece(board, square)} on {_sq(square)} is {how}"))
    return facts


@_checker("pinned_piece")
def _pinned_piece(board: chess.Board, color: chess.Color) -> list[Fact]:
    king = board.king(color)
    if king is None:
        return []
    facts = []
    for square in chess.SquareSet(board.occupied_co[color]):
        if square == king or not board.is_pinned(color, square):
            continue
        pinner = None
        for candidate in board.pin(color, square):
            piece = board.piece_at(candidate)
            if piece is None or piece.color == color:
                continue
            if piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                continue
            between = chess.between(king, candidate)
            if between & chess.BB_SQUARES[square] and not (between & board.occupied & ~chess.BB_SQUARES[square]):
                pinner = candidate
                break
        squares = (_sq(square),) if pinner is None else (_sq(square), _sq(pinner))
        by = "" if pinner is None else f" by the {_piece(board, pinner)} on {_sq(pinner)}"
        facts.append(Fact("pinned_piece", color, squares,
                          f"{color_name(color)}'s {_piece(board, square)} on {_sq(square)} is pinned to the king{by}"))
    return facts


@_checker("fork")
def _fork(board: chess.Board, color: chess.Color) -> list[Fact]:
    facts = []
    for square in chess.SquareSet(board.occupied_co[color]):
        piece_type = board.piece_type_at(square)
        if piece_type == chess.KING:
            continue
        value = PIECE_VALUES[piece_type]
        targets = []
        for target in board.attacks(square):
            victim = board.piece_at(target)
            if victim is None or victim.color == color or victim.piece_type == chess.PAWN:
                continue
            if (victim.piece_type == chess.KING
                    or PIECE_VALUES[victim.piece_type] > value
                    or not board.attackers(not color, target)):
                targets.append(target)
        if len(targets) >= 2:
            names = _join([f"the {_piece(board, t)} on {_sq(t)}" for t in targets])
            facts.append(Fact("fork", color, (_sq(square), *(_sq(t) for t in targets)),
                              f"{color_name(color)}'s {_piece(board, square)} on {_sq(square)} attacks {names}"))
    return facts


def _safe_destination(board: chess.Board, color: chess.Color, origin: chess.Square,
                      target: chess.Square, value: int) -> bool:
    captured = board.piece_at(target)
    if captured is not None and captured.color != color and PIECE_VALUES[captured.piece_type] >= value:
        return True
    min_att = _min_attacker_value(board, not color, target)
    if min_att is None:
        return True
    if min_att < value:
        return False
    defenders = board.attackers(color, target)
    defenders.discard(origin)
    return bool(defenders)


@_checker("trapped_piece")
def _trapped_piece(board: chess.Board, color: chess.Color) -> list[Fact]:
    probe = board.copy(stack=False)
    probe.turn = color
    facts = []
    for square in chess.SquareSet(board.occupied_co[color]):
        piece_type = board.piece_type_at(square)
        if piece_type in (chess.PAWN, chess.KING) or not _is_threatened(board, square):
            continue
        value = PIECE_VALUES[piece_type]
        moves = probe.generate_pseudo_legal_moves(from_mask=chess.BB_SQUARES[square])
        if any(_safe_destination(board, color, square, m.to_square, value) for m in moves):
            continue
        facts.append(Fact("trapped_piece", color, (_sq(square),),
                          f"{color_name(color)}'s {_piece(board, square)} on {_sq(square)} is attacked "
                          f"and has no safe square"))
    return facts


# ---------------------------------------------------------------- king safety


@_checker("back_rank_weakness")
def _back_rank_weakness(board: chess.Board, color: chess.Color) -> list[Fact]:
    king = board.king(color)
    enemy = not color
    if king is None or _rel_rank(king, color) != 0:
        return []
    if not (board.pieces_mask(chess.ROOK, enemy) | board.pieces_mask(chess.QUEEN, enemy)):
        return []
    back = chess.square_rank(king)
    guards = (board.pieces_mask(chess.ROOK, color) | board.pieces_mask(chess.QUEEN, color)) & chess.BB_RANKS[back]
    if guards:
        return []
    for escape in board.attacks(king):
        if chess.square_rank(escape) == back:
            continue
        occupant = board.piece_at(escape)
        blocked_by_own = occupant is not None and occupant.color == color
        if not blocked_by_own and not board.is_attacked_by(enemy, escape):
            return []
    return [Fact("back_rank_weakness", color, (_sq(king),),
                 f"{color_name(color)}'s king on {_sq(king)} has no escape square and the back rank is unguarded")]


@_checker("weak_king_shelter")
def _weak_king_shelter(board: chess.Board, color: chess.Color) -> list[Fact]:
    king = board.king(color)
    if king is None or not board.pieces_mask(chess.QUEEN, not color):
        return []
    if _rel_rank(king, color) > 1:
        return []
    king_file = chess.square_file(king)
    if king_file in (3, 4):  # d- and e-file: not castled; see uncastled_king
        return []
    king_rank = chess.square_rank(king)
    missing = []
    for file in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
        covered = False
        for step in (1, 2):
            rank = king_rank + _forward(color) * step
            if 0 <= rank <= 7:
                piece = board.piece_at(chess.square(file, rank))
                if piece is not None and piece.piece_type == chess.PAWN and piece.color == color:
                    covered = True
        if not covered:
            missing.append(chess.FILE_NAMES[file])
    if len(missing) < 2:
        return []
    files = _join([f"{f}-" for f in missing[:-1]] + [f"{missing[-1]}-files"])  # e.g. "g- and h-files"
    return [Fact("weak_king_shelter", color, (_sq(king),),
                 f"{color_name(color)}'s king on {_sq(king)} has no pawn cover on the {files}")]


@_checker("uncastled_king")
def _uncastled_king(board: chess.Board, color: chess.Color) -> list[Fact]:
    if board.fullmove_number < 12 or not board.pieces_mask(chess.QUEEN, not color):
        return []
    start = chess.E1 if color == chess.WHITE else chess.E8
    if board.king(color) != start:
        return []
    return [Fact("uncastled_king", color, (_sq(start),),
                 f"{color_name(color)}'s king is still in the centre on {_sq(start)}")]


# ---------------------------------------------------------------- development

_MINOR_HOMES = {
    chess.WHITE: {chess.B1: chess.KNIGHT, chess.G1: chess.KNIGHT, chess.C1: chess.BISHOP, chess.F1: chess.BISHOP},
    chess.BLACK: {chess.B8: chess.KNIGHT, chess.G8: chess.KNIGHT, chess.C8: chess.BISHOP, chess.F8: chess.BISHOP},
}


def _undeveloped(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    return sorted(sq for sq, pt in _MINOR_HOMES[color].items()
                  if board.piece_type_at(sq) == pt and board.color_at(sq) == color)


@_checker("development_lag")
def _development_lag(board: chess.Board, color: chess.Color) -> list[Fact]:
    if board.fullmove_number > 15:
        return []
    mine, theirs = _undeveloped(board, color), _undeveloped(board, not color)
    if len(mine) - len(theirs) < 2:
        return []
    return [Fact("development_lag", color, tuple(_sq(s) for s in mine),
                 f"{color_name(color)} has {len(mine)} minor pieces still at home "
                 f"({_join([_sq(s) for s in mine])}) against {len(theirs)} for the opponent")]


# ---------------------------------------------------------------- pawn structure


@_checker("isolated_pawn")
def _isolated_pawn(board: chess.Board, color: chess.Color) -> list[Fact]:
    pawns = list(board.pieces(chess.PAWN, color))
    files = {chess.square_file(p) for p in pawns}
    facts = []
    for pawn in pawns:
        f = chess.square_file(pawn)
        if f - 1 not in files and f + 1 not in files:
            facts.append(Fact("isolated_pawn", color, (_sq(pawn),),
                              f"{color_name(color)}'s pawn on {_sq(pawn)} is isolated"))
    return facts


@_checker("doubled_pawns")
def _doubled_pawns(board: chess.Board, color: chess.Color) -> list[Fact]:
    by_file: dict[int, list[chess.Square]] = defaultdict(list)
    for pawn in board.pieces(chess.PAWN, color):
        by_file[chess.square_file(pawn)].append(pawn)
    facts = []
    for file, pawns in sorted(by_file.items()):
        if len(pawns) >= 2:
            names = [_sq(p) for p in sorted(pawns)]
            facts.append(Fact("doubled_pawns", color, tuple(names),
                              f"{color_name(color)} has doubled pawns on the {chess.FILE_NAMES[file]}-file "
                              f"({_join(names)})"))
    return facts


@_checker("backward_pawn")
def _backward_pawn(board: chess.Board, color: chess.Color) -> list[Fact]:
    pawns = list(board.pieces(chess.PAWN, color))
    enemy_pawns = board.pieces(chess.PAWN, not color)
    facts = []
    for pawn in pawns:
        f, r = chess.square_file(pawn), chess.square_rank(pawn)
        neighbours = [p for p in pawns if abs(chess.square_file(p) - f) == 1]
        if not neighbours:
            continue  # isolated, reported separately
        if color == chess.WHITE:
            supporters = [p for p in neighbours if chess.square_rank(p) <= r]
        else:
            supporters = [p for p in neighbours if chess.square_rank(p) >= r]
        if supporters:
            continue
        stop_rank = r + _forward(color)
        if not 0 <= stop_rank <= 7:
            continue
        stop = chess.square(f, stop_rank)
        if board.attackers(not color, stop) & enemy_pawns:
            facts.append(Fact("backward_pawn", color, (_sq(pawn),),
                              f"{color_name(color)}'s pawn on {_sq(pawn)} is backward: {_sq(stop)} is "
                              f"covered by an enemy pawn"))
    return facts


@_checker("passed_pawn")
def _passed_pawn(board: chess.Board, color: chess.Color) -> list[Fact]:
    enemy_pawns = list(board.pieces(chess.PAWN, not color))
    facts = []
    for pawn in board.pieces(chess.PAWN, color):
        f, r = chess.square_file(pawn), chess.square_rank(pawn)
        blockers = [
            e for e in enemy_pawns
            if abs(chess.square_file(e) - f) <= 1
            and (chess.square_rank(e) > r if color == chess.WHITE else chess.square_rank(e) < r)
        ]
        if blockers:
            continue
        rank_number = _rel_rank(pawn, color) + 1
        extra = f", already on the {rank_number}th rank" if rank_number >= 5 else ""
        facts.append(Fact("passed_pawn", color, (_sq(pawn),),
                          f"{color_name(color)} has a passed pawn on {_sq(pawn)}{extra}"))
    return facts


# ---------------------------------------------------------------- squares


@_checker("weak_square")
def _weak_square(board: chess.Board, color: chess.Color) -> list[Fact]:
    enemy = not color
    if not (board.pieces_mask(chess.KNIGHT, enemy) | board.pieces_mask(chess.BISHOP, enemy)):
        return []
    ranks = (2, 3) if color == chess.WHITE else (5, 4)  # third and fourth rank from color's side
    enemy_pawns = board.pieces(chess.PAWN, enemy)
    facts = []
    for rank in ranks:
        for file in range(2, 6):  # c- to f-file
            square = chess.square(file, rank)
            if board.piece_type_at(square) == chess.PAWN:
                continue
            if _pawns_could_attack(board, color, square):
                continue
            if not (board.attackers(enemy, square) & enemy_pawns):
                continue
            facts.append(Fact("weak_square", color, (_sq(square),),
                              f"{_sq(square)} is a weak square for {color_name(color)}: no pawn can cover it "
                              f"and an enemy pawn supports it"))
    return facts


@_checker("outpost")
def _outpost(board: chess.Board, color: chess.Color) -> list[Fact]:
    own_pawns = board.pieces(chess.PAWN, color)
    facts = []
    for square in chess.SQUARES:
        if not 3 <= _rel_rank(square, color) <= 5:
            continue
        occupant = board.piece_at(square)
        if occupant is not None and occupant.piece_type == chess.PAWN:
            continue
        if not (board.attackers(color, square) & own_pawns):
            continue
        if _pawns_could_attack(board, not color, square):
            continue
        if occupant is not None and occupant.color == color and occupant.piece_type in (chess.KNIGHT, chess.BISHOP):
            text = (f"{color_name(color)}'s {chess.piece_name(occupant.piece_type)} on {_sq(square)} sits on an "
                    f"outpost: supported by a pawn and safe from enemy pawns")
        else:
            text = (f"{_sq(square)} is an outpost for {color_name(color)}: supported by a pawn, "
                    f"and no enemy pawn can ever attack it")
        facts.append(Fact("outpost", color, (_sq(square),), text))
    return facts


# ---------------------------------------------------------------- pieces


def _rook_files(board: chess.Board, color: chess.Color, want_open: bool) -> list[Fact]:
    facts = []
    for square in board.pieces(chess.ROOK, color):
        file_mask = chess.BB_FILES[chess.square_file(square)]
        own = board.pieces_mask(chess.PAWN, color) & file_mask
        theirs = board.pieces_mask(chess.PAWN, not color) & file_mask
        if own:
            continue
        file_name = chess.FILE_NAMES[chess.square_file(square)]
        if want_open and not theirs:
            facts.append(Fact("rook_open_file", color, (_sq(square),),
                              f"{color_name(color)}'s rook on {_sq(square)} controls the open {file_name}-file"))
        elif not want_open and theirs:
            facts.append(Fact("rook_semi_open_file", color, (_sq(square),),
                              f"{color_name(color)}'s rook on {_sq(square)} presses down the half-open "
                              f"{file_name}-file"))
    return facts


@_checker("rook_open_file")
def _rook_open_file(board: chess.Board, color: chess.Color) -> list[Fact]:
    return _rook_files(board, color, want_open=True)


@_checker("rook_semi_open_file")
def _rook_semi_open_file(board: chess.Board, color: chess.Color) -> list[Fact]:
    return _rook_files(board, color, want_open=False)


@_checker("bad_bishop")
def _bad_bishop(board: chess.Board, color: chess.Color) -> list[Fact]:
    pawns = board.pieces_mask(chess.PAWN, color)
    total = chess.popcount(pawns)
    facts = []
    for square in board.pieces(chess.BISHOP, color):
        dark = bool(chess.BB_DARK_SQUARES & chess.BB_SQUARES[square])
        mask = chess.BB_DARK_SQUARES if dark else chess.BB_LIGHT_SQUARES
        same = chess.popcount(pawns & mask)
        if same >= 3 and 3 * same >= 2 * total:
            shade = "dark" if dark else "light"
            facts.append(Fact("bad_bishop", color, (_sq(square),),
                              f"{color_name(color)}'s bishop on {_sq(square)} is bad: {same} of {total} own pawns "
                              f"stand on {shade} squares"))
    return facts


def _has_bishop_pair(board: chess.Board, color: chess.Color) -> bool:
    bishops = board.pieces_mask(chess.BISHOP, color)
    return bool(bishops & chess.BB_DARK_SQUARES) and bool(bishops & chess.BB_LIGHT_SQUARES)


@_checker("bishop_pair")
def _bishop_pair(board: chess.Board, color: chess.Color) -> list[Fact]:
    if not _has_bishop_pair(board, color) or _has_bishop_pair(board, not color):
        return []
    squares = tuple(_sq(s) for s in board.pieces(chess.BISHOP, color))
    return [Fact("bishop_pair", color, squares, f"{color_name(color)} has the bishop pair")]
