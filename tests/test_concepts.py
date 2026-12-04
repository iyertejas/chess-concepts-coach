import chess
import pytest

from chesscoach.concepts import CHECKERS, CONCEPTS, VOCABULARY, find_facts


def facts_for(fen, concept, color):
    return CHECKERS[concept](chess.Board(fen), color)


def squares(facts):
    return {s for f in facts for s in f.squares}


def test_every_checkable_concept_has_a_checker_and_vice_versa():
    checkable = {c.id for c in VOCABULARY if c.checkable}
    assert checkable == set(CHECKERS)
    assert len(CONCEPTS) == len(VOCABULARY)


def test_isolated_and_passed_pawn():
    fen = "4k3/8/8/8/3P4/8/8/4K3 w - - 0 1"
    assert squares(facts_for(fen, "isolated_pawn", chess.WHITE)) == {"d4"}
    assert squares(facts_for(fen, "passed_pawn", chess.WHITE)) == {"d4"}


def test_pawn_blocked_on_same_file_is_not_passed():
    fen = "4k3/3p4/8/8/3P4/8/8/4K3 w - - 0 1"
    assert facts_for(fen, "passed_pawn", chess.WHITE) == []
    assert facts_for(fen, "passed_pawn", chess.BLACK) == []


def test_doubled_pawns():
    fen = "4k3/8/8/8/2P5/2P5/8/4K3 w - - 0 1"
    facts = facts_for(fen, "doubled_pawns", chess.WHITE)
    assert len(facts) == 1
    assert facts[0].squares == ("c3", "c4")


def test_backward_pawn():
    fen = "4k3/8/8/4p3/2P1P3/3P4/8/4K3 w - - 0 1"
    assert squares(facts_for(fen, "backward_pawn", chess.WHITE)) == {"d3"}


def test_hanging_piece():
    fen = "4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1"
    assert squares(facts_for(fen, "hanging_piece", chess.BLACK)) == {"d5"}
    assert facts_for(fen, "hanging_piece", chess.WHITE) == []


def test_defended_piece_attacked_only_by_king_is_not_hanging():
    fen = "8/8/8/8/8/3k4/3n4/4K3 w - - 0 1"  # knight d2 defended by king d3, attacked by king e1
    assert "d2" not in squares(facts_for(fen, "hanging_piece", chess.BLACK))


def test_fork():
    fen = "4k3/8/8/8/R7/2n5/4K3/8 w - - 0 1"  # knight c3 attacks king e2 and rook a4
    facts = facts_for(fen, "fork", chess.BLACK)
    assert len(facts) == 1
    assert facts[0].squares[0] == "c3"
    assert set(facts[0].squares[1:]) == {"e2", "a4"}


def test_pin():
    fen = "4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1"
    facts = facts_for(fen, "pinned_piece", chess.WHITE)
    assert len(facts) == 1
    assert facts[0].squares == ("d2", "b4")


def test_trapped_bishop():
    fen = "2k5/B1p5/1p6/8/8/8/r7/4K3 w - - 0 1"
    assert squares(facts_for(fen, "trapped_piece", chess.WHITE)) == {"a7"}


def test_rook_files():
    assert squares(facts_for("4k3/8/8/8/8/8/8/3RK3 w - - 0 1", "rook_open_file", chess.WHITE)) == {"d1"}
    semi = "4k3/8/3p4/8/8/8/8/3RK3 w - - 0 1"
    assert facts_for(semi, "rook_open_file", chess.WHITE) == []
    assert squares(facts_for(semi, "rook_semi_open_file", chess.WHITE)) == {"d1"}


def test_outpost():
    occupied = facts_for("4k3/8/8/3N4/4P3/8/8/4K3 w - - 0 1", "outpost", chess.WHITE)
    assert "d5" in squares(occupied)
    assert any("knight on d5 sits on an outpost" in f.text for f in occupied)
    # a black c-pawn could still advance to c6 and attack d5
    assert "d5" not in squares(facts_for("4k3/2p5/8/3N4/4P3/8/8/4K3 w - - 0 1", "outpost", chess.WHITE))


def test_outpost_square_without_a_piece():
    # King's Indian after 1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 4. e4 d6 5. Nf3 O-O 6. Be2 Nbd7 7. O-O e5 8. dxe5 dxe5:
    # d4 is an outpost for Black (supported by e5, no White pawn can attack it); d5 is not one for White (...c6)
    board = chess.Board("r1bq1rk1/pppn1pbp/5np1/4p3/2P1P3/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9")
    assert "d4" in squares(CHECKERS["outpost"](board, chess.BLACK))
    assert "d5" not in squares(CHECKERS["outpost"](board, chess.WHITE))


def test_weak_square():
    fen = "4k3/8/3p4/4p3/4P3/5N2/8/4K3 w - - 0 1"
    assert "d5" in squares(facts_for(fen, "weak_square", chess.BLACK))


def test_bad_bishop_and_bishop_pair():
    bad = "4k3/8/8/8/3P1P2/2P1P3/8/2B1K3 w - - 0 1"
    assert squares(facts_for(bad, "bad_bishop", chess.WHITE)) == {"c1"}
    pair = "4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1"
    assert squares(facts_for(pair, "bishop_pair", chess.WHITE)) == {"c1", "f1"}
    assert facts_for(pair, "bishop_pair", chess.BLACK) == []


def test_development_lag():
    board = chess.Board()
    for san in ["e4", "e6", "Nf3", "a6", "Bc4", "h6", "Nc3", "a5"]:
        board.push_san(san)
    lag = CHECKERS["development_lag"](board, chess.BLACK)
    assert len(lag) == 1
    assert set(lag[0].squares) == {"b8", "g8", "c8", "f8"}
    assert CHECKERS["development_lag"](board, chess.WHITE) == []


def test_uncastled_king():
    fen = "r2qk2r/8/8/8/8/8/8/R2QK2R w KQkq - 0 15"
    assert squares(facts_for(fen, "uncastled_king", chess.WHITE)) == {"e1"}


def test_weak_king_shelter():
    fen = "4k3/3q4/8/8/8/8/5P2/6K1 w - - 0 1"
    facts = facts_for(fen, "weak_king_shelter", chess.WHITE)
    assert len(facts) == 1
    assert "g- and h-files" in facts[0].text


def test_back_rank_weakness():
    assert squares(facts_for("r5k1/8/8/8/8/8/5PPP/6K1 w - - 0 1", "back_rank_weakness", chess.WHITE)) == {"g1"}
    assert facts_for("r5k1/8/8/8/8/7P/5PP1/6K1 w - - 0 1", "back_rank_weakness", chess.WHITE) == []


def test_starting_position_has_no_tactical_facts():
    facts = find_facts(chess.Board())
    assert not [f for f in facts if CONCEPTS[f.concept].category == "tactics"]


@pytest.mark.parametrize("fact_concept", sorted(CHECKERS))
def test_fact_beneficiary_is_defined(fact_concept):
    assert CONCEPTS[fact_concept].good_for_owner in (True, False)
