import chess

from chesscoach.concepts import Fact
from chesscoach.review import Moment
from chesscoach.story import game_summary, merge_facts, numbered, standing, tell

# White's queen on d1 guards c2; 19. Qf3? walks away and Black's queen on c8 takes the pawn.
FEN = "2q3k1/8/8/8/8/8/2P5/3Q2K1 w - - 0 19"


def moment(**changes):
    values = dict(ply=36, color=chess.WHITE, fen_before=FEN, played="19. Qf3", best="19. Qd3",
                  win_before=60.0, win_after=22.0, played_line=["Qf3", "Qxc2"], best_line=["Qd3", "Kh8", "Kh1"],
                  material_swing=1)
    values.update(changes)
    return Moment(**values)


def test_standing_words():
    assert standing(95) == "winning" and standing(60) == "slightly better" and standing(50) == "about equal"
    assert standing(22) == "clearly worse" and standing(3) == "lost"


def test_numbered_line():
    board = chess.Board(FEN)
    assert numbered(board, ["Qf3", "Qxc2"]) == "19. Qf3 Qxc2"
    board.push_san("Qf3")
    assert numbered(board, ["Qxc2", "Qd5"]) == "19...Qxc2 20. Qd5"


def test_material_story_leads_with_the_point():
    text = tell(moment())
    assert text.startswith("19. Qf3?? leaves the pawn on c2 unprotected.")
    assert "Black wins the pawn on c2: 19. Qf3 Qxc2." in text
    assert "from slightly better to clearly worse" in text
    assert "19. Qd3" in text and "with Kh1 to follow" in text
    assert "%" not in text


def test_merge_facts_drops_the_duplicate_weak_square():
    weak = Fact("weak_square", chess.WHITE, ("c3",), "c3 is a weak square for White")
    outpost = Fact("outpost", chess.BLACK, ("c3",), "c3 is an outpost for Black")
    other = Fact("weak_square", chess.WHITE, ("c4",), "c4 is a weak square for White")
    assert merge_facts([weak, outpost, other]) == [outpost, other]


def test_positional_story_uses_facts():
    fact = Fact("isolated_pawn", chess.WHITE, ("c2",), "White's pawn on c2 is isolated")
    text = tell(moment(material_swing=0, played_line=["Qf3", "Kh8"], allowed=[fact]))
    assert "White's pawn on c2 is isolated" in text


def test_game_summary():
    class Review:
        headers = {"White": "taj24_7", "WhiteElo": "1650", "Black": "Someone", "BlackElo": "1700",
                   "Opening": "Sicilian Defense", "Result": "0-1"}
        moments = [moment()]

    assert game_summary(Review()) == ("taj24_7 (1650) vs Someone (1700), Sicilian Defense. "
                                      "The turning point was 19. Qf3??. Black won.")


def test_trades_are_netted_out():
    # 24. Qxh7+ Qxh7 25. Rxh7 Kxh7: the queens come off and Black wins the rook for a pawn
    board = chess.Board("6kq/7p/8/8/8/8/7Q/6KR w - - 0 24")
    assert board.is_legal(board.parse_san("Qxh7+"))
    from chesscoach.story import _describe_exchange
    text = _describe_exchange(board, ["Qxh7+", "Qxh7", "Rxh7", "Kxh7"])
    assert text == "after the queens come off, wins the rook on h7 for a pawn"


def test_tactical_facts_are_not_called_strategic():
    fact = Fact("hanging_piece", chess.WHITE, ("c2",), "White's pawn on c2 is attacked and undefended")
    text = tell(moment(material_swing=0, played_line=["Qf3", "Kh8"], allowed=[fact]))
    assert "tactic" in text and "strategic" not in text
