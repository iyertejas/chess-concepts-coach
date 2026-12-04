import json

import chess
import pytest

from chesscoach.extract import build_prompt, extract_file, label_comment, parse_response, verify_label

ISOLATED = "4k3/8/8/8/3P4/8/8/4K3 w - - 0 1"


def fake_llm(answer):
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return answer

    llm.prompts = prompts
    return llm


def test_parse_response_tolerates_code_fences():
    text = 'Here you go:\n```json\n{"concepts": [{"concept": "fork", "color": "white", "squares": []}], ' \
           '"other": ["tempo"]}\n```'
    concepts, other = parse_response(text)
    assert concepts == [{"concept": "fork", "color": "white", "squares": []}]
    assert other == ["tempo"]


def test_parse_response_rejects_non_json():
    with pytest.raises(ValueError):
        parse_response("no idea")


def test_verify_label():
    board = chess.Board(ISOLATED)
    assert verify_label({"concept": "isolated_pawn", "color": "white", "squares": ["d4"]}, [board]).verified is True
    assert verify_label({"concept": "isolated_pawn", "color": "black", "squares": []}, [board]).verified is False
    assert verify_label({"concept": "passed_pawn", "color": "white", "squares": ["e4"]}, [board]).verified is False
    assert verify_label({"concept": "kingside_attack", "color": "white", "squares": []}, [board]).verified is None
    assert verify_label({"concept": "made_up", "color": "white", "squares": []}, [board]).reason == "unknown concept"
    assert verify_label({"concept": "isolated_pawn", "color": "white", "squares": ["z9"]}, [board]).verified is False


def test_label_comment_keeps_only_verified_or_uncheckable_labels():
    answer = json.dumps({"concepts": [
        {"concept": "isolated_pawn", "color": "white", "squares": ["d4"], "evidence": "lonely d-pawn"},
        {"concept": "doubled_pawns", "color": "white", "squares": ["d4"], "evidence": "d-pawn"},
        {"concept": "initiative", "color": "white", "squares": [], "evidence": "is a target"},
    ], "other": []})
    llm = fake_llm(answer)
    record = label_comment({"fen": ISOLATED, "comment": "White's lonely d-pawn is a target."}, llm)
    assert [l["concept"] for l in record["labels"]] == ["isolated_pawn", "initiative"]
    assert [l["concept"] for l in record["dropped"]] == ["doubled_pawns"]
    assert "lonely d-pawn" in llm.prompts[0]


def test_label_comment_checks_position_after_move():
    board = chess.Board()
    for san in ["e4", "d5"]:
        board.push_san(san)
    fen = board.fen()
    answer = json.dumps({"concepts": [{"concept": "hanging_piece", "color": "black", "squares": [],
                                       "evidence": "grabs the pawn"}]})
    record = label_comment({"fen": fen, "move": "exd5", "comment": "White grabs the pawn."}, fake_llm(answer))
    assert record["move"] == "exd5"
    # after exd5 no black piece is hanging, so the label is dropped
    assert record["labels"] == []
    assert record["dropped"][0]["reason"] == "not found on the board"


def test_extract_file(tmp_path):
    src = tmp_path / "comments.jsonl"
    src.write_text(json.dumps({"fen": ISOLATED, "comment": "Isolated d-pawn."}) + "\n"
                   + json.dumps({"fen": ISOLATED, "move": "Kz9", "comment": "bad move"}) + "\n")
    out = tmp_path / "labels.jsonl"
    llm = fake_llm('{"concepts": [{"concept": "isolated_pawn", "color": "white", "squares": ["d4"], '
                   '"evidence": "Isolated d-pawn"}]}')
    counts = extract_file(src, out, llm)
    assert counts == {"comments": 2, "verified": 1, "unchecked": 0, "dropped": 0, "errors": 1}
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert lines[0]["labels"][0]["verified"] is True
    assert "error" in lines[1]


def test_prompt_lists_vocabulary():
    prompt = build_prompt(ISOLATED, None, "comment")
    assert "minority_attack" in prompt and "isolated_pawn" in prompt


def test_candidate_concepts(tmp_path):
    from chesscoach.extract import candidate_concepts

    path = tmp_path / "labels.jsonl"
    rows = [{"other": ["Overloaded queen", "zwischenzug"]}, {"other": ["overloaded queen!"]}, {"other": []}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert candidate_concepts(path) == [("overloaded queen", 2)]
    assert ("zwischenzug", 1) in candidate_concepts(path, min_count=1)


def test_labels_need_supporting_words_in_the_comment():
    from chesscoach.extract import evidence_in_comment

    assert evidence_in_comment("lonely  D-pawn!", "White's lonely d-pawn is a target.")
    assert not evidence_in_comment("", "anything")
    answer = json.dumps({"concepts": [
        {"concept": "pawn_break", "color": "white", "squares": [], "evidence": "Velimirovic Attack"},
        {"concept": "initiative", "color": "white", "squares": [], "evidence": "takes the initiative"},
    ]})
    record = label_comment({"fen": ISOLATED, "comment": "Fischer liked the Velimirovic Attack."}, fake_llm(answer))
    assert [l["concept"] for l in record["labels"]] == ["pawn_break"]  # quoted, unchecked: kept
    assert record["dropped"][0]["reason"] == "no supporting words in the comment"
