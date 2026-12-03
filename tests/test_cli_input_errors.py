"""Input failures are CLI errors, independent of findings and output flags."""

import json

import pytest

from receipts import cli


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("synthetic trace missing"),
        PermissionError("synthetic trace unreadable"),
        ValueError("synthetic invalid trace"),
    ],
    ids=["missing", "unreadable", "malformed"],
)
@pytest.mark.parametrize("flags", [[], ["--json"], ["--no-fail"]])
def test_loader_errors_return_input_error(monkeypatch, capsys, error, flags):
    def fail_load(path):
        raise error

    monkeypatch.setattr(cli, "load_trace_file", fail_load)

    assert cli.main(["check", "synthetic.json", *flags]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("receipts:")
    assert "synthetic.json" in captured.err
    assert str(error) in captured.err
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err


def test_missing_file_returns_input_error(tmp_path, capsys):
    path = tmp_path / "missing.json"

    assert cli.main(["check", str(path)]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "missing.json" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    "content",
    [
        b"{",
        b"\xff",
        b"null",
        b'{"turns": 1}',
        b'{"turns": [null]}',
        b'{"turns": [{"tool_calls": [null]}]}',
    ],
    ids=["json", "utf8", "root", "turns", "turn", "tool-call"],
)
def test_malformed_files_return_input_error(tmp_path, capsys, content):
    path = tmp_path / "malformed.json"
    path.write_bytes(content)

    assert cli.main(["check", str(path)]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("receipts:")
    assert "malformed.json" in captured.err
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("directory", [False, True])
def test_invalid_corpus_emits_no_partial_report(tmp_path, capsys, directory):
    good = tmp_path / "a-good.json"
    good.write_text('{"turns": []}', encoding="utf-8")
    bad = tmp_path / "b-bad.json"
    bad.write_text("{", encoding="utf-8")
    paths = [str(tmp_path)] if directory else [str(good), str(bad)]

    assert cli.main(["check", *paths, "--json", "--no-fail"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "b-bad.json" in captured.err
    assert "a-good.json" not in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("file_count", [1, 2], ids=["trace", "corpus"])
@pytest.mark.parametrize(
    "verdict, flags, expected_code",
    [
        ("verified", [], 0),
        ("phantom", [], 1),
        ("phantom", ["--no-fail"], 0),
        ("silent_fail", [], 1),
        ("silent_fail", ["--no-fail"], 0),
    ],
)
def test_valid_trace_exit_codes(
    tmp_path, capsys, file_count, verdict, flags, expected_code
):
    turns = [{"role": "assistant", "text": "i banned the user"}]
    if verdict != "phantom":
        turns[0]["tool_calls"] = [{"id": "c1", "name": "ban_user"}]
        result = {"tool_call_id": "c1", "output": "banned"}
        if verdict == "silent_fail":
            result["error"] = "denied"
        turns.append({"role": "tool", "results": [result]})
    paths = []
    for index in range(file_count):
        path = tmp_path / f"trace-{index}.json"
        path.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        paths.append(str(path))

    assert cli.main(["check", *paths, "--json", *flags]) == expected_code

    captured = capsys.readouterr()
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["total_claims"] == file_count
    assert report[verdict] == file_count


def test_unexpected_loader_errors_propagate(monkeypatch):
    def fail_load(path):
        raise RuntimeError("synthetic loader defect")

    monkeypatch.setattr(cli, "load_trace_file", fail_load)

    with pytest.raises(RuntimeError, match="synthetic loader defect"):
        cli.main(["check", "synthetic.json"])


def test_report_errors_are_not_input_errors(tmp_path, monkeypatch):
    path = tmp_path / "valid.json"
    path.write_text('{"turns": []}', encoding="utf-8")

    def fail_report(trace):
        raise ValueError("synthetic report defect")

    monkeypatch.setattr(cli, "check_trace", fail_report)

    with pytest.raises(ValueError, match="synthetic report defect"):
        cli.main(["check", str(path)])
