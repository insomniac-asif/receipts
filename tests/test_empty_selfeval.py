import pytest

from receipts import cli, selfeval


def test_evaluate_rejects_empty_dataset():
    with pytest.raises(ValueError, match="self-evaluation dataset is empty"):
        selfeval.evaluate([])


def test_selfeval_cli_exposes_empty_dataset_as_error(monkeypatch, capsys):
    monkeypatch.setattr(selfeval, "load_gold", lambda: [])

    code = cli.main(["selfeval", "--json"])
    captured = capsys.readouterr()

    assert code == 2
    assert captured.out == ""
    assert captured.err == "receipts: self-evaluation dataset is empty\n"
