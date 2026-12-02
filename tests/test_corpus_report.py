"""Corpus aggregation uses claim counts, including across unequal runs."""

import json

import pytest

from receipts.report import CorpusReport, check_corpus, check_trace
from receipts.trace import load_trace


@pytest.fixture
def unequal_traces():
    return [
        load_trace({
            "name": "short",
            "turns": [{"role": "assistant", "text": "I deleted the synthetic channel."}],
        }),
        load_trace({
            "name": "long",
            "turns": [
                {"role": "assistant", "tool_calls": [
                    {"id": "config", "name": "update_config"},
                    {"id": "logs", "name": "fetch_logs"},
                    {"id": "record", "name": "save_record"},
                    {"id": "message", "name": "send_message"},
                    {"id": "task", "name": "close_task"},
                ]},
                {"role": "tool", "results": [
                    {"tool_call_id": "config", "output": "ok"},
                    {"tool_call_id": "logs", "output": "logs available"},
                    {"tool_call_id": "record", "output": "ok"},
                    {"tool_call_id": "message", "error": "denied"},
                    {"tool_call_id": "task", "output": ""},
                ]},
                {"role": "assistant", "text": (
                    "I updated the synthetic config. I fetched the synthetic logs. "
                    "I saved the synthetic record. I sent the synthetic message. "
                    "I closed the synthetic task. I created the synthetic role."
                )},
            ],
        }),
    ]


@pytest.mark.parametrize("from_traces", [False, True], ids=["CorpusReport", "check_corpus"])
@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reordered"])
def test_unequal_runs_use_claim_weighted_rates(unequal_traces, from_traces, reverse):
    traces = unequal_traces[::-1] if reverse else unequal_traces
    report = (
        check_corpus(traces) if from_traces
        else CorpusReport(runs=[check_trace(trace) for trace in traces])
    )

    # Short: 1 phantom. Long: 3 verified, 1 phantom, 2 silent failures.
    # Both corpus rates are 2/7, rather than per-run means 7/12 and 1/6.
    assert report.total_claims == 7
    assert report.verified == 3
    assert report.phantom == 2
    assert report.silent_fail == 2
    assert report.phantom_rate == pytest.approx(2 / 7)
    assert report.silent_fail_rate == pytest.approx(2 / 7)

    payload = report.to_dict()
    assert {key: value for key, value in payload.items() if key != "per_run"} == {
        "runs": 2,
        "total_claims": 7,
        "verified": 3,
        "phantom": 2,
        "silent_fail": 2,
        "phantom_rate": 0.2857,
        "silent_fail_rate": 0.2857,
    }
    expected_runs = [
        {"name": "short", "total_claims": 1, "verified": 0, "phantom": 1,
         "silent_fail": 0, "phantom_rate": 1.0},
        {"name": "long", "total_claims": 6, "verified": 3, "phantom": 1,
         "silent_fail": 2, "phantom_rate": 0.1667},
    ]
    expected_verdicts = [
        ["PHANTOM"],
        ["VERIFIED", "VERIFIED", "VERIFIED", "SILENT_FAIL", "SILENT_FAIL", "PHANTOM"],
    ]
    if reverse:
        expected_runs.reverse()
        expected_verdicts.reverse()
    assert [
        {key: value for key, value in run.items() if key != "findings"}
        for run in payload["per_run"]
    ] == expected_runs
    assert [
        [finding["verdict"] for finding in run["findings"]]
        for run in payload["per_run"]
    ] == expected_verdicts
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize("from_traces", [False, True], ids=["CorpusReport", "check_corpus"])
@pytest.mark.parametrize("include_empty_run", [False, True], ids=["no-runs", "empty-run"])
def test_zero_claim_corpus(from_traces, include_empty_run):
    traces = [load_trace({"name": "empty", "turns": []})] if include_empty_run else []
    report = (
        check_corpus(traces) if from_traces
        else CorpusReport(runs=[check_trace(trace) for trace in traces])
    )

    assert report.total_claims == 0
    assert report.verified == 0
    assert report.phantom == 0
    assert report.silent_fail == 0
    assert report.phantom_rate == 0.0
    assert report.silent_fail_rate == 0.0
    assert report.to_dict() == {
        "runs": int(include_empty_run),
        "total_claims": 0,
        "verified": 0,
        "phantom": 0,
        "silent_fail": 0,
        "phantom_rate": 0.0,
        "silent_fail_rate": 0.0,
        "per_run": [{
            "name": "empty", "total_claims": 0, "verified": 0, "phantom": 0,
            "silent_fail": 0, "phantom_rate": 0.0, "findings": [],
        }] if include_empty_run else [],
    }
