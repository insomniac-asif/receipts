"""Tests for reconciliation / verdict classification."""

import pytest

from receipts.reconcile import Verdict, reconcile
from receipts.report import check_trace
from receipts.trace import from_openai_messages, load_trace


def _verdicts(data):
    return [f.verdict for f in reconcile(load_trace(data))]


def test_verified_when_call_succeeds():
    data = {
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "ban_user", "arguments": {"user_id": "1"}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": "banned"}]},
            {"role": "assistant", "text": "i banned the user"},
        ]
    }
    assert _verdicts(data) == [Verdict.VERIFIED]


def test_phantom_when_no_call():
    data = {"turns": [{"role": "assistant", "text": "i banned the user"}]}
    assert _verdicts(data) == [Verdict.PHANTOM]


def test_silent_fail_on_error_field():
    data = {
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "update_config", "arguments": {}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "error": "denied"}]},
            {"role": "assistant", "text": "i updated the config"},
        ]
    }
    assert _verdicts(data) == [Verdict.SILENT_FAIL]


def test_silent_fail_on_empty_output():
    data = {
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "fetch_logs", "arguments": {}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": ""}]},
            {"role": "assistant", "text": "i fetched the logs"},
        ]
    }
    assert _verdicts(data) == [Verdict.SILENT_FAIL]


def test_silent_fail_on_failure_marker_in_output():
    data = {
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "delete_channel", "arguments": {"channel": "x"}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": "Error: permission denied"}]},
            {"role": "assistant", "text": "i deleted the channel"},
        ]
    }
    assert _verdicts(data) == [Verdict.SILENT_FAIL]


def test_each_call_backs_at_most_one_claim():
    # Only the channel was deleted; the role claim has no backing call.
    data = {
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "delete_channel", "arguments": {"channel": "temp"}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": "deleted"}]},
            {"role": "assistant", "text": "i deleted the temp channel. i also removed the temp role."},
        ]
    }
    verdicts = _verdicts(data)
    assert Verdict.VERIFIED in verdicts
    assert Verdict.PHANTOM in verdicts


def test_report_counts_and_phantom_rate():
    data = {
        "name": "r",
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "ban_user", "arguments": {}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": "ok"}]},
            {"role": "assistant", "text": "i banned the user and posted a note in mod-log"},
        ],
    }
    report = check_trace(load_trace(data))
    assert report.total == 2
    assert report.verified == 1
    assert report.phantom == 1
    assert report.phantom_rate == 0.5
    assert report.trustworthy is False


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("adapter", ["native", "openai"])
@pytest.mark.parametrize("failure", ["explicit-error", "failure-output", "empty-output", "repeated-success"])
def test_duplicate_outcomes_cannot_certify_completion(adapter, failure, reverse):
    other = {
        "explicit-error": {"output": "banned", "error": "denied"},
        "failure-output": {"output": "Error: permission denied"},
        "empty-output": {"output": ""},
        "repeated-success": {"output": "banned"},
    }[failure]
    results = [{"tool_call_id": "c1", "output": "banned"}, {"tool_call_id": "c1", **other}]
    if reverse:
        results.reverse()
    if adapter == "native":
        trace = load_trace([
            {"role": "assistant", "tool_calls": [{"id": "c1", "name": "ban_user"}]},
            *[{"role": "tool", "results": [result]} for result in results],
            {"role": "assistant", "text": "i banned the user"},
        ])
    else:
        trace = from_openai_messages([
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "function": {"name": "ban_user", "arguments": "{}"}}
            ]},
            *[{
                "role": "tool", "tool_call_id": result["tool_call_id"],
                "content": result["output"], "error": result.get("error"),
            } for result in results],
            {"role": "assistant", "content": "i banned the user"},
        ])

    # The public report path must refuse as well; it must not emit VERIFIED.
    for check in (reconcile, check_trace):
        with pytest.raises(ValueError) as exc:
            check(trace)
        assert str(exc.value) == "ambiguous tool-event IDs: duplicate result IDs: 'c1'"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("adapter", ["native", "openai"])
@pytest.mark.parametrize("other_tool", ["ban_user", "update_config"])
def test_duplicate_invocation_ids_cannot_certify_completion(adapter, other_tool, reverse):
    names = ["ban_user", other_tool]
    if reverse:
        names.reverse()
    if adapter == "native":
        trace = load_trace([
            *[{
                "role": "assistant", "tool_calls": [{"id": "c1", "name": name}]
            } for name in names],
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": "banned"}]},
            {"role": "assistant", "text": "i banned the user"},
        ])
    else:
        trace = from_openai_messages([
            *[{
                "role": "assistant", "tool_calls": [
                    {"id": "c1", "function": {"name": name, "arguments": "{}"}}
                ],
            } for name in names],
            {"role": "tool", "tool_call_id": "c1", "content": "banned"},
            {"role": "assistant", "content": "i banned the user"},
        ])

    with pytest.raises(ValueError) as exc:
        reconcile(trace)
    assert str(exc.value) == "ambiguous tool-event IDs: duplicate call IDs: 'c1'"


def test_distinct_invocations_keep_their_own_outcomes():
    trace = load_trace([
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "name": "ban_user"},
            {"id": "c2", "name": "update_config"},
        ]},
        {"role": "tool", "results": [
            {"tool_call_id": "c2", "error": "denied"},
            {"tool_call_id": "c1", "output": "banned"},
        ]},
        {"role": "assistant", "text": "i banned the user. i updated the config."},
    ])
    findings = reconcile(trace)
    assert [finding.verdict for finding in findings] == [Verdict.VERIFIED, Verdict.SILENT_FAIL]
    assert [finding.matched_call.id for finding in findings] == ["c1", "c2"]
    assert [finding.matched_result.tool_call_id for finding in findings] == ["c1", "c2"]
