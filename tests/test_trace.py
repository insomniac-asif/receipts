"""Tests for the data model and both loaders."""

import pytest

from receipts.trace import (
    Trace,
    from_openai_messages,
    load_trace,
)


def test_load_native_schema():
    data = {
        "name": "t",
        "turns": [
            {
                "role": "assistant",
                "text": "banning now",
                "tool_calls": [{"id": "c1", "name": "ban_user", "arguments": {"user_id": "5"}}],
            },
            {"role": "tool", "results": [{"tool_call_id": "c1", "output": "banned"}]},
        ],
    }
    trace = load_trace(data)
    assert isinstance(trace, Trace)
    assert len(trace.tool_calls()) == 1
    assert trace.tool_calls()[0].name == "ban_user"
    assert trace.result_by_call_id()["c1"].output == "banned"
    assert not trace.result_by_call_id()["c1"].failed


def test_native_schema_bare_list():
    trace = load_trace([{"role": "assistant", "text": "hi"}])
    assert len(trace.turns) == 1


def test_native_json_string_arguments():
    data = {
        "turns": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "f", "arguments": "{\"a\": 1}"}],
            }
        ]
    }
    trace = load_trace(data)
    assert trace.tool_calls()[0].arguments == {"a": 1}


def test_error_field_marks_failure():
    data = {
        "turns": [
            {"role": "tool", "results": [{"tool_call_id": "c1", "error": "boom"}]}
        ]
    }
    trace = load_trace(data)
    assert trace.result_by_call_id()["c1"].failed


def test_openai_adapter_basic():
    messages = [
        {"role": "user", "content": "ban them"},
        {
            "role": "assistant",
            "content": "banning",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "ban_user", "arguments": "{\"user_id\": \"9\"}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "content": "User 9 banned."},
        {"role": "assistant", "content": "done, i banned the user"},
    ]
    trace = from_openai_messages(messages, name="oa")
    calls = trace.tool_calls()
    assert len(calls) == 1
    assert calls[0].name == "ban_user"
    assert calls[0].arguments == {"user_id": "9"}
    # The tool result is routed back so it is discoverable by call id.
    assert trace.result_by_call_id()["call_abc"].output == "User 9 banned."
    assert "banned the user" in trace.assistant_text()


def test_openai_adapter_is_error_flag():
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "function": {"name": "update_config", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "nope", "is_error": True},
    ]
    trace = from_openai_messages(messages)
    assert trace.result_by_call_id()["c1"].failed


def test_openai_adapter_structured_content():
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "i created the role"}],
        }
    ]
    trace = from_openai_messages(messages)
    assert "created the role" in trace.assistant_text()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "other_result",
    [
        {"tool_call_id": "c1", "output": "banned"},
        {"tool_call_id": "c1", "output": "another outcome"},
        {"tool_call_id": "c1", "error": "denied"},
    ],
    ids=["identical", "different-success", "contradictory"],
)
def test_duplicate_results_refuse_to_choose_an_outcome(other_result, reverse):
    results = [{"tool_call_id": "c1", "output": "banned"}, other_result]
    if reverse:
        results.reverse()
    trace = load_trace([
        {"role": "tool", "results": [result]} for result in results
    ])

    with pytest.raises(ValueError) as exc:
        trace.result_by_call_id()
    assert str(exc.value) == "ambiguous tool-event IDs: duplicate result IDs: 'c1'"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("same_turn", [False, True])
def test_duplicate_call_ids_refuse_to_link_a_result(reverse, same_turn):
    calls = [
        {"id": "c1", "name": "ban_user"},
        {"id": "c1", "name": "update_config"},
    ]
    if reverse:
        calls.reverse()
    turns = (
        [{"role": "assistant", "tool_calls": calls}]
        if same_turn else
        [{"role": "assistant", "tool_calls": [call]} for call in calls]
    )
    turns.append({"role": "tool", "results": [{"tool_call_id": "c1", "output": "ok"}]})

    with pytest.raises(ValueError) as exc:
        load_trace(turns).result_by_call_id()
    assert str(exc.value) == "ambiguous tool-event IDs: duplicate call IDs: 'c1'"


def test_ambiguity_lists_all_duplicate_ids_in_stable_order():
    turns = [
        {"role": "assistant", "tool_calls": [
            {"id": call_id, "name": "ban_user"} for call_id in ["z", "a", "z", "a"]
        ]},
        {"role": "tool", "results": [
            {"tool_call_id": call_id, "output": "ok"} for call_id in ["y", "b", "y", "b"]
        ]},
    ]
    expected = (
        "ambiguous tool-event IDs: duplicate call IDs: 'a', 'z'; "
        "duplicate result IDs: 'b', 'y'"
    )
    for ordered_turns in (turns, list(reversed(turns))):
        with pytest.raises(ValueError) as exc:
            load_trace(ordered_turns).result_by_call_id()
        assert str(exc.value) == expected


def test_openai_adapter_preserves_duplicate_results_for_refusal():
    trace = from_openai_messages([
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "ban_user", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "denied", "is_error": True},
        {"role": "tool", "tool_call_id": "c1", "content": "banned"},
    ])
    assert len(trace.turns[0].results) == 2
    with pytest.raises(ValueError, match="duplicate result IDs: 'c1'"):
        trace.result_by_call_id()
