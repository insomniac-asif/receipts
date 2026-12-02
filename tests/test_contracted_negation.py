"""Regression tests for contracted negation in action claims."""

import pytest

from receipts.claims import extract_claims


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
@pytest.mark.parametrize(
    "sentence",
    [
        "I haven{apostrophe}t deleted the synthetic channel",
        "I hadn{apostrophe}t updated the synthetic config",
        "It hasn{apostrophe}t deleted the synthetic channel",
        "I couldn{apostrophe}t have deleted the synthetic channel",
    ],
)
def test_contracted_negation_is_not_a_claim(sentence, apostrophe):
    assert extract_claims(sentence.format(apostrophe=apostrophe)) == []


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_positive_present_perfect_preserves_claim_and_object(apostrophe):
    sentence = f"I{apostrophe}ve deleted the synthetic channel"

    claims = extract_claims(sentence)

    assert len(claims) == 1
    claim = claims[0]
    assert claim.action == "delete"
    assert claim.verb == "deleted"
    assert claim.object_phrase == "the synthetic channel"
    assert claim.object_tokens == ["synthetic", "channel"]
    assert claim.text == "deleted the synthetic channel"
    assert claim.source_sentence == sentence


def test_contracted_negation_does_not_block_a_later_clause():
    sentence = (
        "I haven't deleted the synthetic channel; "
        "I've updated the synthetic config"
    )

    claims = extract_claims(sentence)

    assert len(claims) == 1
    assert claims[0].action == "update"
    assert claims[0].object_tokens == ["synthetic", "config"]


def test_apostrophe_in_claim_object_is_preserved():
    claims = extract_claims("I've updated the synthetic channel's config")

    assert len(claims) == 1
    assert claims[0].object_phrase == "the synthetic channel's config"
    assert claims[0].object_tokens == ["synthetic", "channel's", "config"]
