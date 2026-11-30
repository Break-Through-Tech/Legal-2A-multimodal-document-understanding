"""Calling the model: cut-off and unreadable answers, retries, rate limits (429) and large requests (413)."""

import json

import httpx
import openai
import pytest

from legal2a import config
from legal2a import extract as llm
from legal2a.review import CUT_OFF, INVALID, UNREADABLE, review_reasons

GOOD = '{"title": "A better hinge", "number": "123"}'
PAGE_OK = dict(type="PATENT", needs_review=False)
DAILY_LIMIT = "Error code: 429 - tokens per day: Used 199413. Please try again in 12m1.5s."


def api_error(cls, status, message):
    """A real error object from the client library."""
    response = httpx.Response(status, request=httpx.Request("POST", "http://localhost.invalid"))
    return cls(message, response=response, body=None)


# --- answers ---
def test_good_answer(page, schema, fake_llm):
    client = fake_llm(GOOD)
    result = llm.extract(page, schema, client)
    assert result["valid"] and not result["truncated"] and not result["unreadable"] and result["filled"] == 1.0
    assert review_reasons(PAGE_OK, result) == []
    request = client.requests[0]
    assert (request["model"], request["max_tokens"], request["temperature"]) == ("fake-model", 900, 0)


def test_cut_off_is_flagged_even_when_the_json_parses(page, schema, fake_llm):
    result = llm.extract(page, schema, fake_llm((GOOD, "length")))
    assert result["valid"] and result["truncated"] and not result["unreadable"]
    assert review_reasons(PAGE_OK, result) == [CUT_OFF]


@pytest.mark.parametrize(
    "answer", ['{"title": "x', "I cannot read this page.", "", "[1, 2]", '{"title": "x"} and {"ti']
)
def test_unreadable_answer_is_not_called_cut_off(page, schema, fake_llm, answer):
    result = llm.extract(page, schema, fake_llm(answer))
    reasons = review_reasons(PAGE_OK, result)
    assert result["unreadable"] and not result["truncated"]
    assert UNREADABLE in reasons and CUT_OFF not in reasons


def test_cut_off_and_unreadable_are_both_reported(page, schema, fake_llm):
    result = llm.extract(page, schema, fake_llm(('{"title": "x', "length")))
    assert review_reasons(PAGE_OK, result) == [CUT_OFF, UNREADABLE, "extraction empty"]


@pytest.mark.parametrize("message", ["json_validate_failed", "max completion tokens reached"])
def test_answer_rejected_by_the_api_is_unreadable(page, schema, fake_llm, message):
    result = llm.extract(page, schema, fake_llm(RuntimeError(f"Error code: 400 - {message}")))
    assert not result["valid"]
    assert review_reasons(PAGE_OK, result) == [UNREADABLE, "extraction empty"]


def test_invalid_answer_is_asked_again_once(page, schema, fake_llm):
    client = fake_llm('{"title": 5}', GOOD)
    result = llm.extract(page, schema, client)
    assert result["valid"] and len(client.requests) == 2
    assert "failed validation" in client.requests[1]["messages"][-1]["content"]


def test_still_invalid_after_the_retry(page, schema, fake_llm):
    client = fake_llm('{"title": 5}')
    result = llm.extract(page, schema, client)
    assert not result["valid"] and result["errors"] and len(client.requests) == 2
    assert review_reasons(PAGE_OK, result) == [INVALID]


def test_parse_json_accepts_a_code_fence():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_prompt_schema_is_compacted(schema):
    assert llm.compact_schema(schema) == {
        "type": "object",
        "properties": {"title": {"type": "string"}, "number": {"type": "string"}},
    }


# --- 413: request too large ---
def test_large_request_is_shrunk(page, schema, fake_llm):
    too_big = RuntimeError("Error code: 413 - request too large")
    client = fake_llm(too_big, too_big, GOOD)
    assert llm.extract(page.resize((2000, 2000)), schema, client)["valid"]
    sizes = [len(r["messages"][1]["content"][1]["image_url"]["url"]) for r in client.requests]
    assert len(sizes) == 3 and sizes[0] > sizes[2]


def test_still_too_large_at_the_smallest_size(page, schema, fake_llm):
    client = fake_llm(RuntimeError("Error code: 413 - request too large"))
    with pytest.raises(RuntimeError, match="still too large") as caught:
        llm.extract(page, schema, client)
    assert len(client.requests) == len(llm.LEVELS)
    assert llm.short_error(caught.value) == "This page is too large for the model's request limit (413)."


def test_413_inside_a_rate_limit_message_is_a_rate_limit(page, schema, fake_llm, clock):
    error = RuntimeError(DAILY_LIMIT)
    assert llm.is_rate_limit(error) and not llm.too_large(error)
    client = fake_llm(error)
    with pytest.raises(RuntimeError):
        llm.extract(page, schema, client, max_wait=60)
    assert len(client.requests) == 1  # no shrink-and-retry calls


def test_status_code_decides_for_real_library_errors():
    limited = api_error(openai.RateLimitError, 429, "Used 199413, request too large")
    big = api_error(openai.APIStatusError, 413, "rate_limit_exceeded: request too large")
    assert llm.is_rate_limit(limited) and not llm.too_large(limited)
    assert llm.too_large(big) and not llm.is_rate_limit(big)
    assert "413" in llm.short_error(big)


# --- 429: rate limit ---
@pytest.mark.parametrize(
    ("text", "seconds"),
    [("try again in 25s", 25), ("try again in 12m1.5s", 721.5), ("try again in 1h2m3s", 3723), ("try later", None)],
)
def test_retry_after(text, seconds):
    assert llm.retry_after(RuntimeError(text)) == seconds


@pytest.mark.parametrize(
    ("asked", "expected"),
    [("12m1.5s", "about 13 minutes."), ("1h2m3s", "about 63 minutes."), ("2m", "about 2 minutes.")],
)
def test_app_gives_up_at_once_on_a_long_wait(page, schema, fake_llm, clock, asked, expected):
    client = fake_llm(RuntimeError(f"Error code: 429 - Please try again in {asked}."))
    with pytest.raises(RuntimeError) as caught:
        llm.extract(page, schema, client, max_wait=60)
    assert llm.short_error(caught.value) == f"Rate limit reached, try again in {expected}"
    assert clock.slept == [] and len(client.requests) == 1


@pytest.mark.parametrize("message", ["Error code: 429 - Please try again in 25s.", "Error code: 429"])
def test_app_never_waits_more_than_the_limit(page, schema, fake_llm, clock, message):
    with pytest.raises(RuntimeError):
        llm.extract(page, schema, fake_llm(RuntimeError(message)), max_wait=60)
    assert 0 < sum(clock.slept) <= 60


def test_app_recovers_after_a_short_wait(page, schema, fake_llm, clock):
    client = fake_llm(RuntimeError("Error code: 429 - Please try again in 5s."), GOOD)
    assert llm.extract(page, schema, client, max_wait=60)["valid"]
    assert clock.slept == [6]


def test_batch_run_keeps_retrying(page, schema, fake_llm, clock):
    client = fake_llm(RuntimeError(DAILY_LIMIT))
    with pytest.raises(RuntimeError, match="still rate limited") as caught:
        llm.extract(page, schema, client)
    assert len(client.requests) == 6 and clock.slept == [90] * 6
    assert llm.short_error(caught.value) == "Rate limit reached, try again in a few minutes."


def test_app_client_has_no_hidden_retries(page, schema, fake_llm, clock, monkeypatch):
    options = []
    monkeypatch.setattr(llm, "make_client", lambda **given: (options.append(given), fake_llm(GOOD))[1])
    llm.extract(page, schema, max_wait=60)
    llm.extract(page, schema)
    assert options == [dict(max_retries=0, timeout=60), {}]


# --- setup and the command line ---
def test_other_errors_are_one_short_sentence():
    assert llm.short_error(ValueError("secret\ntraceback")) == "The extraction call failed (ValueError)."


def test_missing_api_key_says_what_to_do():
    with pytest.raises(config.SetupError, match=r"\.env") as caught:
        llm.make_client()
    assert llm.short_error(caught.value) == str(caught.value)


@pytest.mark.parametrize(
    ("document_type", "reply", "status", "calls"),
    [("PATENT", GOOD, "AUTO", 1), ("CHART", GOOD, "NEEDS REVIEW", 1), ("Unknown", GOOD, "NEEDS REVIEW", 0)],
)
def test_extract_command(page, fake_llm, monkeypatch, tmp_path, capsys, document_type, reply, status, calls):
    from legal2a import pipeline

    result = dict(type=document_type, confidence=0.99, angle=0, needs_review=document_type == "Unknown")
    monkeypatch.setattr(pipeline, "predict", lambda image: result)
    client = fake_llm(reply)
    monkeypatch.setattr(llm, "make_client", lambda **options: client)
    page.save(tmp_path / "page.png")
    llm.main([str(tmp_path / "page.png")])
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == status and len(client.requests) == calls
