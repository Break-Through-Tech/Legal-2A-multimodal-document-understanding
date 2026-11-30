"""Offline check of the batch run and review rule with a FAKE model client. Usage: python tests/test_run.py"""

import contextlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
from PIL import Image

from legal2a import batch, config
from legal2a import extract as llm
from legal2a.__main__ import main as cli
from legal2a.extract import extract, short_error
from legal2a.review import CUT_OFF, NO_STRUCTURE, UNREADABLE, review_reasons

llm_client = llm.make_client  # the real one, before fakes replace it


def prompt_schema(kw):
    return json.loads(kw["messages"][1]["content"][0]["text"].split("Schema:\n", 1)[1])


class FakeClient:
    calls = 0

    def __init__(self):
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        FakeClient.calls += 1
        schema = prompt_schema(kw)
        return NS(choices=[NS(message=NS(content=json.dumps({k: "x" for k in schema["properties"]})))])


llm.make_client = FakeClient
out = os.path.join(tempfile.mkdtemp(), "r.csv")
batch.main(["--limit", "4", "--out", out])
n1 = FakeClient.calls
r = pd.read_csv(out)
assert len(r) == 4
batch.main(["--limit", "6", "--out", out])
r = pd.read_csv(out)  # resume: the 4 finished pages are skipped and the limit applies to new ones
assert len(r) == 10 and r.id.is_unique, r.id.tolist()
assert {"review_reason", "filled", "json_valid"} <= set(r.columns)
print("fake-client test OK, fake LLM calls:", FakeClient.calls)


# empty extraction (all nulls) must flag review with reason "extraction empty"
class NullClient(FakeClient):
    def create(self, **kw):
        schema = prompt_schema(kw)
        return NS(choices=[NS(message=NS(content=json.dumps({k: None for k in schema["properties"]})))])


llm.make_client = NullClient
out2 = os.path.join(tempfile.mkdtemp(), "r.csv")
batch.main(["--limit", "2", "--out", out2])
r2 = pd.read_csv(out2)
assert r2.review_reason.str.contains("extraction empty", regex=False).any(), r2
print("empty-extraction rule OK")
assert r2.json_valid.dropna().astype(bool).all(), r2  # the fake answer really was parsed and validated


# cut-off output must flag review, even when the JSON still parses
def cut_client(content, finish):
    class Cut(FakeClient):
        def create(self, **kw):
            return NS(choices=[NS(finish_reason=finish, message=NS(content=content))])

    return Cut


page = Image.new("RGB", (100, 100), "white")
schema = {"type": "object", "properties": {"title": {"type": ["string", "null"]}}}
ok_doc = dict(type="PAY_IN_SHEET", needs_review=False)
e = extract(page, schema, cut_client('{"title": "x"}', "length")(), model="fake")
assert e["valid"] and e["truncated"] and review_reasons(ok_doc, e) == [CUT_OFF], e
unreadable_answers = ['{"title": "x', "I cannot read this page.", "", "[1, 2]", '{"title": "x"} and {"ti']
for bad in unreadable_answers:  # not a cut-off: the API said "stop"
    e = extract(page, schema, cut_client(bad, "stop")(), model="fake")
    reasons = review_reasons(ok_doc, e)
    assert e["unreadable"] and not e["truncated"] and UNREADABLE in reasons and CUT_OFF not in reasons, (bad, e)


class Rejected(FakeClient):
    def create(self, **kw):
        raise RuntimeError("Error code: 400 - {'code': 'json_validate_failed'}")


e = extract(page, schema, Rejected(), model="fake")
assert review_reasons(ok_doc, e) == [UNREADABLE, "extraction empty"], e
e = extract(page, schema, cut_client('{"title": "x"}', "stop")(), model="fake")
assert not e["truncated"] and review_reasons(ok_doc, e) == [], e

llm.make_client = cut_client('{"title": "x"}', "length")
out3 = os.path.join(tempfile.mkdtemp(), "r.csv")
batch.main(["--limit", "2", "--out", out3])
x = pd.read_csv(out3).dropna(subset=["json_valid"])
assert len(x) and x.review_reason.str.contains(CUT_OFF, regex=False).all() and x.needs_review.all(), x
print("cut-off rule OK")

# free-form classes always go to review, even when confident and fully extracted
full = dict(filled=1.0, truncated=False)
for cls in ("CHART", "NUTRITION"):
    assert review_reasons(dict(type=cls, needs_review=False), full) == [NO_STRUCTURE], cls
assert review_reasons(dict(type="PATENT", needs_review=False), full) == []
batch.predict = lambda img: dict(type="CHART", confidence=0.99, angle=0, needs_review=False)
llm.make_client = FakeClient
out4 = os.path.join(tempfile.mkdtemp(), "r.csv")
batch.main(["--limit", "1", "--out", out4])
y = pd.read_csv(out4)
assert y.needs_review.all() and y.review_reason.str.contains(NO_STRUCTURE, regex=False).all(), y
print("free-form rule OK")

# provider errors become one short sentence
for msg in ("Error code: 413 - request too large", "Request is still too large at the smallest size."):
    assert "413" in short_error(RuntimeError(msg)), msg
assert (
    short_error(RuntimeError("still rate limited after 6 tries")) == "Rate limit reached, try again in a few minutes."
)
print("short error messages OK")

# rate limit: an app call (max_wait) gives up within 60 s; a batch call keeps retrying. Fake clock, no real waiting.
clock, slept, calls = [0.0], [], []


def fake_sleep(s):
    slept.append(s)
    clock[0] += s


llm.time = NS(monotonic=lambda: clock[0], sleep=fake_sleep)


def limited(msg):
    class Limited(FakeClient):
        def create(self, **kw):
            calls.append(1)
            raise RuntimeError(msg)

    return Limited()


def run_limited(msg, **kw):
    slept.clear()
    calls.clear()
    try:
        extract(page, schema, limited(msg), model="fake", **kw)
    except Exception as ex:
        return short_error(ex)
    raise AssertionError("expected a rate-limit error")


long_wait = "Error code: 429 - tokens per day: Used 199413. Please try again in 12m1.5s."
assert run_limited(long_wait, max_wait=60) == "Rate limit reached, try again in about 13 minutes."
assert slept == [] and len(calls) == 1, (slept, calls)
assert run_limited("Error code: 429 - Please try again in 1h2m3s.", max_wait=60).endswith("about 63 minutes.")
assert run_limited("Error code: 429 - Please try again in 25s.", max_wait=60).endswith("about 1 minute.")
assert slept == [26, 26], slept
run_limited("Error code: 429", max_wait=60)
assert sum(slept) <= 60, slept
run_limited(long_wait)
assert len(calls) == 6 and slept == [90] * 6, (calls, slept)

seen = {}
llm.make_client = lambda **options: (seen.update(options), limited(long_wait))[1]
with contextlib.suppress(RuntimeError):
    extract(page, schema, model="fake", max_wait=60)
assert seen == dict(max_retries=0, timeout=60), seen
print("rate-limit cap OK")

# missing setup gives a message that says what to do, and the command exits with 1
config.EMBEDDINGS_DIR = Path(tempfile.mkdtemp()) / "none"
assert cli(["classify"]) == 1
for attribute, call, hint in (
    ("SCHEMAS_DIR", lambda: review_reasons(ok_doc), "build-schemas"),
    ("LLM_API_KEY", llm_client, ".env"),
):
    setattr(config, attribute, Path("missing") if attribute.endswith("DIR") else "")
    try:
        call()
    except config.SetupError as ex:
        assert hint in str(ex), ex
    else:
        raise AssertionError(attribute)
print("setup messages OK")
