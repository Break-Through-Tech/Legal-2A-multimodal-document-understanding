"""Offline check of run_all with a FAKE LLM client (no network calls to any LLM). Usage: python test_run_all.py"""
import json, re, os, tempfile
from types import SimpleNamespace as NS
import pandas as pd, run_all
from PIL import Image
from extract_grok import extract
from pipeline import review_reasons, CUT_OFF, UNREADABLE, NO_STRUCTURE

def prompt_schema(kw):
    return json.loads(kw["messages"][1]["content"][0]["text"].split("Schema:\n", 1)[1])

class FakeClient:
    calls = 0
    def __init__(self): self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        FakeClient.calls += 1
        schema = prompt_schema(kw)
        return NS(choices=[NS(message=NS(content=json.dumps({k: "x" for k in schema["properties"]})))])

run_all.make_client = FakeClient
out = os.path.join(tempfile.mkdtemp(), "r.csv")
run_all.main(["--limit", "4", "--out", out]); n1 = FakeClient.calls
r = pd.read_csv(out); assert len(r) == 4
run_all.main(["--limit", "6", "--out", out]); r = pd.read_csv(out)     # resume: 4 skipped, 6 new -> 10 rows total? no: limit applies to new ones
assert len(r) == 10 and r.id.is_unique, r.id.tolist()
assert {"review_reason", "filled", "json_valid"} <= set(r.columns)
print("fake-client test OK, fake LLM calls:", FakeClient.calls)

# empty extraction (all nulls) must flag review with reason "extraction empty"
class NullClient(FakeClient):
    def create(self, **kw):
        schema = prompt_schema(kw)
        return NS(choices=[NS(message=NS(content=json.dumps({k: None for k in schema["properties"]})))])
run_all.make_client = NullClient; out2 = os.path.join(tempfile.mkdtemp(), "r.csv")
run_all.main(["--limit", "2", "--out", out2]); r2 = pd.read_csv(out2)
assert r2.review_reason.str.contains("extraction empty", regex=False).any(), r2
print("empty-extraction rule OK")
assert r2.json_valid.dropna().astype(bool).all(), r2            # the fake answer really was parsed and validated

# cut-off output must flag review, even when the JSON still parses
def cut_client(content, finish):
    class Cut(FakeClient):
        def create(self, **kw): return NS(choices=[NS(finish_reason=finish, message=NS(content=content))])
    return Cut

page = Image.new("RGB", (100, 100), "white"); schema = {"type": "object", "properties": {"title": {"type": ["string", "null"]}}}
ok_doc = dict(type="PAY_IN_SHEET", needs_review=False)
e = extract(page, schema, cut_client('{"title": "x"}', "length")(), model="fake")
assert e["valid"] and e["truncated"] and review_reasons(ok_doc, e) == [CUT_OFF], e
for bad in ('{"title": "x', "I cannot read this page.", "", "[1, 2]", '{"title": "x"} and {"ti'):   # not a cut-off: the API said "stop"
    e = extract(page, schema, cut_client(bad, "stop")(), model="fake")
    reasons = review_reasons(ok_doc, e)
    assert e["unreadable"] and not e["truncated"] and UNREADABLE in reasons and CUT_OFF not in reasons, (bad, e)

class Rejected(FakeClient):
    def create(self, **kw): raise RuntimeError("Error code: 400 - {'code': 'json_validate_failed'}")
e = extract(page, schema, Rejected(), model="fake")
assert review_reasons(ok_doc, e) == [UNREADABLE, "extraction empty"], e
e = extract(page, schema, cut_client('{"title": "x"}', "stop")(), model="fake")
assert not e["truncated"] and review_reasons(ok_doc, e) == [], e

run_all.make_client = cut_client('{"title": "x"}', "length"); out3 = os.path.join(tempfile.mkdtemp(), "r.csv")
run_all.main(["--limit", "2", "--out", out3]); x = pd.read_csv(out3).dropna(subset=["json_valid"])
assert len(x) and x.review_reason.str.contains(CUT_OFF, regex=False).all() and x.needs_review.all(), x
print("cut-off rule OK")

# free-form classes always go to review, even when confident and fully extracted
full = dict(filled=1.0, truncated=False)
for cls in ("CHART", "NUTRITION"):
    assert review_reasons(dict(type=cls, needs_review=False), full) == [NO_STRUCTURE], cls
assert review_reasons(dict(type="PATENT", needs_review=False), full) == []
run_all.predict = lambda img: dict(type="CHART", confidence=0.99, angle=0, needs_review=False)
run_all.make_client = FakeClient; out4 = os.path.join(tempfile.mkdtemp(), "r.csv")
run_all.main(["--limit", "1", "--out", out4]); y = pd.read_csv(out4)
assert y.needs_review.all() and y.review_reason.str.contains(NO_STRUCTURE, regex=False).all(), y
print("free-form rule OK")

# provider errors become one short sentence
from extract_grok import short_error
for msg, code in (("Error code: 429 - rate limit", "429"), ("still rate limited after 6 tries", "429"), ("Error code: 413 - request too large", "413"),
                  ("Request is still too large at the smallest size.", "413")):
    out_msg = short_error(RuntimeError(msg)); assert code in out_msg and "\n" not in out_msg, (msg, out_msg)
print("short error messages OK")
