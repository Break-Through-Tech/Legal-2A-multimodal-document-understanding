"""Offline by default: made-up data in temp folders and a stand-in language model.

Every test not marked 'live' is blocked from the network, the real dataset and the SigLIP model, and ignores .env.
"""

import json
import socket
from types import SimpleNamespace

import datasets
import pytest
from PIL import Image

from legal2a import config, embed, pipeline

PATENT = {
    "type": "object",
    "properties": {"title": {"type": ["string", "null"]}, "number": {"type": ["string", "null"]}},
}
GOOD_ANSWER = '{"title": "A better hinge", "number": "123"}'


def _blocked(*args, **kwargs):
    raise AssertionError("offline test tried to use the network, the real dataset or the SigLIP model")


@pytest.fixture(autouse=True)
def offline(request, monkeypatch, tmp_path):
    """Point every setting at temp folders with default values, and block anything external."""
    if request.node.get_closest_marker("live"):
        return
    schemas, embeddings, outputs = tmp_path / "schemas", tmp_path / "embeddings", tmp_path / "outputs"
    for folder in (schemas, embeddings):
        folder.mkdir()
    for name in ("PATENT", "PAY_IN_SHEET", "CHART", "NUTRITION"):
        (schemas / f"{name}.json").write_text(json.dumps(PATENT))
    (schemas / "_freeform.json").write_text('["CHART", "NUTRITION"]')
    settings = dict(
        SCHEMAS_DIR=schemas,
        EMBEDDINGS_DIR=embeddings,
        OUTPUTS_DIR=outputs,
        TEST_PAGES_DIR=tmp_path / "pages",
        CLASSIFIER=outputs / "classifier.joblib",
        PREDICTIONS=outputs / "predictions.csv",
        EXTRACTION_TEST=outputs / "extraction_test.csv",
        RESULTS=str(tmp_path / "results.csv"),
        C=100.0,
        THRESHOLD=0.80,
        EMPTY_BELOW=0.30,
        APP_MAX_WAIT=60.0,
        LLM_API_KEY="",
        LLM_MODEL="fake-model",
        LLM_BASE_URL="http://localhost.invalid/v1",
        LLM_MAX_TOKENS=900,
        SCHEMA_MIN_FREQ=0.5,
        SCHEMA_MIN_FIELDS=20,
        SCHEMA_MAX_FIELDS=100,
        SCHEMA_FREE_BELOW=5,
    )
    for name, value in settings.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(datasets, "load_dataset", _blocked)
    monkeypatch.setattr(embed, "_load", _blocked)
    monkeypatch.setattr(pipeline, "_artifact", None)


class FakeLLM:
    """Stand-in for the model client. Each reply is an answer string, (answer, finish_reason) or an exception.

    The last reply repeats. Every request is kept in .requests.
    """

    def __init__(self, *replies):
        self.replies = list(replies) or [GOOD_ANSWER]
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        content, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        choice = SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))
        return SimpleNamespace(choices=[choice])


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture
def page():
    return Image.new("RGB", (120, 160), "white")


@pytest.fixture
def schema():
    return PATENT


@pytest.fixture
def clock(monkeypatch):
    """A fake clock for the extraction code: sleeping only moves the clock, and is recorded."""
    from legal2a import extract

    state = SimpleNamespace(now=0.0, slept=[])

    def sleep(seconds):
        state.slept.append(seconds)
        state.now += seconds

    monkeypatch.setattr(extract, "time", SimpleNamespace(monotonic=lambda: state.now, sleep=sleep))
    return state
