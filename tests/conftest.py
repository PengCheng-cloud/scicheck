"""Shared test setup: no real model, no internet, never the key saved on this computer."""

import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
for name in list(os.environ):
    if name.startswith("SCICHECK_"):
        del os.environ[name]

import scicheck.config  # noqa: E402

scicheck.config.CONFIG_FILE = ROOT / "tests" / "no-such-file.json"
os.environ["SCICHECK_CORPUS"] = str(ROOT / "tests" / "mini_library.jsonl")       # what Pipeline.load() finds in a test

from fake_llm import FakeLLM  # noqa: E402
from scicheck import core  # noqa: E402
from scicheck.corpus import Document, load_corpus  # noqa: E402
from scicheck.dense import DenseIndex  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402
from scicheck.tokenize import tokenize  # noqa: E402

# Simple weights, so a new training run cannot change what these tests see. Floor 0: the model is always asked.
TEST_WEIGHTS = {"weights": {"words": 0.4, "coverage": 0.3, "meaning_title": 0.3}, "raw_low": 0, "raw_high": 1, "floor": 0, "weakest": 0}


def fake_encoder(texts):
    """Stands in for the embedding model: counts words in 64 boxes. Enough to test the plumbing."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        for w in tokenize(text):
            out[row, zlib.crc32(w.encode()) % 64] += 1
    return out + 1e-3


@pytest.fixture(autouse=True)
def simple_weights(monkeypatch):
    """The learned weights are still there: core.load_weights(core.WEIGHTS_FILE)."""
    real = core.load_weights
    monkeypatch.setattr(core, "load_weights", lambda path=None: real(path) if path else TEST_WEIGHTS)


@pytest.fixture(autouse=True)
def no_real_embedding_model(monkeypatch):
    """A search index without an encoder would load the real model and look for it on the internet."""
    real = DenseIndex.__init__
    monkeypatch.setattr(DenseIndex, "__init__", lambda self, texts, cache_dir=None, encoder=None:
                        real(self, texts, cache_dir, encoder or fake_encoder))


@pytest.fixture(scope="session")
def library():
    return Pipeline(load_corpus(ROOT / "tests" / "mini_library.jsonl"), encoder=fake_encoder)


@pytest.fixture(scope="session")
def long_library():
    """Eight abstracts with 10 sentences each, all about one topic, so every search finds several of them."""
    drugs = ["aspirin", "statin", "insulin", "zinc", "garlic", "caffeine", "heparin", "morphine"]
    facts = ["was given to patients", "was compared with placebo", "changed blood pressure", "lowered cholesterol",
             "raised cholesterol", "had no effect on sleep", "was safe in children", "reduced pain after surgery",
             "was stopped in two patients", "needs further study in trials"]
    return Pipeline([Document(f"long{i}", f"A trial of {drug}", tuple(f"The {drug} {fact}, part {i}{n}." for n, fact in enumerate(facts)))
                     for i, drug in enumerate(drugs)], encoder=fake_encoder)


@pytest.fixture()
def llm():
    server = FakeLLM()
    server.replies = [{"grades": [], "next": {"action": "stop", "missing": "a trial about this"}}]
    yield server
    server.close()
