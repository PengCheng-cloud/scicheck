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

from fake_llm import FakeLLM  # noqa: E402
from scicheck.corpus import load_corpus  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402
from scicheck.tokenize import tokenize  # noqa: E402


def fake_encoder(texts):
    """Stands in for the embedding model: counts words in 64 boxes. Enough to test the plumbing."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        for w in tokenize(text):
            out[row, zlib.crc32(w.encode()) % 64] += 1
    return out + 1e-3


@pytest.fixture(scope="session")
def library():
    return Pipeline(load_corpus(ROOT / "tests" / "mini_library.jsonl"), encoder=fake_encoder)


@pytest.fixture()
def llm():
    server = FakeLLM()
    yield server
    server.close()
