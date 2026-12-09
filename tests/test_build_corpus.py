"""自带论文库的构建脚本：文件夹 / CSV 两种输入，产物能直接被 Pipeline 加载。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from scicheck.pipeline import Pipeline

_spec = importlib.util.spec_from_file_location(
    "build_corpus", Path(__file__).resolve().parents[1] / "scripts" / "build_corpus.py")
build_corpus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_corpus)


def test_folder_of_text_files_becomes_loadable_corpus(tmp_path):
    src = tmp_path / "papers"
    src.mkdir()
    (src / "statins.txt").write_text(
        "Statins and LDL\nStatins are widely used. Statins reduce LDL cholesterol.", encoding="utf-8")
    (src / "coffee.md").write_text(
        "# Caffeine and sleep\nCaffeine delays sleep onset. Sleep quality decreases.", encoding="utf-8")
    (src / "empty.txt").write_text("", encoding="utf-8")
    rows = build_corpus.build(src)
    assert [r["doc_id"] for r in rows] == ["coffee", "statins"]
    assert rows[0]["title"] == "Caffeine and sleep" and len(rows[1]["sentences"]) == 2

    out = tmp_path / "corpus.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ans = Pipeline.load(out, retriever="hash").answer("Statins reduce LDL cholesterol", judge_mode="rules")
    assert ans.doc.doc_id == "statins"


def test_csv_input_and_duplicate_ids(tmp_path):
    csv_path = tmp_path / "a.csv"
    csv_path.write_text("doc_id,title,abstract,year\np1,T1,One sentence. Two sentences.,2020\n"
                        "p2,T2,,2021\n", encoding="utf-8")
    rows = build_corpus.build(csv_path)
    assert len(rows) == 1 and rows[0]["year"] == "2020"       # 空摘要的行被跳过

    csv_path.write_text("doc_id,title,abstract\np1,A,x y z.\np1,B,u v w.\n", encoding="utf-8")
    try:
        build_corpus.build(csv_path)
    except SystemExit as e:
        assert "duplicate" in str(e)
    else:
        raise AssertionError("duplicate ids should be rejected")
