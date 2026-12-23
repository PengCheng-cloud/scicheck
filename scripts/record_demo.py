"""Record the example checks that the page shows. Uses the real model; the answers are kept as they are.

    python scripts/record_demo.py                 writes src/scicheck/demo_runs.json
    python scripts/record_demo.py --out FILE      writes another file, for a try

The page shows them so a visitor can read real results without a model key. The claims were chosen
for what the search finds and what the experts marked, not for the answer of the model, and every
answer is shown, also a wrong one. A claim that is already recorded is never asked again, so nobody
can repeat it until it looks good; only its note is updated.

Two things are not a recording: a check that failed ("not checked", there is no answer yet), and an
entry of version 1, which has no board. These claims are asked by the next start of this script.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.agent import check_claim, check_papers  # noqa: E402
from scicheck.answer import CHECKED  # noqa: E402
from scicheck.api import DEMO_RUNS, with_abstracts  # noqa: E402
from scicheck.config import Settings, load_settings  # noqa: E402
from scicheck.core import CoreFinder  # noqa: E402
from scicheck.corpus import paper_from_text  # noqa: E402
from scicheck.llm_client import LLMClient  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402

CLAIMS = ROOT / "scripts" / "demo_claims.json"


def recorded(path: Path) -> dict:
    """claim -> its recording, without entries of version 1."""
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return {r["answer"]["claim"]: r for r in runs if "board" in r["answer"]}


def record(examples: List[dict], library: Pipeline, settings: Settings, out: Path) -> List[str]:
    """Ask every claim that has no recording yet. Returns the claims whose check failed."""
    runs, failed, finder = recorded(out), [], CoreFinder(library)

    def save() -> None:
        """After every answer, so a stop in the middle loses none and nobody has to ask twice."""
        rows = [{**runs[e["claim"]], "note": e["note"]} for e in examples if e["claim"] in runs]
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for e in examples:
        if e["claim"] in runs:
            continue
        client = LLMClient(settings)
        papers = [paper_from_text(f"own-{i}", text) for i, text in enumerate(e.get("texts", []), 1)]
        if papers:                               # the finder of the library knows how rare a word is
            answer = check_papers(e["claim"], papers, client, finder=finder)
        else:
            answer = check_claim(e["claim"], library, client, finder=finder)
        print(answer.label or answer.reason, "|", answer.claim, "|", answer.calls, "calls")
        if answer.status != CHECKED:
            failed.append(e["claim"])
            continue
        # Own texts are saved for the reader, after the check. Abstracts of the library are not copied into
        # the recording: api.py adds them when the page asks.
        runs[e["claim"]] = {"date": date.today().isoformat(), "note": e["note"],
                            "answer": with_abstracts(answer.to_dict(), {d.doc_id: d for d in papers})}
        save()
    save()
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Record the example checks of the page with the real model.")
    ap.add_argument("--out", type=Path, default=DEMO_RUNS)
    missing = record(json.loads(CLAIMS.read_text(encoding="utf-8")), Pipeline.load(), load_settings(), ap.parse_args().out)
    if missing:
        sys.exit("Not recorded, please start again later: " + "; ".join(missing))
