"""Record the example checks that the page shows. Uses the real model; the answers are kept as they are.

    python scripts/record_demo.py

The page shows them so a visitor can read real results without a model key. They show every kind
of outcome, also a miss. A claim that is already recorded is never asked again, so nobody can
repeat it until it looks good; only its note is updated.
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.agent import check_claim, check_papers  # noqa: E402
from scicheck.api import DEMO_RUNS  # noqa: E402
from scicheck.config import load_settings  # noqa: E402
from scicheck.corpus import paper_from_text  # noqa: E402
from scicheck.llm_client import LLMClient  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402

EXAMPLES = json.loads((ROOT / "scripts" / "demo_claims.json").read_text(encoding="utf-8"))

if __name__ == "__main__":
    settings, library, runs = load_settings(), Pipeline.load(), []
    old = {r["answer"]["claim"]: r for r in json.loads(DEMO_RUNS.read_text(encoding="utf-8"))} if DEMO_RUNS.exists() else {}
    for e in EXAMPLES:
        if e["claim"] in old:
            runs.append({**old[e["claim"]], "note": e["note"]})
            continue
        client = LLMClient(settings)
        a = (check_papers(e["claim"], [paper_from_text("own-1", e["text"])], client) if "text" in e
             else check_claim(e["claim"], library, client))
        runs.append({"date": date.today().isoformat(), "note": e["note"], "answer": a.to_dict()})
        print(a.label, a.claim)
    DEMO_RUNS.write_text(json.dumps(runs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
