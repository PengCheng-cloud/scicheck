"""Does the floor stop claims that have nothing to do with the library? No language model is needed.

    python scripts/off_topic.py          writes results/v2/off_topic.json

These 12 claims were written by hand. The first tries of this kind showed that the old floor never stopped
anything. So this is a small check of a repair, not a test on unseen data.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.core import CoreFinder, closest, pick  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402

CLAIMS = ("The moon is made of cheese.", "The Eiffel Tower is in Paris.", "Bitcoin will rise next year.",
          "Berlin has the best public transport in Europe.", "asdf qwer zxcv", "My cat likes to sleep on the keyboard.",
          "Interest rates in Germany went down in 2024.", "The new phone has a better camera.", "Coffee improves memory.",
          "Vitamin C cures the common cold.", "Football players run more than ten kilometres per match.",
          "React is faster than Angular.")

if __name__ == "__main__":
    library = Pipeline.load()
    finder = CoreFinder(library)
    rows = []
    for claim in CLAIMS:
        ranked = finder.rank(claim, library.retrieve(claim))
        near = round(closest(pick(ranked)), 3)
        rows.append({"claim": claim, "closest": near, "best core score": ranked[0].score, "stopped": near < finder.floor})
        print("stopped" if rows[-1]["stopped"] else "asked  ", f"{near:.3f}  {ranked[0].score:.2f}  {claim}")
    out = {"about": "12 claims written by hand, mostly off-topic; the floor stops a claim before the model is asked",
           "floor": finder.floor, "stopped": f"{sum(r['stopped'] for r in rows)}/{len(rows)}", "claims": rows}
    (ROOT / "results" / "v2" / "off_topic.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
