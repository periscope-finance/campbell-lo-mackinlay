"""Ch.1 Introduction: framing inventory."""

import json
from pathlib import Path

from src.registry import BY_ID, by_chapter

OUT = Path(__file__).resolve().parent.parent / "reports" / "ch1_data.json"


def main():
    rows = [[sid, BY_ID[sid][1], BY_ID[sid][2]] for sid, _c, _n, _t in by_chapter(1)]
    sections = [{
        "key": "ch1_inventory",
        "title": "Ch.1 inventory: joint-hypothesis framing",
        "narrative": (
            "Ch.1 frames financial econometrics as joint tests of market efficiency + equilibrium "
            "model, and maps the book's twelve chapters. No estimator or strategy is specified; "
            "testable content is in Ch.2–12 and tested there."
        ),
        "table": {"headers": ["id", "item", "tier"], "rows": rows},
        "notes": [r[0] for r in rows],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch1", "rulings": []},
            "chapter": 1, "title": "Introduction", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
