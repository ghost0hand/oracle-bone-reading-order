"""Check that every relative link / image path in the READMEs exists on disk."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)\s]+)\)")
SRC = re.compile(r"""<img[^>]+src=["']([^"']+)["']""")
SKIP = ("http://", "https://", "mailto:", "#")


def main() -> int:
    bad = 0
    for md in [ROOT / "README.md", ROOT / "README.zh.md", ROOT / "grmt" / "README.md"]:
        text = md.read_text(encoding="utf-8")
        for target in LINK.findall(text) + SRC.findall(text):
            if target.startswith(SKIP):
                continue
            path = (md.parent / target.split("#")[0]).resolve()
            if not path.exists():
                print(f"MISSING  {md.name}: {target}")
                bad += 1
    # anchors used in the READMEs must exist as headings
    for md in [ROOT / "README.md", ROOT / "README.zh.md"]:
        text = md.read_text(encoding="utf-8")
        heads = {
            re.sub(r"[^\w\u4e00-\u9fff\- ]", "", h.strip().lower()).replace(" ", "-")
            for h in re.findall(r"^#+\s+(.*)$", text, flags=re.M)
        }
        for target in LINK.findall(text):
            if not target.startswith("#"):
                continue
            anchor = target[1:]
            if anchor not in heads and not any(anchor in h for h in heads):
                print(f"NO-ANCHOR {md.name}: {target}")
                bad += 1
    print("links: OK" if bad == 0 else f"links: {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
