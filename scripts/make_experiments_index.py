"""configs/ + results/ -> EXPERIMENTS.md, the one-page index of every experiment.

    python scripts/make_experiments_index.py          # rewrite EXPERIMENTS.md
    python scripts/make_experiments_index.py --check  # exit 1 if it is out of date

EXPERIMENTS.md is generated, never edited by hand, like paper/tables/ (CLAUDE.md rule 2). Owner
and date come from git history, so run it from a full clone, not a shallow one.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from petinterp.experiments import collect, render  # noqa: E402

OUT = REPO / "EXPERIMENTS.md"


def main(argv: list[str]) -> int:
    text = render(collect(REPO), REPO)
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print("EXPERIMENTS.md is out of date: python scripts/make_experiments_index.py")
            return 1
        return 0
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(OUT)
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
