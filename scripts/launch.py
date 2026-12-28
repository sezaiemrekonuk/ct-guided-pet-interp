"""Start, watch and collect runs on MareNostrum 5 or Colab from a terminal (person or agent).

    python scripts/launch.py mn5 check | setup | submit EXP_ID.. | status | log EXP_ID | pull | cancel EXP_ID
    python scripts/launch.py colab check | open | submit EXP_ID.. | status | stop

Every command is explained in docs/launching.md. --dry-run prints the commands without running them.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from petinterp.launch import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
