"""Record the same test seeds for several agents and write website/replays/index.json.

    uv run python scripts/record_replays.py --seeds 10000000 10000003 10000011 \
        --agent "random|random|Random" --agent "smart|smart|Rule-based (smart agent)" \
        --agent "approxq|approxq=runs/approxq/s2-full-la6|Approx. Q-learning + lookahead"

Each --agent is "<file prefix>|<agent spec for shop_stats>|<label shown in the viewer>".
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website" / "replays"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--agent", action="append", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in a.agent:
        prefix, agent, label = spec.split("|")
        for seed in a.seeds:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "record_game.py"), "--agent", agent,
                            "--label", label, "--seed", str(seed), "--out", str(OUT / f"{prefix}-{seed}.json")],
                           check=True)
    index = []
    for f in sorted(OUT.glob("*.json")):
        if f.name == "index.json":
            continue
        g = json.loads(f.read_text(encoding="utf-8"))
        index.append({"file": f.name, "label": f"{g['agent']} — seed {g['seed']} ({g['blinds_beaten']} blinds)",
                      "blinds": g["blinds_beaten"]})
    index.sort(key=lambda r: (-r["blinds"], r["file"]))
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    print(f"{len(index)} replays indexed in {OUT / 'index.json'}")


if __name__ == "__main__":
    main()
