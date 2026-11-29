"""Print the state of every training run under runs/ as JSON (standard library only).

    python scripts/run_status.py [--root <project dir>]

For each run directory runs/<algo>/<name>/: target and current env steps, steps/s, state
(running, done, stopped), the periodic validation results and the latest training metrics.
PPO runs are read from their log (runs/<algo>/<name>/train.log or logs/<name>.log), DQN runs
from progress.csv and eval.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

EVAL = re.compile(r"^\[(eval|eval_sampled) @ ([\d,]+)\] ante ([\d.]+), blinds ([\d.]+), wins ([\d.]+)%")
ROW = re.compile(r"^\|\s+(\w+)\s+\|\s+([-\d.e+]+)\s+\|")
FINISHED = re.compile(r"^([\d,]+) steps in ([\d.]+) min")
RESUMED = re.compile(r"_(\d+)_steps")
ACTIVE_SECONDS = 600  # a log written to within this window counts as a running job


def read_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return [line.strip() for line in text.split("\n") if line.strip()]


def ppo_run(run: Path, root: Path) -> dict:
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    resumed = RESUMED.search(config.get("resume") or "")
    target = int(config.get("timesteps", 0)) + (int(resumed.group(1)) if resumed else 0)
    log = next((p for p in (run / "train.log", root / "logs" / f"{run.name}.log") if p.exists()), None)
    info = {"target": target, "steps": 0, "fps": None, "evals": [], "train": {}, "finished": False}
    if log:
        info["log"] = str(log)
        info["mtime"] = log.stat().st_mtime
        latest: dict = {}
        for line in read_lines(log):
            m = EVAL.match(line)
            if m:
                info["evals"].append({"kind": m.group(1), "steps": int(m.group(2).replace(",", "")),
                                      "ante": float(m.group(3)), "blinds": float(m.group(4)),
                                      "win": float(m.group(5)) / 100})
                continue
            m = ROW.match(line)
            if m:
                latest[m.group(1)] = float(m.group(2))
                continue
            if FINISHED.match(line):
                info["finished"] = True
        info["steps"] = int(latest.get("total_timesteps", 0))
        info["fps"] = latest.get("fps")
        info["train"] = {k: latest[k] for k in ("blinds_beaten", "ante_reached", "win_rate", "ep_rew_mean", "ep_len_mean") if k in latest}
    return info


def dqn_run(run: Path) -> dict:
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    info = {"target": int(config.get("timesteps", 0)), "steps": 0, "fps": None, "evals": [], "train": {},
            "finished": (run / "final_model.pt").exists()}
    progress = run / "progress.csv"
    if progress.exists():
        info["mtime"] = progress.stat().st_mtime
        rows = list(csv.DictReader(progress.open(encoding="utf-8")))
        if rows:
            last = rows[-1]
            info["steps"] = int(float(last["timesteps"]))
            info["fps"] = float(last["fps"])
            info["train"] = {"blinds_beaten": float(last["blinds_beaten"]), "ante_reached": float(last["ante_reached"]),
                             "win_rate": float(last["win_rate"]), "epsilon": float(last["epsilon"]),
                             "loss": float(last["loss"])}
    evals = run / "eval.csv"
    if evals.exists():
        for row in csv.DictReader(evals.open(encoding="utf-8")):
            info["evals"].append({"kind": "eval", "steps": int(float(row["timesteps"])),
                                  "ante": float(row["ante_reached"]), "blinds": float(row["blinds_beaten"]),
                                  "win": float(row["win_rate"])})
    return info


def approxq_run(run: Path) -> dict:
    """Approximate Q-learning runs count episodes, not env steps: steps/target are episodes."""
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    info = {"target": int(config.get("episodes", 0)), "steps": 0, "fps": None, "evals": [], "train": {},
            "finished": (run / "weights_final.json").exists() or (run / "model_final.pt").exists(), "unit": "episodes"}
    progress = run / "progress.csv"
    if progress.exists():
        info["mtime"] = progress.stat().st_mtime
        rows = list(csv.DictReader(progress.open(encoding="utf-8")))
        if rows:
            last = rows[-1]
            info["steps"] = int(float(last["episodes"]))
            # episodes per second, so the remaining time works out in the same unit
            info["fps"] = float(last["fps"]) * info["steps"] / max(1.0, float(last["timesteps"]))
            info["train"] = {"blinds_beaten": float(last["blinds_beaten"]), "ante_reached": float(last["ante_reached"]),
                             "win_rate": float(last["win_rate"]), "epsilon": float(last["epsilon"])}
    evals = run / "eval.csv"
    if evals.exists():
        for row in csv.DictReader(evals.open(encoding="utf-8")):
            info["evals"].append({"kind": "eval", "steps": int(float(row["episodes"])),
                                  "ante": float(row["ante_reached"]), "blinds": float(row["blinds_beaten"]),
                                  "win": float(row["win_rate"])})
    return info


def collect(root: Path) -> dict:
    now = time.time()
    runs = []
    for algo_dir in sorted((root / "runs").glob("*")):
        if not algo_dir.is_dir():
            continue
        for run in sorted(algo_dir.iterdir()):
            if not run.is_dir() or not (run / "config.json").exists():
                continue
            algo = algo_dir.name
            info = {"dqn": dqn_run, "approxq": approxq_run, "neuralq": approxq_run}.get(algo, lambda r: ppo_run(r, root))(run)
            recent = now - info.get("mtime", 0) < ACTIVE_SECONDS
            if (run / "DONE").exists() or (info["target"] and info["steps"] >= info["target"]):
                state = "done"
            elif recent and not (info["finished"] and algo in ("dqn", "approxq", "neuralq")):
                state = "running"
            elif info["finished"]:
                state = "done"
            else:
                state = "stopped"
            runs.append({"algo": algo, "name": run.name, "state": state, **info})
    return {"time": now, "root": str(root), "runs": runs}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(collect(p.parse_args().root)))


if __name__ == "__main__":
    main()
