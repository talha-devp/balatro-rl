# balatro-rl

Reinforcement-learning agents for the card game Balatro (CMP4501 course project), trained and evaluated in the
[Jackdaw](https://github.com/TylerFlar/jackdaw-balatro) headless simulator (Rust engine, Gymnasium API).
The real game is **not** needed. Everything runs on CPU.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

This installs Jackdaw 0.4.0 (prebuilt wheel), Gymnasium, PyTorch (CPU), Stable-Baselines3 and sb3-contrib.
Windows and Linux (x86_64) wheels are selected automatically; on macOS, add the matching file from the
[v0.4.0 release](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v0.4.0).

Check the installation (random agent, simulation speed, a short MaskablePPO run):

```bash
uv run python scripts/smoke_test.py
```

## Evaluation protocol

Every agent plays the same games: test seeds `10000000 + k` (k < 200, used during development), a final holdout
set `30000000 + k` (used once, for the final numbers), and validation seeds `20000000 + k` (checkpoint selection
during training). The metric is the number of blinds beaten per run (24 = the run is won).

```bash
# any agent: blinds beaten, shop behaviour and per-game results as JSON
uv run python scripts/shop_stats.py --episodes 200 --agent random --agent smart --out results/baselines.json
uv run python scripts/shop_stats.py --episodes 200 --agent approxq=runs/approxq/<run> --out results/<run>.json
# where runs end (ante, blind, boss) and per-game results
uv run python scripts/death_analysis.py --agent approxq=runs/approxq/<run> --episodes 200
```

Agent specifications for `--agent`:

| Spec | Agent |
|---|---|
| `random`, `smart` | uniformly random legal action; Jackdaw's rule-based agent |
| `ppo=<model.zip>`, `dqn=<model.pt>` | MaskablePPO / index-based DQN models |
| `approxq=<run dir>[:final]` | linear Q-learning agent (best or final weights) |
| `neuralq=<run dir>[:final]` | neural (candidate-conditioned) Q-learning agent |
| `simshop=<run dir>:<buy>:<samples>:<replace>` | a Q-learning hand policy with model-based joker buying and replacement |

## Reproduce the results

**Linear Q-learning (Method A)**, 5 seeds, with sampled lookahead for discards:

```bash
for s in 0 1 2 3 4; do
  uv run python scripts/train_approx_q.py --episodes 1500 --eval-every 250 --reward blinds \
      --full-actions --lookahead 6 --explore smart --seed $s --run-name la6-seed$s
done
```

Without `--lookahead 6` it trains the variant without lookahead. Other options used in the ablations:
`--scorer estimate` (heuristic score estimate instead of the engine), `--reward shaped:...` (Jackdaw's shaped reward),
no `--full-actions` (only the environment's sampled action table), `--alpha`, `--alpha-decay`,
`--learn-shop --shop-scope jokers|full` (learn shop decisions), `--shaping 0.3` (potential-based shaping).

**Neural Q-learning (Method B)**, 3 seeds:

```bash
for s in 0 1 2; do
  uv run python scripts/train_neural_q.py --episodes 1500 --full-actions --lookahead 6 --seed $s --run-name nq-seed$s
done
```

**Best agent** (Q-learning hand policy + model-based shop), on the final holdout games:

```bash
uv run python scripts/shop_stats.py --episodes 200 --seed-base 30000000 \
    --agent "simshop=runs/approxq/la6-seed0:0.1:12:0.1" --out results/final/best-seed0.json
```

**Deep RL baselines:** MaskablePPO (`third_party/jackdaw_examples/train_maskable_ppo.py`, Jackdaw's reference setup)
and index-based Double DQN (`scripts/train_dqn.py`, evaluate with `scripts/eval_dqn.py`).

Training writes `runs/<algo>/<run>/` (config, `progress.csv`, `eval.csv`, weights or models); `runs/` is not tracked.
A file named `STOP` in a run directory ends training early and keeps the weights. `scripts/run_status.py` prints the
state of all runs as JSON.

## Figures and replays

```bash
uv run python scripts/plot_curves.py                      # learning curves -> results/figures/
uv run python scripts/record_replays.py --seeds 10000000 10000003 \
    --agent "random|random|Random" --agent "smart|smart|Rule-based" \
    --agent "best|simshop=runs/approxq/la6-seed0:0.1:12:0.1|Our agent"
python -m http.server --directory website                  # open http://localhost:8000/replay.html
```

## Code layout

| File | Purpose |
|---|---|
| `scripts/approxq_agent.py` | features, hybrid agent (learned hand decisions, rule-based or model-based shop) |
| `scripts/train_approx_q.py` | linear (approximate) Q-learning |
| `scripts/train_neural_q.py` | candidate-conditioned neural Q-learning (replay, target network, Double DQN target) |
| `scripts/lookahead.py` | sampled draws for discard decisions |
| `scripts/joker_sim.py` | simulation-based joker values (the simulator used as a model) |
| `scripts/train_dqn.py`, `scripts/eval_dqn.py` | index-based Double DQN baseline |
| `scripts/shop_stats.py`, `scripts/death_analysis.py` | evaluation |
| `scripts/record_game.py`, `website/` | replay recorder and viewer, project page |

## Third-party code

`third_party/jackdaw_examples/` holds the training/evaluation examples from
[jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro/tree/main/examples) (MIT License, © 2026 Tyler Flar;
see the `LICENSE` file there).
