# balatro-rl

CMP4501 reinforcement learning project: agents that learn to play Balatro, trained in the
[Jackdaw](https://github.com/TylerFlar/jackdaw-balatro) headless simulator (Rust engine, Gymnasium API).
The real game is **not** needed.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

This installs Jackdaw 0.4.0 (prebuilt Windows wheel), Gymnasium, PyTorch (CPU), Stable-Baselines3 and sb3-contrib.
Windows and Linux (x86_64) wheels are selected automatically; on macOS, add the matching file from the
[v0.4.0 release](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v0.4.0).

## Check the installation

```bash
uv run python scripts/smoke_test.py
```

Runs 20 episodes with a random legal-action agent, prints the observation/action spaces and the
simulation speed, and trains MaskablePPO for 2,048 steps. It ends with `KURULUM TAMAM`.

## Baselines

```bash
uv run python scripts/eval_baselines.py --episodes 200 --out results/baselines.json
```

## Train MaskablePPO

```bash
uv run python third_party/jackdaw_examples/train_maskable_ppo.py \
    --timesteps 5000000 --eval-freq 500000 --run-dir runs/ppo --run-name seed0 --seed 0
```

Logs (TensorBoard), checkpoints and `best_model.zip` go to `runs/ppo/<run-name>/`.
Create a file named `STOP` in that folder to end training early; `--resume <model.zip>` continues a run.

## Third-party code

`third_party/jackdaw_examples/` holds the training/evaluation examples from
[jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro/tree/main/examples) (MIT License, © 2026 Tyler Flar; see the `LICENSE` file there).
