# Learning to Play Balatro with Q-Learning

**CMP4501 Introduction to Artificial Intelligence · Fall 2026 · Group 12**<br>
Talha Genç (2365352) · Arda Akçın (2367165) · Fatih Kaan Doğan (2201585)

🌐 **Project website:** https://talha-devp.github.io/balatro-rl/ <br>
🎮 **Replay viewer (step through our agent's games):** https://talha-devp.github.io/balatro-rl/replay.html

We teach an agent to play the card game **Balatro**, using the open-source simulator
[Jackdaw](https://github.com/TylerFlar/jackdaw-balatro). We compare two methods from the course, **approximate
(linear) Q-learning** and **neural Q-learning (DQN-style)**, with a random agent, a hand-written rule-based agent,
and standard deep RL (PPO and DQN).

**Result:** on 200 games it has never seen, our agent beats **11.6 blinds** per run on average, more than twice
the rule-based agent (5.1). Half of its runs reach ante 5, and about 3% win the whole game.
A **win** means beating all 24 blinds (8 antes) in a row, and failing a single blind ends the run, so wins are rare:
the rule-based agent never won. This is why our main metric is **blinds beaten per run**, not the win rate.

<p align="center"><img src="results/figures/comparison.png" width="700" alt="Blinds beaten by every agent on the same 200 games"></p>

---

## 1. Environment and problem

**The game.** The player holds 8 cards and plays up to 5 of them as a poker hand. The hand scores
**chips × mult**:

$$
\text{score} = \big(\text{hand chips} + \text{card chips} + \text{joker chips}\big) \times \big(\text{hand mult} + \text{joker mult}\big) \times \text{joker multipliers}
$$

Each round (a **blind**) has a score target that must be reached with 4 hands and 4 discards. Three blinds make an
**ante**. The target grows from 300 points (ante 1) to 50,000 (ante 8), and the run is **won after 24 blinds**.
Between blinds the player can buy **jokers** (score bonuses) in a shop. **Boss blinds** add special rules, for
example "all clubs score nothing".

**What the agent observes.** The cards in hand, jokers, money, ante, the blind's target, the chips scored so far,
hands and discards left, and the shop. The cards left in the deck are known, but not their order, so the next draw
is random.

**What it can do.** Play or discard any 1–5 of its 8 cards (218 + 218 choices), and in the shop buy, sell, reroll or
leave. The environment tells which actions are legal.

**Goal.** Beat as many blinds as possible. Our metric is **blinds beaten per run** (24 = win).

As an MDP: the state is the game state, actions are the legal moves, transitions are random (card draws, shop
contents), the reward is +1 per blind beaten (Section 3), the discount is $\gamma = 0.95$, and the episode ends when
a blind is failed or the run is won.

*Lectures: lec06 (MDPs I), lec07 (MDPs II).*

**Why it is hard:** many possible actions, random draws, shop decisions that pay off only several rounds later, a
rare reward, and a target that grows very fast.

---

## 2. Method

### 2.1 Why standard deep RL gets stuck

We first trained **PPO** (25M steps) and **DQN** (5M steps) on the raw observation. Both stopped at 3–4 blinds,
below the rule-based agent. The reason: these networks give one output per *action number*, but the simulator
re-shuffles which card combination each number means at every step ("action 150" can be "play cards 1-2-3-4-5" now
and "play cards 1-2-3-4-8" next time). The network cannot learn what its outputs mean.

**Our fix:** list every legal card combination ourselves and describe each one with **features** (how much it
scores, whether it beats the blind, …). The agent then scores each candidate action by its features.

*Lectures: lec09 (Reinforcement Learning II) for DQN. Not from the lectures: PPO [5].*

### 2.2 Method A: approximate (linear) Q-learning

The value of an action is a weighted sum of its features $f(s,a)$:

$$
Q_w(s,a) = w^\top f(s,a)
$$

After each decision, the weights move toward the observed outcome (Q-learning update from the course):

$$
\delta = r + \gamma \max_{a'} Q_w(s',a') - Q_w(s,a), \qquad w \leftarrow w + \alpha \delta f(s,a)
$$

There are 18 features. The most important ones: the **exact score** of a play (computed by the game engine on a copy
of the game, so jokers and boss rules are included) divided by the chips still needed, "does this play beat the
blind?", and "is this the last hand?". The learned weights are easy to read: the largest is **−2.76** for "last
hand and the play does not beat the blind", the agent learned that this loses the run.

The learner makes the **hand decisions** (which cards to play or discard). Other decisions (choosing blinds, packs)
come from the rule-based agent, and the shop from Section 2.5.

*Lectures: lec08 (Reinforcement Learning I) for Q-learning and the TD update, lec09 (Reinforcement Learning II) for approximate Q-learning with features. Not from the lectures: computing the exact score with the game engine (our own idea).*

<details>
<summary>All 18 features and the learned weights (click to open)</summary>

| Feature | Meaning | Weight |
|---|---|---|
| `play.last_hand_short` | last hand and the play does not beat the blind | −2.76 |
| `play.bias` | 1 for a play | +1.59 |
| `play.hands_left` | hands left, if the play does not end the round | +1.38 |
| `play.cover` | score of the play / chips still needed (max 2) | +1.15 |
| `disc.discards_left` | discards left | +1.02 |
| `play.n_cards` | number of cards played | +1.00 |
| `disc.hands_left` | hands left (for a discard) | +0.96 |
| `disc.bias` | 1 for a discard | +0.86 |
| `disc.mc_cover` | lookahead: expected score after the discard / chips needed | +0.62 |
| `play.beats_blind` | the play reaches the target | +0.48 |
| `disc.n_cards` | number of cards discarded | +0.36 |
| `disc.best_cover` | best play available now / chips needed (what we give up) | +0.35 |
| `disc.flush_draw` | most cards of one suit kept | +0.22 |
| `disc.rank_group` | most cards of one rank kept | +0.20 |
| `disc.straight_draw` | longest run of ranks kept | +0.17 |
| `disc.mc_p_beat` | lookahead: probability that the next hand beats the blind | +0.13 |
| `disc.breaks_best` | share of the best play's cards thrown away | −0.08 |
| `play.hand_strength` | hand type (High Card … Flush Five) | +0.04 |

Weights averaged over 5 training seeds (`results/agents/la6-avg5-weights.json`).
</details>

### 2.3 Looking ahead for discards (expectimax)

After a discard, new cards are drawn at random. Like **expectimax** in the course, the value of a discard is the
*average* over the possible draws. There are too many draws to list (over a million), so we sample $M = 6$ of them
and compute the best hand after each:

$$
p_{\text{beat}} = \frac{1}{M}\sum_{m=1}^{M} \mathbb{1}\big[\text{best score of hand } m \ge \text{chips needed}\big]
$$

This probability (and the average score) are given to the Q-function as two extra features.

*Lectures: lec05 (Adversarial Search) for expectimax, lec08 (Reinforcement Learning I) for estimating an average from samples. Not from the lectures: using the result as a Q-learning feature (our own idea).*

### 2.4 Method B: neural Q-learning

Same features, but $Q$ is a small neural network (18 → 64 → 64 → 1) instead of a weighted sum. It is trained like
**DQN**: past transitions are stored in a replay buffer, and a separate target network gives stable targets
(Double DQN):

$$
y = r + \gamma Q_{\text{target}}\big(s', \arg\max_{a'} Q(s',a')\big), \qquad \text{loss} = \text{Huber}\big(Q(s,a) - y\big)
$$

*Lectures: lec09 (Reinforcement Learning II) for DQN. Not from the lectures: Double DQN [4], Huber loss and the Adam optimizer.*

### 2.5 Shop: using the simulator as a model

Learning which joker to buy from a reward that comes many rounds later did not work well. Instead, the agent uses
the simulator as a **model**: for each joker in the shop it deals 12 random hands, scores them with and without that
joker, and buys the joker whose gain is largest (if the gain is above a threshold). When all slots are full, it
replaces its weakest joker if the new one is clearly better. This one-step lookahead gave the biggest improvement of
the project (Section 5).

*Lectures: lec08 (Reinforcement Learning I) for model-based RL and lookahead with a model, lec05 (Adversarial Search) for averaging over random outcomes. Not from the lectures: the joker simulation itself (our own design).*

<details>
<summary>Hyperparameters (click to open)</summary>

| | Linear Q (A) | Neural Q (B) | Index-based DQN (baseline) |
|---|---|---|---|
| Learning rate | 0.01 | 0.001 (Adam) | 0.0001 (Adam) |
| Discount $\gamma$ | 0.95 | 0.95 | 0.99 |
| Exploration $\varepsilon$ | 0.5 → 0.02 | 0.5 → 0.02 | 1.0 → 0.05 |
| Training | 1,500 games (~100k steps) | 1,500 games | 5M steps |
| Network | – (18 weights) | 18–64–64–1 | obs–256–256–actions |
| Replay buffer / batch | – | 50,000 / 128 | 300,000 / 256 |
| Target network update | – | every 1,000 updates | every 20,000 steps |
| Seeds | 5 | 5 | 3 |

Shop: 12 sampled hands, buy and replace thresholds 0.1. Values were chosen by short trial runs, not a grid search.
</details>

---

## 3. Reward and penalty design

The simulator's **default reward** pays a little for every point scored, and the bonus for beating a blind is scaled
by ante/8, so beating an ante-1 blind gives only **0.06**. An agent trained on it learns to collect points instead
of beating blinds.

**We changed the reward to the metric itself:** +1 when a blind is beaten, 0 otherwise,

$$
r = \mathbb{1}[\text{a blind is beaten}],
$$

so the total reward of a game is exactly the number of blinds beaten. There is no separate penalty for losing:
losing ends the game, so all future reward is lost. This change alone raised the score from **6.80 to 8.10** blinds.

*Lectures: lec06 (MDPs I) for rewards and discounting.*

---

## 4. Exploration

The Q-learners use **ε-greedy** exploration: with probability ε they explore, otherwise they take the action with
the highest Q-value. ε drops linearly from 0.5 to 0.02 during the first half of training:

$$
\varepsilon_k = 0.5 + \min\Big(1, \frac{k}{750}\Big)(0.02 - 0.5), \qquad k = \text{training game}
$$

**The trick:** a random action almost never beats a blind, so with random exploration the agent never saw a reward
and learned nothing. Q-learning is **off-policy** (it can learn from actions taken by someone else), so when
exploring, our agent takes the **rule-based agent's** move instead of a random one. What it learns is still its own
policy, and that policy ends up 3 blinds better than the rule-based agent.

*Lectures: lec09 (Reinforcement Learning II) for exploration vs. exploitation and ε-greedy, lec08 (Reinforcement Learning I) for off-policy learning. Not from the lectures: exploring with the rule-based agent's move (our own idea).*

<p align="center"><img src="results/figures/exploration.png" width="650" alt="Epsilon schedule"></p>

---

## 5. Experiments and comparisons

All agents play **the same games** (same random seeds), so the comparison is fair: 64 *validation* games to pick the
best checkpoint, 200 *test* games for comparisons, and 200 *holdout* games used only once for the final result.

**Learning curves.** Both Q-learners beat the rule-based agent after only 250 training games (~15,000 steps); PPO and
DQN needed millions of steps to reach 3–4 blinds. The linear learner learns fastest but is less stable later; the
neural learner is slower but steadier.

<p align="center"><img src="results/figures/learning_curves.png" width="650" alt="Learning curves"></p>

**What each idea adds** (one change at a time, same 200 games). The largest gains come from exact scores and the
+1 per blind reward (for playing hands), and from the model-based shop (for building a strong set of jokers).

<p align="center"><img src="results/figures/ablation.png" width="700" alt="Ablation"></p>

**Where runs end.** The share of runs that beat at least *b* blinds. The rule-based agent and PPO lose 35–60% of their
runs already in ante 1; our final agent loses few runs early and usually fails at ante 4–5, on bosses that restrict
play (e.g. *The Wall*: 4× target, *The Needle*: only one hand).

<p align="center"><img src="results/figures/survival.png" width="650" alt="Survival curve"></p>

<details>
<summary>All shop variants we tried (click to open)</summary>

| Hand policy (seed 0) | Shop | Blinds (test) |
|---|---|---|
| linear Q, no lookahead | rule-based shop | 8.23 |
| linear Q, no lookahead | learned linear shop | 7.18 |
| linear Q, no lookahead | learned shop + simulated joker value | 8.38 |
| linear Q, no lookahead | model-based buying | 9.82 |
| linear Q + lookahead | rule-based shop | 8.56 |
| linear Q + lookahead | model-based buying, 6 / 12 sampled hands | 10.94 / 11.20 |
| linear Q + lookahead | + replacing jokers, threshold 0.1 (**final**) | **12.34** |
| linear Q + lookahead | + replacing jokers, threshold 0.2 / 0.3 | 11.84 / 12.29 |
| neural Q + lookahead (seed 2) | rule-based / model-based | 8.60 / 10.68 |

Thresholds were tuned on the test games, so the final result is reported on separate holdout games.
</details>

---

## 6. Results

| Agent | Blinds beaten (200 test games) |
|---|---|
| Random | 0.00 |
| DQN on action numbers, 5M steps (3 seeds) | 3.38 ± 0.23 |
| PPO, 25M steps | 4.15 |
| Rule-based agent | 5.04 |
| **Method B:** neural Q + lookahead (5 seeds) | **8.19 ± 0.27** |
| **Method A:** linear Q + lookahead (5 seeds) | **8.31 ± 0.51** |
| Linear Q + lookahead + model-based shop | 12.34 |

**Final result on 200 unseen holdout games:**

| Agent | Blinds beaten | Reach ante 5 | Win |
|---|---|---|---|
| Random | 0.00 | 0% | 0% |
| Rule-based agent | 5.13 | 5% | 0% |
| **Our agent** (5 seeds) | **11.60 ± 0.71** | 53% | 2.7% |

**What "Win" means.** A run counts as a win only if the agent beats **all 24 blinds (8 antes) without failing any**.
One failed blind ends the run at once, the score target grows from 300 to 50,000 points, and every ante ends with a
boss blind that adds a special rule. So a single win needs 24 successes in a row. Neither the random agent nor the
rule-based agent won any of the 200 test games; our agent won 2.7% of them (about 5 games per seed). The win rate is
therefore a very strict measure, and the number of blinds beaten shows progress much better.

± is the standard deviation over training seeds. The two course methods reach the same level (8.31 vs 8.19); adding
the model-based shop more than doubles the rule-based agent's score. Per-game results are in `results/`.

---

## 7. Videos

Our agent on the **same game** at three stages of training, then a full win. (Cards with a yellow border are played,
red ones discarded.) All games can also be stepped through in the
[replay viewer](https://talha-devp.github.io/balatro-rl/replay.html).

**Early: after 10 training games:** beats 2 blinds (average over 64 validation games: 4.70).

<img src="results/videos/1-early.gif" width="700" alt="Agent after 10 training games">

**Middle: after 50 training games:** beats 8 blinds (validation average: 8.42).

<img src="results/videos/2-middle.gif" width="700" alt="Agent after 50 training games">

**Final agent (with the model-based shop):** beats 16 blinds (test average: 12.34).

<img src="results/videos/3-final.gif" width="700" alt="Final agent">

**A won game:** the last antes of a run that beats all 8 antes.

<img src="results/videos/4-win.gif" width="700" alt="A won game">

---

## 8. How to run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs on a CPU; the real game is not needed.

```bash
git clone https://github.com/talha-devp/balatro-rl.git
cd balatro-rl
uv sync                                    # installs Jackdaw, PyTorch (CPU), Gymnasium, ...
uv run python scripts/smoke_test.py        # quick check of the installation
```

**Train** Method A (linear Q) and Method B (neural Q), for one seed:

```bash
uv run python scripts/train_approx_q.py --episodes 1500 --reward blinds --full-actions --lookahead 6 --explore smart --seed 0 --run-name la6-seed0
uv run python scripts/train_neural_q.py --episodes 1500 --full-actions --lookahead 6 --seed 0 --run-name nq-la6-seed0
```

**Evaluate** on the 200 test games (results as JSON):

```bash
uv run python scripts/shop_stats.py --episodes 200 --agent random --agent smart --agent approxq=runs/approxq/la6-seed0 --out results/eval.json
# final agent (model-based shop) on the holdout games
uv run python scripts/shop_stats.py --episodes 200 --seed-base 30000000 --agent "simshop=runs/approxq/la6-seed0:0.1:12:0.1"
```

<details>
<summary>More commands: baselines, figures, replays, videos (click to open)</summary>

```bash
# baselines
uv run python third_party/jackdaw_examples/train_maskable_ppo.py --timesteps 25000000 --run-dir runs/ppo --run-name seed0
uv run python scripts/train_dqn.py --timesteps 5000000 --run-name seed0 --seed 0
# ablation options for train_approx_q.py: --scorer estimate, --reward shaped:..., no --full-actions,
# --learn-shop, --snapshots 10,50 (save weights after 10 and 50 games)

# figures
uv run python scripts/plot_curves.py && uv run python scripts/plot_survival.py && uv run python scripts/plot_report.py
# record a game and watch it
uv run python scripts/record_game.py --agent "simshop=runs/approxq/la6-seed0:0.1:12:0.1" --seed 10000000 --out website/replays/best-10000000.json
python -m http.server --directory website            # http://localhost:8000/replay.html
python scripts/render_video.py --replay best-10000000.json --out results/videos/3-final.gif --fps 7.5
```

| `--agent` | Agent |
|---|---|
| `random`, `smart` | random legal action; rule-based agent |
| `ppo=<zip>`, `dqn=<pt>` | PPO / DQN models |
| `approxq=<run dir>`, `neuralq=<run dir>` | linear / neural Q-learning |
| `simshop=<run dir>:<buy>:<samples>:<replace>` | Q-learning hands + model-based shop |

Training writes to `runs/<algo>/<run>/` (not in git). Main code: `scripts/approxq_agent.py` (features, agent),
`train_approx_q.py`, `train_neural_q.py`, `lookahead.py` (discard lookahead), `joker_sim.py` (model-based shop),
`train_dqn.py`.
</details>

---

## 9. Conclusion and limitations

* Giving the agent **features of each action** instead of action numbers was the key idea: it learns in ~100k steps
  what PPO/DQN could not learn in 25M.
* Linear and neural Q-learning reach the same score with the same features; the linear one learns faster and is
  easier to explain, the neural one is more stable.
* Using the simulator as a **model** for the shop doubled the score over the rule-based agent.
* **Limitations:** the shop only looks at the immediate score of jokers (not money or jokers that grow over time),
  planets and vouchers are still chosen by the rule-based agent, and the agent struggles against bosses with special
  rules in antes 4–5.

**Course topics used:** MDPs, Q-learning and TD error, approximate Q-learning with features, DQN (replay buffer,
target network), ε-greedy exploration and off-policy learning, expectimax, model-based lookahead.

## Contributions

* **Talha Genç:** project management; choice of the environment and methods; the AI-related technical decisions
  (Q-learning design, dropping PPO/DQN, the final set of methods).
* **Arda Akçın:** the project website and the replay viewer, built on Arda's own design ideas.
* **Fatih Kaan Doğan:** analysis of the runs (death and survival analysis, per-seed results, shop statistics,
  learning curves), drawing on in-depth knowledge of Balatro to interpret the agent's behaviour.

## AI Use Declaration

**AI tool(s) used:** Claude (Anthropic), through Claude Code.

**Purpose of use:** We used Claude extensively. Under our direction it wrote most of the code, helped us run the
experiments, and drafted parts of the report. We chose the environment and project goal, decided which directions to
pursue or drop (e.g. stopping PPO, moving training to our server, the final set of methods), analysed the runs and
reviewed the results ourselves.

**Review and responsibility:** We declare that we have reviewed the content generated by artificial intelligence, made
the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work.

**Students:** Talha Genç, Arda Akçın, Fatih Kaan Doğan

## References

1. S. Russell, P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed., 2021.
2. R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed., 2018.
3. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 2015.
4. H. van Hasselt, A. Guez, D. Silver. Deep reinforcement learning with double Q-learning. *AAAI*, 2016.
5. J. Schulman et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
6. T. Flar. Jackdaw: a headless Balatro simulator. https://github.com/TylerFlar/jackdaw-balatro, 2026.

`third_party/jackdaw_examples/` contains example scripts from Jackdaw (MIT License, © 2026 Tyler Flar). Balatro is a
game by LocalThunk; this is an unaffiliated student project.
