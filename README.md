# Learning to Play Balatro with Q-Learning

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026 · Group 12**

| Name | Student No |
|---|---|
| Talha Genç | 2365352 |
| Arda Akçın | 2367165 |
| Fatih Kaan Doğan | 2201585 |

**Project website (results, replays of won games):** https://talha-devp.github.io/balatro-rl/ ·
**Replay viewer:** https://talha-devp.github.io/balatro-rl/replay.html

We train reinforcement-learning agents for the deck-building card game **Balatro** in
[Jackdaw](https://github.com/TylerFlar/jackdaw-balatro), an open-source headless re-implementation of the game
(Rust engine, Gymnasium API). We compare two methods from the course, **approximate (linear, feature-based)
Q-learning** and **deep Q-learning**, against a random agent, a hand-written rule-based agent and off-the-shelf deep
RL (PPO, DQN over action indices).

**Main result.** On 200 unseen games our final agent beats **11.60 ± 0.71** blinds per run (mean ± std over 5
training seeds); the rule-based agent beats 5.13 and a random agent 0. 53% of its runs reach ante 5 (rule-based
agent: 5%) and about 3% win the whole game, which no baseline ever did.

<p align="center"><img src="results/figures/comparison.png" width="720" alt="Blinds beaten by every agent on the same 200 games"></p>

## Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Method](#2-method)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experiments and comparisons](#5-experiments-and-comparisons)
6. [Results](#6-results)
7. [Videos](#7-videos)
8. [How to run](#8-how-to-run)
9. [Discussion and limitations](#9-discussion-and-limitations)
10. [References](#references)

---

## 1. Environment and problem

### The game

In Balatro the player holds 8 cards drawn from a 52-card deck and plays up to 5 of them as a poker hand. A played hand
scores

$$
\text{score} = \Big(c_h + \sum_{i \in \mathcal{C}} c_i + c_J\Big) \times \big(m_h + m_J\big) \times \prod_j x_j
$$

where $c_h, m_h$ are the base chips and mult of the hand type $h$ (Pair, Flush, …) at its current level,
$\mathcal{C}$ is the set of *scoring* cards with chip values $c_i$, and $c_J, m_J, x_j$ are the additive chips,
additive mult and multiplicative mult given by **jokers**. Each round is a **blind** with a score target: the player
has 4 hands and 4 discards (we use the Red Deck: one extra discard, so 4) to reach it. Three blinds (small, big, boss)
form an **ante**; the target grows from 300 points in ante 1 to 50,000 in ante 8, and the run is **won after 24
blinds**. **Boss blinds** add rules (e.g. *The Club* debuffs all clubs, *The Needle* allows a single hand, *The
Wall* has 4× the target). Between blinds the player visits a **shop** to buy jokers, planet cards (level up a hand
type), booster packs and vouchers. Without a growing "build" of jokers and hand levels the targets soon become
unreachable.

We use Jackdaw 0.4.0 (a function-by-function port of Balatro 1.0.1; the real game is not needed), Red Deck, White
Stake (base difficulty).

### What the agent observes

* **Raw observation** (used by the PPO and DQN baselines): Jackdaw's dictionary observation, a vector of global
  quantities (ante, blind, target, chips scored, hands/discards left, money, phase …) plus per-entity feature
  matrices for the hand cards (rank, suit, enhancement, edition, seal, debuff), jokers, consumables, shop items and
  pack cards. We flatten it and squash it with $\text{symlog}(x)=\text{sign}(x)\log(1+|x|)$.
* **State–action features** (used by our Q-learners): instead of the raw state, every *legal action* is described
  by a feature vector $f(s,a)$ computed from the game state: for a play, its exact score compared with the chips
  still needed; for a discard, what is given up and what can be drawn (Section 2.2, full list in
  [the feature table](#feature-list)). The composition of the remaining draw pile is visible (as in the real game),
  its order is not, so the problem is partially observable.

### Actions

Actions depend on the phase: select or skip a blind; **play or discard a subset of 1–5 hand cards** (up to
218 + 218 choices with 8 cards); in the shop buy a card, sell a joker, reroll, open a pack, redeem a voucher or
leave; pick a card from a pack; use a consumable. The environment gives a mask of the legal actions.

### Goal and MDP

The goal is to **beat as many blinds as possible** (24 = the run is won). We report *blinds beaten per run*. As an
episodic MDP $(\mathcal{S},\mathcal{A},P,R,\gamma)$:

| Component | In this project |
|---|---|
| States $\mathcal{S}$ | full game state (cards, hand levels, jokers, money, blind, shop); the draw order is hidden |
| Actions $\mathcal{A}(s)$ | phase dependent, masked; up to 436 card selections per hand decision |
| Transitions $P$ | stochastic: card draws, shop contents, boss blinds, chance effects; seeded per run |
| Reward $R$ | $+1$ per blind beaten, 0 otherwise (Section 3) |
| Discount $\gamma$ | 0.95 per learner decision |
| Termination | a blind is failed, the run is won, or 2,000 steps |

The agent maximises the expected return $G_t=\sum_{k\ge 0}\gamma^k r_{t+k+1}$.

**Why it is hard:** a large, state-dependent action space; random draws from a hidden order; shop decisions whose
value appears only several blinds later; a sparse reward; and an exponentially growing target.

---

## 2. Method

### 2.1 Baselines

* **Random:** a uniformly random legal action.
* **Rule-based ("smart") agent:** Jackdaw's hand-written agent. It estimates hand scores, discards weak hands, buys
  jokers from a priority list and uses planets immediately.
* **PPO** (MaskablePPO from sb3-contrib, Jackdaw's reference setup, 25M steps) and **index-based Double DQN**
  (our PyTorch implementation, 5M steps, `scripts/train_dqn.py`): deep RL on the raw observation that outputs one
  value per index of the environment's action table, with illegal actions masked.

**Why do PPO and index-based DQN plateau at 3–4 blinds?** The environment lists at most 200 of the 218 card
selections of each kind and samples *which* 200 again in every state. So an action index has no fixed meaning
(index 150 was "play cards 0,1,2,3,4" in one state and "play cards 0,1,2,3,7" in another), and a network with one
output per index cannot learn what its outputs do. The sampling can also drop the best play (e.g. a full house).
Our methods avoid both problems: they enumerate every legal card selection themselves and score each one by its
features.

### 2.2 Method A: approximate (linear) Q-learning

The action value is linear in the state–action features:

$$
Q_w(s,a) = w^\top f(s,a).
$$

After acting with $a$ in $s$ and reaching the learner's next decision state $s'$ (collecting reward $r$ in
between), the weights get the semi-gradient Q-learning update

$$
\delta = r + \gamma \max_{a'\in\mathcal{A}(s')} w^\top f(s',a') - w^\top f(s,a), \qquad
w \leftarrow w + \alpha\,\delta\,f(s,a),
$$

with the max term equal to 0 when the episode ends. The learner owns the **hand decisions** (which cards to play or
discard); the remaining decisions (blind selection, packs, consumables, cash-out) are taken by the rule-based agent,
and the shop by the rule-based agent or by the model-based shop of Section 2.5.

**Exact play scores.** For each candidate play $\mathcal{C}$ the engine scores it on a copy of the game
(`game.preview_play(cards, rolls="low")`): jokers, enhancements, editions, seals and boss debuffs included, every
chance roll fixed at its least lucky value so no future randomness is revealed. With $v$ the score and $n$ the chips
still needed, the main play features are the coverage $\min(v/n,2)$, $\mathbb{1}[v\ge n]$, and
$\mathbb{1}[\text{last hand}\wedge v<n]$.

**Full action enumeration.** All $\sum_{k=1}^{5}\binom{8}{k}=218$ selections are generated for play and for discard,
checked against the rules and executed directly (`env.step_factored`), instead of relying on the sampled action table.

We chose this method because it is covered in the course, learns from a few hundred episodes and its weights can be
read. The learned weights (averaged over 5 seeds) make sense:

| Feature | Weight |
|---|---|
| last hand and the play does not beat the blind | −2.76 |
| action is a play (bias) | +1.59 |
| hands left after a play that does not end the round | +1.38 |
| score of the play / chips still needed (capped at 2) | +1.15 |
| discards left (for a discard) | +1.02 |
| number of cards played / 5 | +1.00 |
| lookahead: expected score after the discard / chips needed | +0.62 |
| the play beats the blind | +0.48 |

#### Feature list

<details>
<summary>All 18 hand features (click to open)</summary>

| Feature | Definition |
|---|---|
| `play.bias` | 1 for a play |
| `play.cover` | min(score of the play / chips still needed, 2) |
| `play.beats_blind` | 1 if the play reaches the chips still needed |
| `play.hand_strength` | hand type, 0 (High Card) … 1 (Flush Five) |
| `play.n_cards` | cards played / 5 |
| `play.last_hand_short` | 1 if it is the last hand and the play does not beat the blind |
| `play.hands_left` | hands left / 4, when the play does not end the round |
| `disc.bias` | 1 for a discard |
| `disc.n_cards` | cards discarded / 5 |
| `disc.best_cover` | min(best play available now / chips needed, 2): what we give up |
| `disc.breaks_best` | share of the best play's cards that are thrown away |
| `disc.flush_draw` | most cards of one suit kept / 5 |
| `disc.straight_draw` | longest run of consecutive ranks kept / 5 |
| `disc.rank_group` | most cards of one rank kept / 4 |
| `disc.hands_left` | hands left / 4 |
| `disc.discards_left` | discards left / 4 |
| `disc.mc_p_beat` | lookahead: P[best play after the discard reaches the chips needed] |
| `disc.mc_cover` | lookahead: E[min(best play after the discard / chips needed, 2)] |

</details>

### 2.3 Discards as a sampled, depth-limited expectimax

A discard is a choice (max node) followed by chance: $k$ new cards are drawn from the remaining pile $\mathcal{P}$,
whose order is unknown. As in expectimax, the value of the chance node is the average over its outcomes,

$$
V_{\text{exp}}(s)=\sum_{s'}P(s'\mid s)\,V(s').
$$

There are $\binom{|\mathcal{P}|}{k}$ outcomes (1.1 million for $k=5$, $|\mathcal{P}|=44$), so we (i) look one
draw ahead, (ii) use the score of the best play of the new hand as the evaluation function at the leaves, and
(iii) replace the sum by an average over $M=6$ sampled draws. For a discard $d$, with $h_m$ the kept cards plus the
$m$-th sampled draw, $\hat v^*$ the best play score and $n$ the chips needed:

$$
p_{\text{beat}}(s,d)=\frac1M\sum_{m=1}^{M}\mathbb{1}\big[\hat v^*(h_m)\ge n\big],\qquad
\text{cov}(s,d)=\frac1M\sum_{m=1}^{M}\min\big(\hat v^*(h_m)/n,\,2\big).
$$

All candidate discards are compared on the same sampled draws (common random numbers). Instead of acting on these
values directly, they enter $Q$ as two features, so learning decides how much to trust them
(`scripts/lookahead.py`).

### 2.4 Method B: candidate-conditioned neural Q-learning

Method B replaces the linear function by a small network that scores each legal candidate from the *same* features:
$Q_\theta(s,a)=g_\theta(f(s,a))$, an MLP 18–64–64–1 with ReLU. It is trained like DQN [3]: transitions
$(f(s,a),r,\text{done},\lbrace f(s',a')\rbrace _{a'})$ go to a replay buffer, and mini-batches minimise the Huber loss
$\ell\big(Q_\theta(s,a)-y\big)$ with the Double-DQN target [4]

$$
y = r + \gamma\,(1-\text{done})\;Q_{\theta^-}\Big(s',\ \arg\max_{a'}Q_\theta(s',a')\Big),
$$

where $\theta^-$ is a target network copied from $\theta$ every 1,000 gradient steps. To bound memory only the 16
best next candidates (by the online network) are stored per transition (`scripts/train_neural_q.py`). Compared with
Method A it can model interactions between features and is stabilised by replay and a target network.

### 2.5 Model-based shop: one-step lookahead with the simulator

The value of a joker appears only several blinds later, so it is hard to learn from the sparse reward, and many
jokers are conditional (suits, face cards, hand types). Since the simulator is available, we use it as a **model**.
At the first hand of each round we store a copy of the game. To value a joker set $\mathcal{J}$ we deal $M=12$ hands
of 8 cards from the full deck into copies holding exactly $\mathcal{J}$ (boss effect off, chance rolls at their least
lucky value) and score the best play of each exactly:

$$
V(\mathcal{J})=\frac1M\sum_{m=1}^{M}\ \max_{\mathcal{C}\subseteq h_m,\ 1\le|\mathcal{C}|\le5} v(\mathcal{C}\mid\mathcal{J}),
\qquad g(j)=\log\frac{V(\mathcal{J}\cup\lbrace j\rbrace )}{V(\mathcal{J})}.
$$

The agent buys the affordable joker with the largest gain if $g(j)>\tau_{\text{buy}}$; when all joker slots are full
it sells owned joker $k$ for shop joker $j$ if $\log\big(V(\mathcal{J}\setminus\lbrace k\rbrace \cup\lbrace j\rbrace )/V(\mathcal{J})\big)>\tau_{\text{rep}}$.
This is a one-step lookahead (greedy policy improvement) with a sampled model (`scripts/joker_sim.py`). Final setting:
$M=12$, $\tau_{\text{buy}}=\tau_{\text{rep}}=0.1$.

### 2.6 Hyperparameters

Set with short trial runs (learning rate, exploration) or common DQN defaults; no full grid search.

| | Linear Q (A) | Neural Q (B) | Index-based DQN |
|---|---|---|---|
| Learning rate | $\alpha=0.01$ (SGD) | $10^{-3}$ (Adam) | $10^{-4}$ (Adam) |
| Discount $\gamma$ | 0.95 per decision | 0.95 per decision | 0.99 per step |
| $\varepsilon$ schedule | 0.5 → 0.02 over first 50% | 0.5 → 0.02 over first 50% | 1.0 → 0.05 over first 20% |
| Exploratory action | rule-based agent's choice | rule-based agent's choice | uniform random legal |
| Training length | 1,500 episodes (~100k steps) | 1,500 episodes | 5M steps |
| Network | – (18 weights) | MLP 18–64–64–1 | MLP obs–256–256–actions |
| Replay buffer / batch | – | 50,000 / 128 | 300,000 / 256 |
| Target update | – | every 1,000 gradient steps | every 20,000 env steps |
| Discard lookahead $M$ | 6 | 6 | – |
| Checkpoint selection | every 250 episodes on 64 validation games | same | every 500k steps |
| Seeds | 5 | 5 | 3 |

---

## 3. Reward and penalty design

**Jackdaw's default (shaped) reward**, which we used at first and for the PPO and DQN baselines, is

$$
r_t = -c_{\text{step}} + \mathbb{1}[\text{blind beaten}]\Big(\tfrac{\text{ante}}{8}\big(0.5 + 0.3\,\mathbb{1}[\text{boss}]\big) + 0.01\,H_{\text{left}}\Big)
+ 0.1\min\Big(\tfrac{\text{chips scored}}{\text{target}},1\Big) + 0.5\,\mathbb{1}[\text{win}],
$$

with a step cost $c_{\text{step}}=0.001$ (0.002 in the shop) and no loss penalty. The blind bonus is scaled by
ante/8, so beating an ante-1 blind pays only **0.06**, while every hand earns up to **0.1** for score progress. The
optimum of this reward is "score points", not "beat blinds".

**What we changed:** the reward is the metric itself,

$$
R(s,a,s') = \mathbb{1}[\text{a blind is beaten}],
$$

so the undiscounted return of an episode equals the number of blinds beaten. There is no explicit penalty for losing:
losing ends the episode, which removes all future reward. With exact play scores, this change alone raised the test
score from **6.80 to 8.10** blinds (Section 5.3). The learner still learns its own "penalty": the largest weight is
−2.76 on *"last hand and the play does not beat the blind"*, a play that ends the run.

**Potential-based shaping (tried for the learned shop).** To give the shop learner an earlier signal we added
$F(s,s')=\gamma\Phi(s')-\Phi(s)$, with $\Phi$ an estimate of the build's scoring power. This form does not change the
optimal policy [5]. Our first potential was absolute, which made $F$ a per-step penalty of roughly $(\gamma-1)\Phi$,
and the agent learned to lose quickly. Measuring $\Phi$ relative to the start of the run and applying it only to the
shop removed that problem, but did not improve the score (5.34 vs 5.43 without shaping), so the final agent uses the
model-based shop of Section 2.5 instead.

---

## 4. Exploration

Both Q-learners use **$\varepsilon$-greedy** exploration with a linear schedule over the first half of training:

$$
\varepsilon_k=\varepsilon_0+\min\Big(1,\frac{k}{0.5N}\Big)(\varepsilon_{\min}-\varepsilon_0),\qquad \varepsilon_0=0.5,\ \varepsilon_{\min}=0.02,
$$

where $k$ is the episode and $N=1500$. So half of the hand decisions explore at the start, and from episode 750 on
only 2% do.

**Guided exploration.** With the $+1$-per-blind reward a uniformly random exploratory action almost never beats a
blind (a random agent beats 0 blinds), so every TD error stayed zero and nothing was learned (cold start). Because
Q-learning is **off-policy**, the exploratory action can come from any behaviour policy: we take the **rule-based
agent's action**. The update still bootstraps from $\max_{a'}Q(s',a')$, so the learned greedy policy is defined only
by $Q$, and it ends up beating the rule-based agent by more than 3 blinds.

<p align="center"><img src="results/figures/exploration.png" width="680" alt="Epsilon schedule"></p>

The baselines explore differently: index-based DQN uses $\varepsilon$-greedy over uniformly random legal actions
(1.0 → 0.05 over the first 20% of training), and PPO samples actions from its stochastic policy. Evaluation is
always greedy ($\varepsilon=0$).

---

## 5. Experiments and comparisons

### 5.1 Protocol

Every agent plays the **same games**, identified by the simulator seed:

* **validation** seeds $20{,}000{,}000+k$, $k<64$: checkpoint selection during training;
* **test** seeds $10{,}000{,}000+k$, $k<200$: all comparisons and ablations during development;
* **holdout** seeds $30{,}000{,}000+k$, $k<200$: used once, for the final numbers.

The metric is blinds beaten per run (0–24+). Games vary a lot (std ≈ 3.5 blinds per game), so differences are
measured on the same seeds (paired), and methods are trained with several seeds. Training ran on CPU (a Ryzen 5
5600 desktop and a 12-vCPU Xeon server): one linear run takes about 35 minutes without lookahead and 2 hours with
it, a neural run about 2.5 hours, PPO 25M steps about 3 hours.

### 5.2 Learning curves: linear vs. neural Q

<p align="center"><img src="results/figures/learning_curves.png" width="680" alt="Learning curves"></p>

Validation score of the greedy policy during training (mean ± 1 std over 5 seeds). Both Q-learners pass the
rule-based agent within 250 episodes (about 15,000 environment steps). The linear learner rises fastest but then
loses part of its performance: linear Q-learning with bootstrapping and off-policy data is not guaranteed to converge
(the "deadly triad" [2]), so we keep the checkpoint with the best validation score. The neural learner rises more
slowly but steadily and varies less between seeds. For comparison, PPO and index-based DQN needed 5–25 **million**
steps to reach 3–4 blinds.

### 5.3 Ablation: what each design choice adds

One change at a time, training seed 0, same 200 test games (paired standard error ≈ 0.3 blinds):

<p align="center"><img src="results/figures/ablation.png" width="720" alt="Ablation"></p>

* **Exact scores (+1.29):** the old estimate counted cards debuffed by bosses such as *The Club* or *The Head*, and
  chips of non-scoring cards.
* **Reward = +1 per blind (+1.29):** the objective now matches the metric (Section 3).
* **All card selections + guided exploration (+0.13):** the agent can play hands the env's sampled list omits.
* **Monte Carlo discard lookahead (+0.33):** over 5 seeds: 8.31 ± 0.51 with vs. 7.91 ± 0.24 without.
* **Model-based joker buying (+2.63)** and **replacing weak jokers (+1.14):** the biggest single gain; the build
  finally scales past ante 3.

### 5.4 Shop variants

| Hand policy (training seed 0) | Shop policy | Blinds (test) |
|---|---|---|
| linear Q, no lookahead | rule-based shop | 8.23 |
| linear Q, no lookahead | learned linear shop (buy/sell/reroll, planets, packs, vouchers) | 7.18 |
| linear Q, no lookahead | learned shop + simulated joker-value feature | 8.38 |
| linear Q, no lookahead | model-based buying, $M=6$, $	au_{	ext{buy}}=0.1$ | 9.82 |
| linear Q + lookahead | rule-based shop | 8.56 |
| linear Q + lookahead | model-based buying, $M=6$ | 10.94 |
| linear Q + lookahead | model-based buying, $M=12$ | 11.20 |
| linear Q + lookahead | + replacement, $	au_{	ext{rep}}=0.1$ (**final setting**) | **12.34** |
| linear Q + lookahead | + replacement, $	au_{	ext{rep}}=0.2$ / $0.3$ | 11.84 / 12.29 |
| neural Q + lookahead (seed 2) | rule-based shop / model-based buying, $M=12$ | 8.60 / 10.68 |

Learning the shop from the sparse reward did not beat the rule-based shop; using the simulator as a model did.
Thresholds were tuned on the test games, which makes these numbers slightly optimistic; this is why the final
result is measured on the separate holdout set.

### 5.5 Where runs end

<p align="center"><img src="results/figures/survival.png" width="680" alt="Survival curve"></p>

Share of the 200 test runs that beat at least $b$ blinds. The rule-based agent and PPO lose 35–60% of their runs
already in ante 1. Our agent loses few runs early; its losses move to antes 4–5, mostly to bosses that restrict play
(*The Wall*: 4× target, *The Mouth*: one hand type, *The Needle*: one hand, *The Water*: no discards).

---

## 6. Results

**Test set** (200 games, development):

| Agent | Blinds beaten | Ante reached |
|---|---|---|
| Random | 0.00 | 1.00 |
| Index-based Double DQN, 5M steps (3 seeds) | 3.38 ± 0.23 | 1.71 |
| PPO, 25M steps | 4.15 | 1.95 |
| Rule-based agent | 5.04 | 2.21 |
| Linear Q, no lookahead (5 seeds) | 7.91 ± 0.24 | 3.08 |
| **Neural Q (Method B)**, lookahead (5 seeds) | 8.19 ± 0.27 | 3.16 |
| **Linear Q (Method A)**, lookahead (5 seeds) | 8.31 ± 0.51 | 3.21 |
| Linear Q + lookahead + model-based shop (seed 0) | 12.34 | 4.42 |

**Final holdout set** (200 unseen games, configuration fixed in advance, evaluated once):

| Agent | Blinds beaten | Ante reached | Runs reaching ante 5 | Runs lost in ante 1 | Wins |
|---|---|---|---|---|---|
| Random | 0.00 | 1.00 | 0% | 100% | 0% |
| Rule-based agent | 5.13 | 2.27 | 5% | 35% | 0% |
| **Our agent** (linear Q + lookahead + model-based shop), 5 seeds | **11.60 ± 0.71** | 4.23 | 53% | 8% | 2.7% |
| Our agent, hand weights averaged over the 5 seeds | **11.80** | 4.31 | 52% | 7% | 3.0% |

Mean ± std over training seeds; per-game results are in `results/final/`. The two course methods reach the same
level (8.31 vs 8.19, difference within one std); with the model-based shop the agent more than doubles the
rule-based agent's score.

---

## 7. Videos

Games of our agent (linear Q-learning with lookahead, training seed 0) at different stages of training, all on the
same deal (test seed 10000000), followed by a complete winning run. Cards raised with a yellow outline are played,
red ones discarded. Every game can also be stepped through in the
[replay viewer](https://talha-devp.github.io/balatro-rl/replay.html).

**Early training: after 10 episodes** (rule-based shop). On this deal it beats 2 blinds and loses in ante 1;
on the 64 validation games it averages 4.70 blinds (untrained, with all weights 0: 0 blinds).

<!-- VIDEO: early -->

**Middle of training: after 50 episodes** (rule-based shop). It beats 8 blinds and reaches ante 3; validation
average 8.42 blinds.

<!-- VIDEO: middle -->

**Final agent:** best hand policy + model-based shop. It beats 16 blinds on the same deal; 12.34 on average over the
200 test games and 11.50 on the 200 holdout games (this training seed).

<!-- VIDEO: final -->

**A won game** (holdout seed 30000121): the last antes of a run that beats all 8 antes.

<!-- VIDEO: win -->

---

## 8. How to run

### Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/talha-devp/balatro-rl.git
cd balatro-rl
uv sync
```

This installs Jackdaw 0.4.0 (prebuilt wheel), Gymnasium, PyTorch (CPU), Stable-Baselines3 and sb3-contrib.
Windows and Linux (x86_64) wheels are selected automatically; on macOS, add the matching file from the
[v0.4.0 release](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v0.4.0). Everything runs on CPU.

Check the installation (random agent, simulation speed, a short MaskablePPO run):

```bash
uv run python scripts/smoke_test.py
```

### Train

**Linear Q-learning (Method A)**, 5 seeds, with the sampled discard lookahead (drop `--lookahead 6` for the variant
without it):

```bash
for s in 0 1 2 3 4; do
  uv run python scripts/train_approx_q.py --episodes 1500 --eval-every 250 --reward blinds \
      --full-actions --lookahead 6 --explore smart --seed $s --run-name la6-seed$s
done
```

Options used in the ablations: `--scorer estimate` (the rule-based agent's score estimate instead of the engine),
`--reward shaped:loss=0,score_progress=0.1,blind_beaten=0.5,boss_beaten=0.3` (Jackdaw's shaped reward), no
`--full-actions` (only the environment's sampled action table), `--learn-shop --shaping 0.3` (learned shop with
potential-based shaping), `--snapshots 10,50` (also save the weights after 10 and 50 episodes).

**Neural Q-learning (Method B):**

```bash
for s in 0 1 2 3 4; do
  uv run python scripts/train_neural_q.py --episodes 1500 --full-actions --lookahead 6 --seed $s --run-name nq-la6-seed$s
done
```

**Baselines:** MaskablePPO (`third_party/jackdaw_examples/train_maskable_ppo.py`, or several seeds with
`scripts/run_ppo_seeds.ps1`) and index-based Double DQN:

```bash
uv run python scripts/train_dqn.py --timesteps 5000000 --run-name seed0 --seed 0
```

Training writes `runs/<algo>/<run>/` (config, `progress.csv`, `eval.csv`, weights or models); `runs/` is not tracked
by git. A file named `STOP` in a run directory ends training early and keeps the weights;
`scripts/run_status.py` prints the state of all runs.

### Evaluate

```bash
# any agent on the 200 test games: blinds beaten, shop behaviour, per-game results
uv run python scripts/shop_stats.py --episodes 200 --agent random --agent smart --out results/baselines.json
uv run python scripts/shop_stats.py --episodes 200 --agent approxq=runs/approxq/la6-seed0 --out results/la6-seed0.json
# the final agent on the holdout games
uv run python scripts/shop_stats.py --episodes 200 --seed-base 30000000 \
    --agent "simshop=runs/approxq/la6-seed0:0.1:12:0.1" --out results/final/best-seed0.json
# where runs end (ante, blind, boss)
uv run python scripts/death_analysis.py --agent approxq=runs/approxq/la6-seed0 --episodes 200
```

| `--agent` spec | Agent |
|---|---|
| `random`, `smart` | uniformly random legal action; Jackdaw's rule-based agent |
| `ppo=<model.zip>`, `dqn=<model.pt>` | MaskablePPO / index-based DQN models |
| `approxq=<run dir>[:final]` | linear Q-learning agent (best or final weights) |
| `neuralq=<run dir>[:final]` | neural Q-learning agent |
| `simshop=<run dir>:<buy>:<samples>:<replace>` | Q-learning hand policy with the model-based shop |

The weight-averaged final agent is in `results/agents/` (copy both files to `runs/approxq/la6-avg5/` as
`weights_best.json` and `config.json` to evaluate it).

### Figures, replays and videos

```bash
uv run python scripts/plot_curves.py        # learning curves  -> results/figures/
uv run python scripts/plot_survival.py      # survival curve   -> results/figures/
uv run python scripts/plot_report.py        # comparison, ablation, exploration figures
uv run python scripts/record_game.py --agent "simshop=runs/approxq/la6-seed0:0.1:12:0.1" \
    --seed 10000000 --label "Our agent" --out website/replays/best-10000000.json
python -m http.server --directory website   # replay viewer: http://localhost:8000/replay.html
python scripts/render_video.py --replay best-10000000.json --out videos/final.mp4 --fps 4   # needs playwright + ffmpeg
```

### Code layout

| File | Purpose |
|---|---|
| `scripts/approxq_agent.py` | features, build-power estimate, hybrid agent (learned hand decisions, rule-based or model-based shop) |
| `scripts/train_approx_q.py` | linear (approximate) Q-learning, Method A |
| `scripts/train_neural_q.py` | candidate-conditioned neural Q-learning, Method B |
| `scripts/lookahead.py` | sampled draws for discard decisions (expectimax features) |
| `scripts/joker_sim.py` | simulation-based joker values (the simulator used as a model) |
| `scripts/train_dqn.py`, `scripts/eval_dqn.py` | index-based Double DQN baseline |
| `scripts/shop_stats.py`, `scripts/death_analysis.py`, `scripts/eval_baselines.py` | evaluation |
| `scripts/plot_*.py`, `scripts/record_*.py`, `scripts/render_video.py`, `website/` | figures, replays, videos, project page |
| `results/` | evaluation results (JSON) and figures |

---

## 9. Discussion and limitations

* **Features over indices.** Scoring each candidate action from its own features was the key step: it fixed the
  meaning problem of index-based deep RL and made learning about 100× more sample efficient (≈100k steps instead of
  5–25M).
* **Linear vs. neural Q.** With the same features both reach the same level. The linear learner learns faster and is
  interpretable but unstable late in training; the neural learner is slower and steadier. The features carry most
  of the knowledge, so extra capacity brings little here.
* **Course concepts used:** MDP formulation; Q-learning and TD errors; approximate Q-learning with features; DQN
  with replay buffer and target network; $\varepsilon$-greedy exploration and off-policy learning; depth-limited
  expectimax with an evaluation function (discards); model-based one-step lookahead (shop).
* **Limitations.** Shop thresholds were tuned on the test games (about 0.8 blinds optimistic), so final numbers come
  from the holdout set. The model-based shop values only immediate scoring and ignores money-making and slowly
  scaling jokers; planets, vouchers and packs are still chosen by the rule-based agent. Next steps would be a shop
  value function that includes money, planning over several hands of a round, and boss-specific features.

## References

1. S. Russell, P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed., 2021 (approximate Q-learning, expectimax).
2. R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed., 2018.
3. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 2015.
4. H. van Hasselt, A. Guez, D. Silver. Deep reinforcement learning with double Q-learning. *AAAI*, 2016.
5. A. Y. Ng, D. Harada, S. Russell. Policy invariance under reward transformations. *ICML*, 1999.
6. C. J. C. H. Watkins, P. Dayan. Q-learning. *Machine Learning*, 1992.
7. J. Schulman et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
8. T. Flar. Jackdaw: a headless Balatro simulator. https://github.com/TylerFlar/jackdaw-balatro, 2026.

## Third-party code

`third_party/jackdaw_examples/` holds the training/evaluation examples from
[jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro/tree/main/examples) (MIT License, © 2026 Tyler Flar;
see the `LICENSE` file there). Balatro is a game by LocalThunk; this is an unaffiliated student project.
