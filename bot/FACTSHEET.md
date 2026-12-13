# Fact sheet – Globi, a Jass bot (DL4G HS 2026)

> **Draft** (13.12.2026, before the final tournament). Final version due Fri 08.01.2027, with the video and the
> source of the bot and its training. Items marked _TODO_ are completed after the tournament.

| | |
|---|---|
| Team | Philip Lackmann _(TODO: second member, if any)_ |
| Bot name / URL | `globi` – `http://<elastic-ip>:8888/globi` |
| Approach | Information Set Monte Carlo Tree Search (SO-ISMCTS) with heuristic rollouts; trump selection by simulation |
| Language / libs | Python 3.12, numpy, jass-kit 2.0.5, Flask + gunicorn |
| Hosting | AWS EC2 (t2/t3.micro), systemd service, 2 s thinking time per card |
| Source | `jass-kit-py/bot/` (bot, evaluation harness, tests) |

## 1. Final approach

### Card play: Information Set MCTS (`mcts/agent_mcts.py`)
- **Hidden information.** Each iteration samples a *determinization*: the unseen cards are dealt to the other three
  players, respecting the number of cards each one still holds and the colors a player is known to be void in
  (a player who did not follow suit, with the Schieber exceptions for trumps and the Buur) – `mcts/determinize.py`.
- **Single-Observer ISMCTS** (Cowling, Powley & Whitehouse 2012): one tree over our information sets is shared by
  all determinizations. An iteration only follows moves that are legal in its sampled deal; UCB1 uses
  *availability counts* instead of the parent visit count (c = 0.7, rewards in [0, 1]). This avoids the
  strategy-fusion problem of plain determinization (PIMC), which builds an independent tree per sample.
- **Reward = team points / 157** at the end of the round, credited to the team that made the move. Points smeared onto
  the partner's trick count fully, as Exercise 11 demands.
- **Rollouts** use a cheap greedy policy (smear when the partner wins, otherwise take the trick with the cheapest
  sufficient card as last player, else discard the lowest card) instead of random play.
- **Speed.** A purpose-built simulator (`mcts/fast_game.py`) stores hands as 36-bit integers and runs ~4–12k
  iterations per second in pure Python. It is checked against the reference `RuleSchieber` (valid cards, trick
  winner, points) on 2,000 random rounds in the unit tests.
- **Time budget.** 2 s of wall-clock time per card (`JASS_MCTS_SECONDS`), well below the server's 10 s limit. If only
  one card is legal it is played at once.

### Trump selection by simulation (`mcts/trump_model.py`)
The unknown 27 cards are dealt to the other players up to 400 times. Each deal is played out under every one of the
6 trump modes with the greedy rollout policy (the same deals for all modes), and the mode with the most points for our
team is chosen. Push is valued by letting the partner choose with its heuristic on its sampled hand. If the partner
pushed to us, only partner hands that our partner's rule would have pushed are kept. The first version used the
hand-scoring heuristic of the rule-based bot v2 (Buur 25, Nell 19, ..., push below 68). Simulation beats it by
+4.8 ± 3.0 points per deal (section 4).
_(Future work: compare with a learned trump network, see section 6.)_

## 2. Opponent adaptation (tried and dropped)
Idea: other groups will most likely deploy a single method, so a bot that recognises the opponent's type could switch
to a strategy that exploits it. Version 1 recognised opponents from their play alone, by replaying their decisions
through the rule-based bots after each round. It switched the MCTS opponent model (random or greedy policy instead
of best reply).
- Recognition worked for deterministic rule bots after about one round. A random bot and a low-budget MCTS bot
  could not be told apart.
- Exploitation did not pay. Even with the opponent type known in advance, the explicit opponent model gained at
  most a few points, within the confidence interval. The adaptive bot was not better than plain ISMCTS against any
  opponent (section 4).
- Rule bots are not a meaningful target class (every team's rules differ). The relevant opponents are search and DL
  bots. The literature puts the opponent model into the *determinization* (which hidden hands are plausible given
  the opponent's policy, Rebstock et al. 2019, Skat), not into the rollouts. That is left as future work, after the
  DL policy exists (section 6). The adaptive bot was removed from the code; its results remain in `results/`.

## 3. Architecture and deployment
- `player_service.py` serves the bots with the jass-kit Flask blueprint. `/globi` is a stable alias for the chosen
  bot, so the tournament URL never changes.
- gunicorn runs with **8 threads**: every request ends after its wall-clock budget, even when several games run in
  parallel.
- systemd unit `deploy/jass-bot.service` with `Restart=always`. It survives reboots (Elastic IP).

## 4. Evaluation
Method (Exercise 6, `evaluate.py`):
- A fixed set of deals from a seed, independent of the bots' randomness.
- Each deal is played twice with the seats swapped (duplicate), so the luck of the cards cancels out.
- Results are the mean point difference per deal with a 95 % confidence interval.
- MCTS variants run a fixed 1,500 iterations per card, for reproducibility.

_Results tables: `results/comparison.md`, `results/opponent_model.md`. Summary:_

**Globi (ISMCTS) against the reference bots** (200 duplicate deals, seed 2026):

| Opponent | Mean point difference per deal (95 % CI) | Games won |
|---|---|---|
| random | +83.1 ± 5.0 | 91.5 % |
| rule-based v1 | +55.1 ± 4.6 | 78.0 % |
| rule-based v2 | +13.7 ± 3.1 | 57.8 % |

**MCTS variants** (ISMCTS vs PIMC, heuristic vs random rollouts, 375 / 1,500 / 4,500 iterations per card,
exploration constant 0.3 / 0.7 / 1.5): none differs significantly from another in head-to-head play
(all within ±3 points). Only 375 iterations is clearly weaker against v2 (+7.5 vs +13.7). Search quality saturates at
about 1,500 iterations; the deployed 2 s budget gives several times that.

**Adaptive bot v1** (same deals, `results/adaptive.md`): not better than plain ISMCTS against any opponent
(random +79.6, v1 +52.2, v2 +10.2, PIMC +2.5 vs plain +83.1 / +55.1 / +13.7 / −0.5). An explicit opponent model
gains at most a few points, within the confidence interval (`results/opponent_model.md`). **The tournament bot stays
plain ISMCTS.**

**Trump knowledge** (`results/trump_knowledge.md`, 400 duplicate deals against Globi v1 = ISMCTS with heuristic
trump):
- Trump selection by simulation: **+4.8 ± 3.0** (significant). Against rule-based v2: +15.4 ± 4.3 (v1: +13.7).
  This is Globi v2 (`/globi` → `mcts_trump`).
- Inference from the trump declaration (sampling hidden hands so that the declarer holds a hand that fits its trump
  and a pusher a weak one; only ~31 % of uniform samples are consistent): +1.2 ± 2.3, not significant. Combined
  with simulated trump: +5.2 ± 3.1. Not deployed, since it costs search time per card for no measurable gain.

**Search opponents** (`results/search_matrix.md`, 150 duplicate deals, seed 77). Opponents: determinized alpha-beta
searching 1 or 2 tricks ahead with an exact endgame for the last 12 cards, and MCTS variants.
- Every MCTS strategy beats alpha-beta by a similar margin: about +37 against depth 1 and +25 against depth 2. Depth 2
  beats depth 1 by +19.6. A short search horizon with only trick points as its goal is clearly weaker than full
  playouts.
- MCTS against MCTS variants (fewer iterations, PIMC, random rollouts) stays within about ±5 points.
- **No crossover:** no strategy is best against one opponent type and worse against another. Modelling the
  opponents with the greedy heuristic is even slightly worse against MCTS opponents (−6.6 ± 3.6). This confirms
  dropping opponent adaptation between search methods.

## 5. Lessons learned
- A well-made rule-based bot is a strong baseline. MCTS needed a fast simulator before it could beat it within
  the time budget.
- Duplicate deals with confidence intervals are essential: win rates over a few hundred games are too noisy to
  tell variants apart.
- MCTS parameters hardly matter once the search is fast enough; the next gains must come from better knowledge
  (a learned trump choice, a learned policy and value), which matches the Jass literature (Niklaus et al. 2020: DMCTS for
  card play, a neural network for trump selection).
- Exploiting a known opponent through the rollout policy did not pay; recognising opponents from a few rounds
  of play is hard beyond deterministic bots.

## 6. Future plans: deep learning (following the course, Exercises 10–12)
Training follows the course material: Keras / TensorFlow as in the lecture notebooks (`exercise10_KerasSimpleTrump`,
`Trump Prediction with ML`), on the GPU Hub or locally. The data is the Swisslos human data provided in the course:
`2018_10_18_trump.csv` for trump, and `Training Data/games/*.txt.gz` converted with jass-kit
`examples/io/convert_games_to_obs_labels.py` for card play. Evaluation uses the existing duplicate-deal harness.

1. **Deep neural trump** (Exercise 10, lectures E1/E2, F1–F3, G1/G2):
   - Input: the 36 one-hot cards + the forehand flag. Output: softmax over 7 actions (6 trump modes + push).
     Loss: categorical cross-entropy. Push is masked out when the player is not forehand.
   - Data: hold out a stratified test set. As in the notebook exercise, optionally keep only good players, by user
     id and `Training Data/stat/player_all_stat.json`.
   - Experiments: depth and width, optimizers (SGD, Adam, ...), parameter count, and over/underfitting curves
     (G1). Compare with the Exercise 8 models (logistic regression, random forest) and the current heuristic,
     by accuracy and in play with the harness.
2. **Learned card play** (Exercise 11):
   - A policy network (softmax over 36 cards, invalid cards masked), trained supervised on the human games.
   - Start with minimal features (hand, cards played, current trick, trump), then extend them (who played which
     card, forehand, points so far). Keep the network small at first.
   - Compare it as a bot against ISMCTS (Globi). The reward is the team's.
3. **Deep-learning-augmented MCTS** (Exercise 12, lectures K2–K4, J2):
   - The policy network enters as the prior in the selection (PUCT, as in AlphaGo / AlphaZero) and as the rollout
     policy. A value network (expected team points from an observation) replaces or shortens the rollouts.
   - Optionally refine by self-play (J2, policy gradients / PPO) with a *diverse* opponent pool (rule bots, ISMCTS,
     alpha-beta, earlier networks), as the exercise warns against training only against its own past versions.
4. **Comparison study, extended:** add the DL bots (trump network + heuristic play, policy-network bot,
   DL-augmented MCTS) to the harness against random, rule-based, ISMCTS, PIMC and alpha-beta
   (`alphabeta/agent_alphabeta.py`). Question: does any method win clearly against another, or against a specific
   opponent type?
5. **Deployment of networks:** the EC2 micro instance has too little memory for TensorFlow. Trained Keras weights are
   exported to `.npz` and the forward pass (dense layers + ReLU + softmax) runs in numpy within the existing service.
   The training code stays in Keras.
6. **Optional, if a clear crossover appears in item 4:** revisit opponent adaptation against search and DL bots, with
   policy-based inference in the determinization.

## 7. Submission checklist (due 08.01.2027)
- [ ] Final tournament result and analysis (_TODO_ after 17.12.2026)
- [ ] Short video
- [ ] This fact sheet, final version
- [ ] Source of bot and training (repository link)
