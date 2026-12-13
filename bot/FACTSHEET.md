# Fact sheet – Globi, a Jass bot (DL4G HS 2026)

> **Draft** (13.12.2026, before the final tournament). Final version due Fri 08.01.2027, with the video and the
> source of the bot and its training. Items marked _TODO_ are completed after the tournament.

| | |
|---|---|
| Team | Philip Lackmann _(TODO: second member, if any)_ |
| Bot name / URL | `globi` – `http://<elastic-ip>:8888/globi` |
| Approach | Information Set Monte Carlo Tree Search (SO-ISMCTS) with heuristic rollouts; rule-based trump selection |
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

### Trump selection
The hand-scoring heuristic of the rule-based bot v2: each card gets points per trump mode (Buur 25, Nell 19, ...),
the mode with the highest score is chosen, and forehand pushes below a threshold of 68.
_(Future work: replace it with a learned trump network, see section 6.)_

## 2. Adaptive bot (`agent_adaptive.py`)
Idea: other groups will most likely deploy a single method. If our bot recognises the opponent's type, it can switch
to a strategy that exploits it.
- **Recognition from play alone.** Requests contain no opponent identity, so at the end of every round (at our last
  card, or on `/game_info`) the bot rebuilds the opponents' hands from the trick history. It then replays each
  opponent decision through the rule-based bots v1 and v2.
- **Classification.** A likelihood test over a sliding window of ~150 decisions compares the classes *random*,
  *rule-based v1*, *rule-based v2* and *strong/unknown* (plays reasonable moves, but not deterministically).
- **Switching.** MCTS normally assumes the opponents play well, because they search with UCB in the tree. Against
  a recognised weak or rule-based opponent, the opponents are instead simulated with an explicit policy model
  (random or greedy heuristic). The search then exploits their actual behaviour instead of fearing the best reply.
- **Result:** _see section 4._

## 3. Architecture and deployment
- `player_service.py` serves the bots with the jass-kit Flask blueprint. `/globi` is a stable alias for the chosen
  bot, so the tournament URL never changes. The `/game_info` view is replaced, so that finished games reach the
  adaptive bot.
- gunicorn runs with **one worker process and 8 threads**: the opponent profile lives in memory, and every request
  ends after its wall-clock budget even when several games run in parallel.
- systemd unit `deploy/jass-bot.service` with `Restart=always`. It survives reboots (Elastic IP).

## 4. Evaluation
Method (Exercise 6, `evaluate.py`):
- A fixed set of deals from a seed, independent of the bots' randomness.
- Each deal is played twice with the seats swapped (duplicate), so the luck of the cards cancels out.
- Results are the mean point difference per deal with a 95 % confidence interval.
- MCTS variants run a fixed 1,500 iterations per card, for reproducibility.

_Results tables: `results/comparison.md`, `results/opponent_model.md`. Summary:_

RESULTS_PLACEHOLDER

## 5. Lessons learned
- A well-made rule-based bot is a strong baseline. MCTS needed a fast simulator before it could beat it within
  the time budget.
- Duplicate deals with confidence intervals are essential: win rates over a few hundred games are too noisy to
  tell variants apart.
- With only a few rounds per opponent, telling opponents apart is easy for deterministic rule bots, and hard
  between random play and a low-budget search bot. Both look "noisy" when compared with a rule bot.

## 6. Future plans
1. **Deep neural trump selection** (Exercise 10): an MLP on the one-hot hand (+ forehand flag), trained with
   cross-entropy on the Swisslos human games (`Training Data/`), compared against the heuristic and the classic ML
   models. Inference exported to numpy, so it runs on the micro instance.
2. **Learned card play** (Exercise 11): a policy network on features of the observation (hand, played cards per
   player, current trick, trump, position), trained supervised on human games and then refined by self-play with
   the team reward.
3. **DL-augmented MCTS** (Exercise 12): the policy network as a prior in the selection (PUCT) and in the
   rollouts, and a value network to cut rollouts short. A network could also predict the opponents' hands, for
   better determinizations than uniform sampling.
4. **Extended comparison study:** add the DL variants to the harness and look for opponent types against which
   a different method wins (crossover). Self-play with a *diverse* opponent pool (rule, MCTS, DL), not only its own
   past versions.
5. **Adaptive bot v2:** switch between search and DL policies (not only MCTS opponent models). Classify the
   opponents with a learned model on behavioural features, and keep a separate profile per match if the server
   ever provides a game id.
6. **Speed:** port the simulator to C++ (jass-kit-cpp) or numba to get 10–50x more iterations within the budget.

## 7. Submission checklist (due 08.01.2027)
- [ ] Final tournament result and analysis (_TODO_ after 17.12.2026)
- [ ] Short video
- [ ] This fact sheet, final version
- [ ] Source of bot and training (repository link)
