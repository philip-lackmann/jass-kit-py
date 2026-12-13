## Explicit opponent model (exploit) vs plain ISMCTS (120 deals x 2 seatings, seed 99, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| mcts | random | 120 | +75.7 ± 6.6 | 88.8% | yes |
| mcts_opp_random | random | 120 | +80.3 ± 7.4 | 89.6% | yes |
| mcts | rule_based_v2 | 120 | +12.8 ± 4.8 | 55.4% | yes |
| mcts_opp_heur | rule_based_v2 | 120 | +14.8 ± 4.7 | 56.7% | yes |
| mcts | rule_based | 120 | +60.8 ± 6.3 | 81.7% | yes |
| mcts_opp_heur | rule_based | 120 | +56.0 ± 6.3 | 81.7% | yes |
| mcts_opp_random | mcts | 120 | -1.1 ± 3.8 | 50.4% | no |
| mcts_opp_heur | mcts | 120 | -4.6 ± 4.7 | 46.2% | no |

