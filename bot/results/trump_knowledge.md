## Trump knowledge vs Globi (plain ISMCTS) (400 deals x 2 seatings, seed 4242, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| mcts_inf | mcts | 400 | +1.2 ± 2.3 | 49.1% | no |
| mcts_trump | mcts | 400 | +4.8 ± 3.0 | 52.1% | yes |
| mcts_trump_inf | mcts | 400 | +5.2 ± 3.1 | 52.8% | yes |

## Simulated trump vs rule_based_v2 (compare mcts +13.7 +/- 3.1, same deals) (200 deals x 2 seatings, seed 2026, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| mcts_trump | rule_based_v2 | 200 | +15.4 ± 4.3 | 58.8% | yes |

