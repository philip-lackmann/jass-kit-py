## Adaptive bot vs opponents (compare with mcts rows in comparison.md, same deals) (200 deals x 2 seatings, seed 2026, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| adaptive | random | 200 | +79.6 ± 5.5 | 89.8% | yes |
| adaptive | rule_based | 200 | +52.2 ± 4.9 | 76.5% | yes |
| adaptive | rule_based_v2 | 200 | +10.2 ± 3.5 | 55.2% | yes |
| adaptive | mcts_pimc | 200 | +2.5 ± 3.1 | 51.0% | no |
| mcts | mcts_pimc | 200 | -0.5 ± 3.0 | 48.5% | no |
| adaptive | mcts | 200 | -0.5 ± 2.9 | 49.0% | no |

