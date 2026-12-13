## MCTS variants vs reference bots (200 deals x 2 seatings, seed 2026, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| mcts | random | 200 | +83.1 ± 5.0 | 91.5% | yes |
| mcts | rule_based | 200 | +55.1 ± 4.6 | 78.0% | yes |
| mcts | rule_based_v2 | 200 | +13.7 ± 3.1 | 57.8% | yes |
| mcts_rand | random | 200 | +78.4 ± 5.4 | 87.2% | yes |
| mcts_rand | rule_based | 200 | +60.2 ± 4.8 | 77.5% | yes |
| mcts_rand | rule_based_v2 | 200 | +15.8 ± 3.1 | 58.2% | yes |
| mcts_pimc | random | 200 | +74.9 ± 5.0 | 88.0% | yes |
| mcts_pimc | rule_based | 200 | +56.6 ± 5.0 | 77.5% | yes |
| mcts_pimc | rule_based_v2 | 200 | +13.3 ± 3.2 | 56.2% | yes |
| mcts_pimc_rand | random | 200 | +82.0 ± 5.3 | 89.5% | yes |
| mcts_pimc_rand | rule_based | 200 | +59.0 ± 4.7 | 75.0% | yes |
| mcts_pimc_rand | rule_based_v2 | 200 | +11.0 ± 3.3 | 53.5% | yes |
| mcts_small | random | 200 | +78.5 ± 5.2 | 88.5% | yes |
| mcts_small | rule_based | 200 | +51.6 ± 5.3 | 75.5% | yes |
| mcts_small | rule_based_v2 | 200 | +7.5 ± 3.3 | 56.0% | yes |
| mcts_large | random | 200 | +80.5 ± 5.4 | 87.2% | yes |
| mcts_large | rule_based | 200 | +54.9 ± 4.9 | 77.0% | yes |
| mcts_large | rule_based_v2 | 200 | +15.3 ± 3.2 | 56.8% | yes |

## Head to head (200 deals x 2 seatings, seed 2026, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| mcts | mcts_pimc | 200 | +1.3 ± 3.1 | 51.2% | no |
| mcts | mcts_rand | 200 | +0.5 ± 3.1 | 50.0% | no |
| mcts_large | mcts | 200 | -0.4 ± 2.9 | 48.5% | no |
| mcts | mcts_c03 | 200 | -2.5 ± 3.0 | 47.8% | no |
| mcts | mcts_c15 | 200 | +0.0 ± 3.0 | 48.5% | no |
| rule_based_v2 | rule_based | 200 | +52.4 ± 4.8 | 74.0% | yes |
| rule_based_v2 | random | 200 | +69.6 ± 5.2 | 86.5% | yes |
| rule_based | random | 200 | +21.7 ± 6.1 | 60.5% | yes |

