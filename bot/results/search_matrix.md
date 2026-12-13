## Counter-strategy matrix: our strategies vs search opponents (150 deals x 2 seatings, seed 77, MCTS 1500 iterations/card)

| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |
|---|---|---|---|---|---|
| mcts | ab_d1 | 150 | +37.1 ± 4.4 | 73.0% | yes |
| mcts | ab_d2 | 150 | +24.2 ± 3.8 | 64.7% | yes |
| mcts | mcts_small | 150 | +1.7 ± 3.3 | 52.7% | no |
| mcts | mcts_pimc_rand | 150 | +2.3 ± 3.6 | 52.3% | no |
| mcts_pimc | ab_d1 | 150 | +36.4 ± 4.0 | 69.0% | yes |
| mcts_pimc | ab_d2 | 150 | +25.9 ± 4.0 | 62.7% | yes |
| mcts_pimc | mcts_small | 150 | +4.9 ± 3.5 | 51.0% | yes |
| mcts_pimc | mcts_pimc_rand | 150 | +1.4 ± 3.6 | 50.7% | no |
| mcts_pimc | mcts | 150 | -3.6 ± 3.7 | 48.0% | no |
| mcts_opp_heur | ab_d1 | 150 | +37.5 ± 4.2 | 69.0% | yes |
| mcts_opp_heur | ab_d2 | 150 | +25.1 ± 4.1 | 66.7% | yes |
| mcts_opp_heur | mcts_small | 150 | +4.1 ± 4.3 | 53.7% | no |
| mcts_opp_heur | mcts_pimc_rand | 150 | -4.3 ± 3.3 | 48.3% | yes |
| mcts_opp_heur | mcts | 150 | -6.6 ± 3.6 | 49.0% | yes |
| mcts_opp_random | ab_d1 | 150 | +38.3 ± 3.9 | 69.7% | yes |
| mcts_opp_random | ab_d2 | 150 | +25.9 ± 3.8 | 64.7% | yes |
| mcts_opp_random | mcts_small | 150 | +3.2 ± 3.5 | 54.3% | no |
| mcts_opp_random | mcts_pimc_rand | 150 | +1.3 ± 3.7 | 49.3% | no |
| mcts_opp_random | mcts | 150 | -0.3 ± 3.5 | 49.7% | no |
| ab_d2 | ab_d1 | 150 | +19.6 ± 3.7 | 58.7% | yes |
| ab_d2 | mcts_small | 150 | -22.1 ± 3.9 | 38.0% | yes |
| ab_d2 | mcts_pimc_rand | 150 | -22.4 ± 3.7 | 40.0% | yes |
| ab_d2 | mcts | 150 | -25.5 ± 3.8 | 33.7% | yes |

