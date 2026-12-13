"""
Checks the opponent recognition of the adaptive bot: plays it against known bots and prints the profile statistics
and the detected class after each round. Run from the bot directory: python calibrate_profiler.py
"""
import sys
from collections import Counter

from agent_adaptive import AdaptiveAgent
from evaluate import deal, make_bot, play_round

DEALS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
OPPONENTS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['random', 'rule_based', 'rule_based_v2', 'mcts']

for name in OPPONENTS:
    bot = AdaptiveAgent(iterations=200, seed=1)
    opp = make_bot(name, seed=2)
    for d in range(DEALS):
        play_round([bot, opp, bot, opp], deal(7, d), d % 4)
    print('{:>14}: {} detected after each round: {}'.format(name, {k: round(v, 2) for k, v in bot.profiler.stats().items()},
                                                            ' '.join(h[:6] for h in bot.history)))
    print('{:>14}  log-likelihoods {}  -> {}'.format('', {k: round(v, 1) for k, v in bot.profiler.log_likelihoods().items()},
                                                     Counter(bot.history[-5:]).most_common(1)[0][0]))
