"""
Evaluation harness (Exercise 6): compares two bots on a fixed set of deals.

- Deals come from a seeded generator that is independent of the bots' own randomness, so every experiment with the
  same --seed uses exactly the same cards.
- Each deal is played twice with the teams swapped between the seats (duplicate play), so the luck of the deal
  cancels out. The dealer rotates over the deals.
- Reported per pairing: mean point difference per deal (A - B, averaged over both seatings) with a 95 % confidence
  interval, and the share of games in which A made more points.

Usage (from the bot directory):
    python evaluate.py --deals 200 --pairs mcts:rule_based_v2
    python evaluate.py --deals 300 --round-robin random,rule_based,rule_based_v2,mcts --out results/comparison.md
    python evaluate.py --deals 300 --candidates mcts,mcts_pimc --references random,rule_based,rule_based_v2
"""
import argparse
import json
import math
import os
import time
from itertools import combinations
from multiprocessing import Pool

import numpy as np
from jass.agents.agent_random_schieber import AgentRandomSchieber
from jass.game.const import PUSH
from jass.game.game_sim import GameSim
from jass.game.rule_schieber import RuleSchieber

from agent_rule_based import RuleBasedAgent
from agent_rule_based_v2 import RuleBasedAgentV2

# iterations per card for the MCTS variants in the study (reproducible and independent of the machine's speed);
# the deployed bot uses a time budget instead
STUDY_ITERATIONS = int(os.environ.get('JASS_STUDY_ITERATIONS', '1500'))
# sampled deals per trump decision for the simulated trump selection (reproducible, like the iterations)
TRUMP_SAMPLES = int(os.environ.get('JASS_STUDY_TRUMP_SAMPLES', '300'))


def make_bot(name: str, seed: int):
    """Create a bot by name. Each worker process creates its own instances."""
    from mcts.agent_mcts import MCTSAgent
    it = STUDY_ITERATIONS
    factories = {
        'random': lambda: AgentRandomSchieber(),
        'rule_based': lambda: RuleBasedAgent(),
        'rule_based_v2': lambda: RuleBasedAgentV2(),
        'mcts': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, seed=seed),
        'mcts_rand': lambda: MCTSAgent('ismcts', 'random', iterations=it, seed=seed),
        'mcts_pimc': lambda: MCTSAgent('pimc', 'heuristic', iterations=it, seed=seed),
        'mcts_pimc_rand': lambda: MCTSAgent('pimc', 'random', iterations=it, seed=seed),
        'mcts_small': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it // 4, seed=seed),
        'mcts_large': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it * 3, seed=seed),
        'mcts_c03': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, c_explore=0.3, seed=seed),
        'mcts_c15': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, c_explore=1.5, seed=seed),
        # trump knowledge: simulated trump selection and/or inference from the trump declaration
        'mcts_inf': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, seed=seed, inference=True),
        'mcts_trump': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, seed=seed, trump='simulation',
                                        trump_seconds=60, trump_samples=TRUMP_SAMPLES),
        'mcts_trump_inf': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, seed=seed, trump='simulation',
                                            trump_seconds=60, trump_samples=TRUMP_SAMPLES, inference=True),
        'mcts_opp_random': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, seed=seed, opponent_model='random'),
        'mcts_opp_heur': lambda: MCTSAgent('ismcts', 'heuristic', iterations=it, seed=seed,
                                           opponent_model='heuristic'),
    }
    if name.startswith('ab_d'):
        # determinized alpha-beta, e.g. ab_d1, ab_d2 (depth in tricks, exact endgame for the last 12 cards)
        from alphabeta.agent_alphabeta import AlphaBetaAgent
        return AlphaBetaAgent(depth=int(name[4:]), samples=12, endgame_cards=12, seed=seed)
    return factories[name]()


def deal(seed: int, deal_nr: int) -> np.ndarray:
    rng = np.random.default_rng([seed, deal_nr])
    cards = rng.permutation(36)
    hands = np.zeros((4, 36), np.int32)
    for p in range(4):
        hands[p, cards[p * 9:(p + 1) * 9]] = 1
    return hands


def play_round(players, hands: np.ndarray, dealer: int) -> np.ndarray:
    """Play one round with the reference simulator and return the points [team 0, team 1]."""
    sim = GameSim(rule=RuleSchieber())
    sim.init_from_cards(hands=hands, dealer=dealer)
    trump = players[sim.state.player].action_trump(sim.get_observation())
    sim.action_trump(trump)
    if trump == PUSH:
        sim.action_trump(players[sim.state.player].action_trump(sim.get_observation()))
    rule = sim.rule
    for _ in range(36):
        obs = sim.get_observation()
        card = players[sim.state.player].action_play_card(obs)
        if not rule.get_valid_cards_from_obs(obs)[card]:
            raise RuntimeError('{} played an illegal card'.format(type(players[sim.state.player]).__name__))
        sim.action_play_card(card)
    for p in players:
        if hasattr(p, 'round_finished'):
            p.round_finished(sim.state)
    return sim.state.points.copy()


def run_chunk(args):
    """Play deals [start, stop) for the pairing (a, b). Returns the per-deal point differences and A's game wins."""
    a_name, b_name, seed, start, stop = args
    a, b = make_bot(a_name, seed * 1000 + start), make_bot(b_name, seed * 1000 + start + 500)
    diffs, wins = [], 0
    for d in range(start, stop):
        hands = deal(seed, d)
        dealer = d % 4
        p1 = play_round([a, b, a, b], hands, dealer)  # A is team 0
        p2 = play_round([b, a, b, a], hands, dealer)  # A is team 1
        a_points = p1[0] + p2[1]
        b_points = p1[1] + p2[0]
        diffs.append((a_points - b_points) / 2)
        wins += int(p1[0] > p1[1]) + int(p2[1] > p2[0])
    return diffs, wins


def evaluate_pair(pool, a: str, b: str, deals: int, seed: int, chunk: int):
    tasks = [(a, b, seed, s, min(s + chunk, deals)) for s in range(0, deals, chunk)]
    diffs, wins = [], 0
    for d, w in pool.map(run_chunk, tasks):
        diffs.extend(d)
        wins += w
    diffs = np.array(diffs)
    margin = 1.96 * diffs.std(ddof=1) / math.sqrt(len(diffs))
    return dict(a=a, b=b, deals=deals, mean_diff=float(diffs.mean()), ci=float(margin),
                win_rate=wins / (2 * deals))


def format_results(results, title: str) -> str:
    lines = ['## ' + title, '',
             '| A | B | deals | mean diff A-B per deal (95% CI) | games won by A | significant |',
             '|---|---|---|---|---|---|']
    for r in results:
        sig = 'yes' if abs(r['mean_diff']) > r['ci'] else 'no'
        lines.append('| {a} | {b} | {deals} | {mean_diff:+.1f} ± {ci:.1f} | {win:.1%} | {sig} |'.format(
            win=r['win_rate'], sig=sig, **r))
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deals', type=int, default=200)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--chunk', type=int, default=10, help='deals per task (the bots persist within a task)')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--pairs', help='comma separated A:B pairs')
    parser.add_argument('--round-robin', help='comma separated bots, every pair is played')
    parser.add_argument('--candidates', help='comma separated bots, each plays every reference')
    parser.add_argument('--references', help='comma separated reference bots')
    parser.add_argument('--out', help='markdown file to append the results to')
    parser.add_argument('--title', default='Results')
    args = parser.parse_args()

    if args.pairs:
        pairs = [tuple(p.split(':')) for p in args.pairs.split(',')]
    elif args.round_robin:
        pairs = list(combinations(args.round_robin.split(','), 2))
    else:
        pairs = [(c, r) for c in args.candidates.split(',') for r in args.references.split(',') if c != r]

    results = []
    with Pool(args.workers) as pool:
        for a, b in pairs:
            start = time.time()
            r = evaluate_pair(pool, a, b, args.deals, args.seed, args.chunk)
            results.append(r)
            print('{a:>16} vs {b:<16} {mean_diff:+6.1f} ± {ci:4.1f}  won {win_rate:.1%}  ({t:.0f} s)'.format(
                t=time.time() - start, **r), flush=True)

    text = format_results(results, '{} ({} deals x 2 seatings, seed {}, MCTS {} iterations/card)'.format(
        args.title, args.deals, args.seed, STUDY_ITERATIONS))
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'a', encoding='utf-8') as f:
            f.write(text + '\n')
        with open(os.path.splitext(args.out)[0] + '.jsonl', 'a', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
