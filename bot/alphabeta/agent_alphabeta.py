"""
Determinized alpha-beta agent (Exercise 3 + determinization), mainly an opponent for the comparison study: it is the
kind of search bot other teams are likely to deploy.

For each of `samples` determinizations (other hands sampled consistently with the observation), every valid card is
evaluated by minimax with alpha-beta pruning: our team maximises and the opponents minimise the points our team makes
until the horizon. The horizon is the end of the current trick plus `depth - 1` further tricks; once at most
`endgame_cards` cards are left, the search runs to the end of the round (exact). The card with the best mean value
over all samples is played.
"""
import random
import time

import numpy as np
from jass.agents.agent import Agent
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.determinize import Determinizer
from mcts.fast_game import RANK, VALUE, FastGame, cards_of

INF = 10 ** 6


def _ordered(game: FastGame, cards):
    """Valuable and strong cards first: better pruning."""
    value, rank = VALUE[game.trump], RANK[game.trump]
    return sorted(cards, key=lambda c: (-value[c], -rank[c]))


def alphabeta(game: FastGame, target: int, alpha: int, beta: int, team: int, counter: list) -> int:
    """Points of `team` at the horizon (`target` cards played), with both teams playing optimally."""
    counter[0] += 1
    if game.nr_played >= target:
        return game.points[team]
    cards = _ordered(game, cards_of(game.valid()))
    if game.player % 2 == team:
        best = -INF
        for c in cards:
            child = game.copy()
            child.play(c)
            v = alphabeta(child, target, alpha, beta, team, counter)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    best = INF
    for c in cards:
        child = game.copy()
        child.play(c)
        v = alphabeta(child, target, alpha, beta, team, counter)
        if v < best:
            best = v
        if best < beta:
            beta = best
        if alpha >= beta:
            break
    return best


class AlphaBetaAgent(Agent):
    def __init__(self, depth: int = 2, samples: int = 12, endgame_cards: int = 12, seconds: float = None,
                 seed: int = None):
        """
        Args:
            depth: number of tricks searched, counting the current one
            samples: number of determinizations
            endgame_cards: search to the end of the round when at most this many cards are left to be played
            seconds: optional time limit per card; samples are stopped when it is reached (at least one is done)
        """
        self.depth = depth
        self.samples = samples
        self.endgame_cards = endgame_cards
        self.seconds = seconds
        self.rng = random.Random(seed)
        self._rule = RuleSchieber()
        self._trump_agent = RuleBasedAgentV2()
        self.nodes = 0

    def action_trump(self, obs: GameObservation) -> int:
        return self._trump_agent.action_trump(obs)

    def action_play_card(self, obs: GameObservation) -> int:
        valid = [int(c) for c in np.flatnonzero(self._rule.get_valid_cards_from_obs(obs))]
        if len(valid) == 1:
            return valid[0]
        det = Determinizer(obs, self.rng)
        team = obs.player % 2
        played = int(obs.nr_played_cards)
        if 36 - played <= self.endgame_cards:
            target = 36
        else:
            target = min(36, (played // 4 + self.depth) * 4)
        totals = dict.fromkeys(valid, 0)
        counter = [0]
        deadline = None if self.seconds is None else time.perf_counter() + self.seconds
        for s in range(self.samples):
            game = det.sample_game()
            for c in valid:
                child = game.copy()
                child.play(c)
                totals[c] += alphabeta(child, target, -INF, INF, team, counter)
            if deadline is not None and time.perf_counter() > deadline:
                break
        self.nodes = counter[0]
        return max(valid, key=lambda c: totals[c])
