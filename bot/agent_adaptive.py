"""
Adaptive bot v1: recognises what kind of bot the opponents are and switches its strategy.

Requests from the server carry no game id or opponent identity, so the opponents are recognised from their play:

1. Profiling. At our last card of a round (and on /game_info, if the server sends it) the complete trick history
   is known. The hand an opponent held at trick t is then (almost exactly) the set of cards it played from trick t
   on. From this we rebuild the opponent's observation for each of its decisions and ask: which card would
   rule_based (v1) and rule_based_v2 have played here? Decisions with only one valid card are skipped.
2. Classification. Over a sliding window of recent decisions we compute the log-likelihood of the observed cards
   under four models: uniformly random, v1 and v2 (each with epsilon noise), and an "unknown/strong" model
   (agrees with v2 more often than chance, but not like a deterministic rule bot). The most likely model wins,
   once enough decisions are collected.
3. Switching. The card play is MCTS in all cases, but its opponent model follows the class, as configured by
   STRATEGY (chosen from the comparison study, see results/comparison.md):
   - random-like opponents are simulated as random players (exploits weak play instead of fearing the best reply)
   - rule-like opponents are simulated with the greedy heuristic policy
   - unknown/strong opponents: plain ISMCTS (opponents assumed to play well)
"""
import copy
import logging
import math
import threading
from collections import OrderedDict, deque

import numpy as np
from jass.agents.agent import Agent
from jass.game.game_observation import GameObservation

from agent_rule_based import RuleBasedAgent
from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.agent_mcts import MCTSAgent
from mcts.agent_mcts import rollout_heuristic
from mcts.fast_game import VALUE, FastGame, cards_of, mask_of, trick_winner_pos, valid_cards

RANDOM, RULE_V1, RULE_V2, STRONG = 'random', 'rule_based', 'rule_based_v2', 'strong'
CLASSES = (RANDOM, RULE_V1, RULE_V2, STRONG)

# MCTS opponent model per detected class (None = opponents search like us); see the decision gate in the fact sheet
STRATEGY = {RANDOM: 'random', RULE_V1: 'heuristic', RULE_V2: 'heuristic', STRONG: None}

EPSILON = 0.1            # noise of the rule-bot models
STRONG_AGREEMENT = 0.7   # probability that the "strong" model plays one of the reasonable cards
WINDOW = 150             # decisions kept (about 8-10 rounds against the same team)
MIN_DECISIONS = 20       # below this the default strategy is used
MIN_LOG_LR = 3.0         # a rule class must beat random and strong by this log-likelihood margin


class OpponentProfiler:
    def __init__(self):
        self._v1 = RuleBasedAgent()
        self._v2 = RuleBasedAgentV2()
        self.decisions = deque(maxlen=WINDOW)   # (nr valid, ==v1, ==v2, regret or None, nr reasonable, played reasonable)
        self._seen_rounds = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def round_key(obs: GameObservation):
        return int(obs.dealer), int(obs.trump), int(obs.declared_trump), int(obs.tricks[0, 0]), int(obs.tricks[0, 1])

    def observe(self, obs: GameObservation, my_team: int) -> bool:
        """Analyse the round in `obs` if it is (nearly) complete and not analysed yet. Returns True if analysed."""
        if obs.nr_tricks < 8 or obs.trump < 0:
            return False
        key = self.round_key(obs)
        with self._lock:
            if key in self._seen_rounds:
                return False
            self._seen_rounds[key] = True
            while len(self._seen_rounds) > 200:
                self._seen_rounds.popitem(last=False)
        try:
            new = self._analyse(obs, my_team)
        except Exception:
            logging.exception('profiling failed')
            return False
        with self._lock:
            self.decisions.extend(new)
        return True

    def _analyse(self, obs: GameObservation, my_team: int):
        tricks = obs.tricks
        first = obs.trick_first_player
        nr_complete = obs.nr_tricks
        last = min(nr_complete, 8)  # index of the last trick containing cards
        # cards each player played from trick t on: hand at the start of trick t (minus unknown later cards)
        played_from = np.zeros((10, 4, 36), np.int32)
        for t in range(last, -1, -1):
            played_from[t] = played_from[t + 1]
            for pos in range(4):
                card = tricks[t, pos]
                if card >= 0:
                    played_from[t, (first[t] - pos) % 4, card] = 1

        results = []
        for t in range(nr_complete):
            for pos in range(4):
                player = (first[t] - pos) % 4
                if player % 2 == my_team:
                    continue
                card = int(tricks[t, pos])
                hand = played_from[t, player].copy()
                trick_cards = [int(c) for c in tricks[t, :pos]]
                valid = cards_of(valid_cards(mask_of(np.flatnonzero(hand)), trick_cards, int(obs.trump)))
                if card not in valid or len(valid) < 2:
                    continue
                o = self._observation_for(obs, player, t, pos, hand)
                regret = self._last_position_regret(trick_cards, card, valid, player, int(obs.trick_first_player[t]),
                                                    int(obs.trump)) if pos == 3 else None
                c1, c2 = self._v1.action_play_card(o), self._v2.action_play_card(o)
                reasonable = {c1, c2}
                if pos > 0:
                    g = FastGame([0, 0, 0, 0], int(obs.trump), player, trick_cards, int(obs.trick_first_player[t]),
                                 4 * t + pos, [0, 0])
                    reasonable.add(rollout_heuristic(g, valid, None))
                results.append((len(valid), card == c1, card == c2, regret,
                                len(reasonable), card in reasonable))
        return results

    @staticmethod
    def _last_position_regret(trick_cards, card, valid, player, first, trump) -> float:
        """
        As last player of a trick the outcome of each card is known: +points if the player's team takes the trick,
        -points otherwise. Regret = best outcome - outcome of the played card. Good players have a small regret
        (they only give up points to save a strong card), random players a large one.
        """
        def outcome(c):
            trick = trick_cards + [c]
            winner = (first - trick_winner_pos(trick, trump)) % 4
            points = sum(VALUE[trump][x] for x in trick)
            return points if winner % 2 == player % 2 else -points
        return max(outcome(c) for c in valid) - outcome(card)

    @staticmethod
    def _observation_for(obs: GameObservation, player: int, t: int, pos: int, hand) -> GameObservation:
        o = GameObservation()
        o.dealer = obs.dealer
        o.player = player
        o.player_view = player
        o.trump = obs.trump
        o.forehand = obs.forehand
        o.declared_trump = obs.declared_trump
        o.hand = hand
        o.tricks[:t] = obs.tricks[:t]
        o.tricks[t, :pos] = obs.tricks[t, :pos]
        o.trick_winner[:t] = obs.trick_winner[:t]
        o.trick_points[:t] = obs.trick_points[:t]
        o.trick_first_player[:t + 1] = obs.trick_first_player[:t + 1]
        o.nr_tricks = t
        o.nr_cards_in_trick = pos
        o.current_trick = o.tricks[t]
        o.nr_played_cards = 4 * t + pos
        return o

    def log_likelihoods(self) -> dict:
        with self._lock:
            decisions = list(self.decisions)
        ll = dict.fromkeys(CLASSES, 0.0)
        for k, m1, m2, _, u, mu in decisions:
            ll[RANDOM] += math.log(1.0 / k)
            ll[RULE_V1] += math.log((1 - EPSILON) * m1 + EPSILON / k)
            ll[RULE_V2] += math.log((1 - EPSILON) * m2 + EPSILON / k)
            # strong: mostly one of the reasonable moves (rule moves or greedy heuristic), sometimes something else
            ll[STRONG] += math.log(STRONG_AGREEMENT * mu / u + (1 - STRONG_AGREEMENT) / k)
        return ll

    def mean_regret(self):
        with self._lock:
            regrets = [d[3] for d in self.decisions if d[3] is not None]
        return (float(np.mean(regrets)), len(regrets)) if regrets else (0.0, 0)

    def classify(self) -> str:
        """
        Rule bots are recognised by the likelihood of their exact card choices. Random and strong bots both look
        noisy to the rule models; they are told apart by how often they play one of the reasonable cards.
        """
        if len(self.decisions) < MIN_DECISIONS:
            return STRONG
        ll = self.log_likelihoods()
        rule = max((RULE_V1, RULE_V2), key=ll.get)
        if ll[rule] - max(ll[RANDOM], ll[STRONG]) >= MIN_LOG_LR:
            return rule
        if ll[RANDOM] - ll[STRONG] >= MIN_LOG_LR:
            return RANDOM
        return STRONG

    def stats(self) -> dict:
        with self._lock:
            d = list(self.decisions)
        if not d:
            return dict(n=0)
        return dict(n=len(d), chance=float(np.mean([x[0] and 1 / x[0] for x in d])),
                    agree_v1=float(np.mean([x[1] for x in d])), agree_v2=float(np.mean([x[2] for x in d])),
                    reasonable=float(np.mean([x[5] for x in d])), chance_reasonable=float(np.mean([x[4] / x[0] for x in d])),
                    regret=self.mean_regret()[0], regret_n=self.mean_regret()[1])


class AdaptiveAgent(Agent):
    def __init__(self, seconds: float = None, iterations: int = None, seed: int = None, strategy: dict = None):
        self.profiler = OpponentProfiler()
        self.strategy = dict(STRATEGY if strategy is None else strategy)
        self.mcts = {model: MCTSAgent('ismcts', 'heuristic', seconds=seconds, iterations=iterations, seed=seed,
                                      opponent_model=model)
                     for model in set(self.strategy.values())}
        self.detected = STRONG
        self.history = []  # detected class after each analysed round (for evaluation)

    def action_trump(self, obs: GameObservation) -> int:
        return self.mcts[self.strategy[STRONG]].action_trump(obs)

    def action_play_card(self, obs: GameObservation) -> int:
        if self.profiler.observe(obs, obs.player % 2):
            previous = self.detected
            self.detected = self.profiler.classify()
            self.history.append(self.detected)
            if previous != self.detected:
                logging.info('opponent class %s -> %s %s', previous, self.detected, self.profiler.stats())
        return self.mcts[self.strategy[self.detected]].action_play_card(obs)

    def profile(self) -> dict:
        """Current opponent profile, for the /profile endpoint."""
        return dict(detected=self.detected, opponent_model=self.strategy[self.detected],
                    stats=self.profiler.stats(),
                    log_likelihoods={k: round(v, 1) for k, v in self.profiler.log_likelihoods().items()},
                    history=self.history[-20:])

    def game_info(self, obs: GameObservation) -> None:
        """Complete round from the server's /game_info message (if it is sent): profile it as well."""
        if obs.player_view >= 0 and self.profiler.observe(copy.copy(obs), obs.player_view % 2):
            self.detected = self.profiler.classify()


def make_adaptive(name: str, iterations: int = None, seed: int = None) -> AdaptiveAgent:
    """Factory for evaluate.py: 'adaptive' uses STRATEGY."""
    return AdaptiveAgent(iterations=iterations, seed=seed)
