"""
Monte Carlo tree search agent for Schieber (Exercise 4).

Card play uses one of two ways to handle the hidden cards:
- 'ismcts': Single-Observer Information Set MCTS (Cowling et al. 2012). One tree is built over our information sets.
  Every iteration samples a new determinization (a guess of the other hands consistent with what we have seen)
  and descends only through moves that are legal in it. UCB1 uses availability counts instead of the parent's
  visit count. Sharing one tree over all samples avoids the strategy fusion of plain determinization.
- 'pimc': Perfect Information Monte Carlo (plain determinization). A separate UCT tree is built for each sampled
  deal, and the root visit counts are summed over all trees.

The reward of a playout is the points of the team that made the move into a node, divided by 157 (team reward:
points smeared onto the partner's trick count as much as our own tricks).

Trump selection reuses the hand-scoring heuristic of RuleBasedAgentV2.
"""
import math
import os
import random
import time

import numpy as np
from jass.agents.agent import Agent
from jass.game.const import OBE_ABE
from jass.game.game_observation import GameObservation
from jass.game.rule_schieber import RuleSchieber

from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.determinize import Determinizer
from mcts.trump_model import DeclarationModel, select_trump_by_simulation
from mcts.fast_game import COLOR, RANK, VALUE, FastGame, cards_of, trick_winner_pos

DEFAULT_SECONDS = float(os.environ.get('JASS_MCTS_SECONDS', '2.0'))


class Node:
    __slots__ = ('children', 'visits', 'reward', 'avail', 'player')

    def __init__(self, player: int):
        self.children = {}   # card -> Node
        self.visits = 0
        self.reward = 0.0    # summed reward of the player who made the move into this node
        self.avail = 1       # number of times this move was available when its parent was visited
        self.player = player


# ---------------------------------------------------------------------------------------------------------------------
# rollout policies: (game, valid cards as list, rng) -> card
# ---------------------------------------------------------------------------------------------------------------------

def rollout_random(game: FastGame, cards, rng) -> int:
    return cards[rng.randrange(len(cards))]


def rollout_heuristic(game: FastGame, cards, rng) -> int:
    """
    Cheap greedy policy, a light version of the rule-based bot:
    - leading: random card
    - partner winning the trick: give the non-trump card with the most points (smear)
    - otherwise: as last player take the trick with the most valuable winning card; earlier in the trick take it
      with the strongest card; if no card wins, throw away the card with the fewest points.
    """
    trick = game.trick
    if not trick or len(cards) == 1:
        return cards[rng.randrange(len(cards))]
    trump = game.trump
    value = VALUE[trump]
    rank = RANK[trump]
    win_pos = trick_winner_pos(trick, trump)
    winner = (game.trick_first - win_pos) % 4
    if winner % 2 == game.player % 2:
        non_trump = [c for c in cards if COLOR[c] != trump] or cards
        return max(non_trump, key=lambda c: (value[c], -rank[c]))

    best = trick[win_pos]
    lead = COLOR[trick[0]]
    best_is_trump = trump < OBE_ABE and COLOR[best] == trump
    winners = []
    for c in cards:
        color = COLOR[c]
        if trump < OBE_ABE and color == trump:
            if not best_is_trump or rank[c] > rank[best]:
                winners.append(c)
        elif color == lead and not best_is_trump and rank[c] > rank[best]:
            winners.append(c)
    if winners:
        if len(trick) == 3:
            return max(winners, key=lambda c: (value[c], -rank[c]))
        return max(winners, key=lambda c: rank[c])
    return min(cards, key=lambda c: (value[c], rank[c]))


ROLLOUTS = {'random': rollout_random, 'heuristic': rollout_heuristic}


# ---------------------------------------------------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------------------------------------------------

def _iterate(root: Node, game: FastGame, rollout, rng, c_explore: float, my_team: int = 0,
             opponent_policy=None) -> None:
    """
    One MCTS iteration on the determinized `game` (modified in place).

    If `opponent_policy` is given, the opponents are not part of the tree: their moves are drawn from that policy
    (an explicit model of the opponent, e.g. random play against a random bot), also during the rollout.
    Otherwise both teams select moves by UCB1 (the opponent is assumed to play well).
    """
    node = root
    path = []
    while not game.is_done():
        cards = cards_of(game.valid())
        if opponent_policy is not None and game.player % 2 != my_team:
            game.play(opponent_policy(game, cards, rng))
            continue
        children = node.children
        untried = [c for c in cards if c not in children]
        if untried:
            card = untried[rng.randrange(len(untried))]
            for c in cards:
                if c in children:
                    children[c].avail += 1
            child = Node(game.player)
            children[card] = child
            game.play(card)
            path.append(child)
            break
        # all available moves expanded: UCB1 with availability counts
        best_value = -1.0
        best_card = cards[0]
        for c in cards:
            ch = children[c]
            ch.avail += 1
            v = ch.reward / ch.visits + c_explore * math.sqrt(math.log(ch.avail) / ch.visits)
            if v > best_value:
                best_value = v
                best_card = c
        node = children[best_card]
        game.play(best_card)
        path.append(node)

    if opponent_policy is None:
        while not game.is_done():
            game.play(rollout(game, cards_of(game.valid()), rng))
    else:
        while not game.is_done():
            policy = rollout if game.player % 2 == my_team else opponent_policy
            game.play(policy(game, cards_of(game.valid()), rng))

    r0 = game.points[0] / 157.0
    for n in path:
        n.visits += 1
        n.reward += r0 if n.player % 2 == 0 else 1.0 - r0


class MCTSAgent(Agent):
    def __init__(self, mode: str = 'ismcts', rollout: str = 'heuristic', seconds: float = None,
                 iterations: int = None, c_explore: float = 0.7, pimc_samples: int = 20, seed: int = None,
                 opponent_model: str = None, trump: str = 'heuristic', inference: bool = False,
                 trump_seconds: float = None, trump_samples: int = 400):
        """
        Args:
            mode: 'ismcts' or 'pimc'
            rollout: 'random' or 'heuristic'
            seconds: time budget per card (default: env JASS_MCTS_SECONDS or 2.0), ignored if iterations is set
            iterations: fixed number of iterations per card (reproducible, used for evaluation)
            c_explore: UCB1 exploration constant (rewards are in [0, 1])
            pimc_samples: number of determinizations (trees) for 'pimc'
            opponent_model: None (opponents search like us), 'random' or 'heuristic': explicit opponent policy
            trump: 'heuristic' (hand scoring of the rule-based bot v2) or 'simulation' (play out sampled deals)
            inference: sample hidden hands consistent with the trump declaration (declarer strong, pusher weak)
            trump_seconds / trump_samples: budget of the trump simulation (default: same time budget as a card)
        """
        assert mode in ('ismcts', 'pimc')
        self.mode = mode
        self.rollout = ROLLOUTS[rollout]
        self.seconds = DEFAULT_SECONDS if seconds is None else seconds
        self.iterations = iterations
        self.c_explore = c_explore
        self.pimc_samples = pimc_samples
        self.opponent_model = opponent_model
        assert trump in ('heuristic', 'simulation')
        self.trump = trump
        self.inference = inference
        self.trump_seconds = self.seconds if trump_seconds is None else trump_seconds
        self.trump_samples = trump_samples
        self.rng = random.Random(seed)
        self._rule = RuleSchieber()
        self._trump_agent = RuleBasedAgentV2()
        self.last_iterations = 0

    def action_trump(self, obs: GameObservation) -> int:
        if self.trump == 'heuristic':
            return self._trump_agent.action_trump(obs)
        from mcts.fast_game import mask_from_one_hot
        return select_trump_by_simulation(mask_from_one_hot(obs.hand), obs.player, obs.dealer,
                                          may_push=obs.forehand == -1, rng=self.rng, rollout=ROLLOUTS['heuristic'],
                                          seconds=self.trump_seconds, max_samples=self.trump_samples,
                                          partner_pushed=obs.forehand == 0)

    def action_play_card(self, obs: GameObservation) -> int:
        valid = np.flatnonzero(self._rule.get_valid_cards_from_obs(obs))
        if len(valid) == 1:
            return int(valid[0])
        visits = self.search(obs)
        # restrict to the cards the reference rules allow (they always agree with the simulator, this is a safeguard)
        return int(max(valid, key=lambda c: visits.get(int(c), 0)))

    def search(self, obs: GameObservation) -> dict:
        """Run the search and return the visit count of each card at the root."""
        declaration = None
        if self.inference:
            # the partner is our own bot: with heuristic trump selection its decision rule is known exactly
            declaration = DeclarationModel(obs.player, obs.dealer, obs.forehand, obs.declared_trump, obs.trump,
                                           partner_uses_heuristic=self.trump == 'heuristic')
        det = Determinizer(obs, self.rng, declaration)
        deadline = time.perf_counter() + self.seconds
        opp = ROLLOUTS[self.opponent_model] if self.opponent_model else None
        if self.mode == 'ismcts':
            root = Node(-1)
            n = 0
            while self._continue(n, deadline):
                _iterate(root, det.sample_game(), self.rollout, self.rng, self.c_explore, obs.player % 2, opp)
                n += 1
            self.last_iterations = n
            return {c: ch.visits for c, ch in root.children.items()}

        # pimc: split the budget evenly over the samples
        visits = {}
        total = 0
        per_sample_iterations = None if self.iterations is None else max(1, self.iterations // self.pimc_samples)
        start = time.perf_counter()
        for s in range(self.pimc_samples):
            sample_deadline = start + self.seconds * (s + 1) / self.pimc_samples
            game = det.sample_game()
            root = Node(-1)
            n = 0
            while (n < per_sample_iterations) if per_sample_iterations else (
                    n % 8 != 0 or time.perf_counter() < sample_deadline):
                _iterate(root, game.copy(), self.rollout, self.rng, self.c_explore, obs.player % 2, opp)
                n += 1
            total += n
            for c, ch in root.children.items():
                visits[c] = visits.get(c, 0) + ch.visits
        self.last_iterations = total
        return visits

    def _continue(self, n: int, deadline: float) -> bool:
        if self.iterations is not None:
            return n < self.iterations
        # check the clock only every few iterations
        return n % 8 != 0 or time.perf_counter() < deadline
