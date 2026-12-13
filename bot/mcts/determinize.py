"""
Determinization: sample complete hands for the other three players that are consistent with an observation.
"""
import random

from jass.game.game_observation import GameObservation

from extension.rule_schieber_extension import unseen_cards, void_colors
from mcts.fast_game import COLOR, FastGame, mask_from_one_hot, mask_of

MAX_TRIES = 30


class Determinizer:
    """
    Precomputes everything that does not change between samples for one observation, then draws samples quickly.
    Constraints used: number of cards each player still holds, and colors a player is known to be void in
    (from void_colors, which already handles the trump/Buur exceptions).
    """

    def __init__(self, obs: GameObservation, rng: random.Random):
        self.rng = rng
        self.me = obs.player
        self.my_hand = mask_from_one_hot(obs.hand)
        self.unseen = [int(c) for c in range(36) if unseen_cards(obs)[c]]
        voids = void_colors(obs)

        # number of cards still to be played by each player
        played = [0, 0, 0, 0]
        for t in range(min(obs.nr_tricks + 1, 9)):
            first = obs.trick_first_player[t]
            for pos in range(4):
                if obs.tricks[t, pos] != -1:
                    played[(first - pos) % 4] += 1
        self.sizes = [9 - n for n in played]
        self.others = [p for p in range(4) if p != self.me]

        # players that may hold each unseen card, most constrained cards first
        self.eligible = {c: [p for p in self.others if not voids[p, COLOR[c]]] for c in self.unseen}
        self.order = sorted(self.unseen, key=lambda c: len(self.eligible[c]))

        # the fixed part of the game state
        self.trump = int(obs.trump)
        self.trick = [int(c) for c in obs.current_trick[:obs.nr_cards_in_trick]] if obs.nr_played_cards < 36 else []
        self.trick_first = int(obs.trick_first_player[obs.nr_tricks]) if obs.nr_played_cards < 36 else -1
        self.nr_played = int(obs.nr_played_cards)
        self.points = [int(obs.points[0]), int(obs.points[1])]

    def sample_hands(self):
        """List of 4 hand bitmasks: our real hand and a consistent random guess for the others."""
        for _ in range(MAX_TRIES):
            hands = self._try_sample(use_voids=True)
            if hands is not None:
                return hands
        return self._try_sample(use_voids=False)

    def _try_sample(self, use_voids: bool):
        rng = self.rng
        capacity = self.sizes[:]
        capacity[self.me] = 0
        hands = [0, 0, 0, 0]
        hands[self.me] = self.my_hand
        if use_voids:
            for card in self.order:
                players = [p for p in self.eligible[card] if capacity[p] > 0]
                if not players:
                    return None
                # weight by free slots so that players with many open slots get more cards
                total = sum(capacity[p] for p in players)
                pick = rng.randrange(total)
                for p in players:
                    pick -= capacity[p]
                    if pick < 0:
                        break
                hands[p] |= 1 << card
                capacity[p] -= 1
        else:
            cards = self.unseen[:]
            rng.shuffle(cards)
            i = 0
            for p in self.others:
                hands[p] |= mask_of(cards[i:i + capacity[p]])
                i += capacity[p]
        return hands

    def sample_game(self) -> FastGame:
        return FastGame(self.sample_hands(), self.trump, self.me, self.trick[:], self.trick_first, self.nr_played,
                        self.points[:])
