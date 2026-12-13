"""
Trump knowledge for the search:

1. A fast (bitmask) version of the rule-based trump heuristic (agent_rule_based_v2.trump_scores). Our partner is
   our own bot, so this is exactly how it decides on trump. Opponents probably decide similarly (strongest mode).
2. Declaration inference: which sampled hands are consistent with the trump announcement? The declarer most likely
   holds a hand for which the declared mode is the best one, and a player who pushed most likely holds a weak hand.
   Used by the Determinizer to reject unlikely samples.
3. Trump selection by simulation: deal the unknown cards many times, play every trump mode out with the greedy
   rollout policy, and pick the mode with the most points for our team (push is valued by letting the partner choose
   with its heuristic).
"""
import random
import time

from jass.game.const import OBE_ABE, PUSH, UNE_UFE

from agent_rule_based_v2 import NO_TRUMP_SCORE, OBE_ABE_SCORE, TRUMP_SCORE, UNE_UFE_SCORE, RuleBasedAgentV2
from mcts.fast_game import ALL_CARDS, FastGame, cards_of

PUSH_THRESHOLD = RuleBasedAgentV2.PUSH_THRESHOLD


def _score_table():
    """SCORE[mode][card]: contribution of a card to the hand score of a trump mode (same as trump_scores)."""
    table = []
    for mode in range(6):
        row = []
        for card in range(36):
            color, offset = card // 9, card % 9
            if mode == OBE_ABE:
                row.append(int(OBE_ABE_SCORE[offset]))
            elif mode == UNE_UFE:
                row.append(int(UNE_UFE_SCORE[offset]))
            elif color == mode:
                row.append(int(TRUMP_SCORE[offset]))
            else:
                row.append(int(NO_TRUMP_SCORE[offset]))
        table.append(row)
    return table


SCORE = _score_table()


def mode_scores(hand: int):
    cards = cards_of(hand)
    return [sum(SCORE[m][c] for c in cards) for m in range(6)]


def heuristic_choice(hand: int, may_push: bool) -> int:
    """The trump the rule-based heuristic (and therefore our partner) chooses for a 9-card hand."""
    scores = mode_scores(hand)
    best = max(range(6), key=lambda m: scores[m])
    if may_push and scores[best] < PUSH_THRESHOLD:
        return PUSH
    return best


class DeclarationModel:
    """
    Probability-like weights for the hidden starting hands, given how trump was declared in this round.
    `accept(start_hands)` is used for rejection sampling: a hand that contradicts the announcement is kept only with
    a small probability (the opponents' decision rule is unknown, so this is soft; for the partner, who uses our
    heuristic, it is much stronger).
    """
    PARTNER_MISMATCH = 0.05
    OPPONENT_MISMATCH = 0.3

    def __init__(self, me: int, dealer: int, forehand: int, declarer: int, trump: int, partner_uses_heuristic: bool):
        self.me = me
        self.trump = trump
        self.forehand_player = (dealer - 1) % 4  # next_player[dealer]
        self.pushed = forehand == 0
        self.declarer = declarer
        self.pusher = self.forehand_player if self.pushed else -1
        self.partner = (me + 2) % 4
        self.partner_mismatch = self.PARTNER_MISMATCH if partner_uses_heuristic else self.OPPONENT_MISMATCH

    def _mismatch_weight(self, player: int) -> float:
        return self.partner_mismatch if player == self.partner else self.OPPONENT_MISMATCH

    def weight(self, start_hands) -> float:
        w = 1.0
        if self.declarer >= 0 and self.declarer != self.me:
            scores = mode_scores(start_hands[self.declarer])
            best = max(range(6), key=lambda m: scores[m])
            if best != self.trump:
                w *= self._mismatch_weight(self.declarer)
            elif not self.pushed and scores[best] < PUSH_THRESHOLD:
                # declared directly as forehand: the hand was strong enough not to push
                w *= self._mismatch_weight(self.declarer)
        if self.pusher >= 0 and self.pusher != self.me:
            if max(mode_scores(start_hands[self.pusher])) >= PUSH_THRESHOLD:
                w *= self._mismatch_weight(self.pusher)
        return w

    def accept(self, start_hands, rng: random.Random) -> bool:
        w = self.weight(start_hands)
        return w >= 1.0 or rng.random() < w


def select_trump_by_simulation(hand: int, me: int, dealer: int, may_push: bool, rng: random.Random, rollout,
                               seconds: float = 1.0, max_samples: int = 400, partner_pushed: bool = False) -> int:
    """
    Evaluate every trump mode by playing out sampled deals with the greedy rollout policy (common random deals for
    all modes). Push is valued with the partner's heuristic choice on its sampled hand. If the partner pushed to us,
    its sampled hand must be one our heuristic would push (rejection sampling, a few tries).
    """
    forehand = (dealer - 1) % 4
    team = me % 2
    partner = (me + 2) % 4
    others = [p for p in range(4) if p != me]
    unknown = cards_of(ALL_CARDS & ~hand)
    totals = [0.0] * 6
    push_total = 0.0
    n = 0
    rejected = 0
    deadline = time.perf_counter() + seconds
    while n < max_samples and (n < 30 or time.perf_counter() < deadline):
        rng.shuffle(unknown)
        hands = [0, 0, 0, 0]
        hands[me] = hand
        for i, p in enumerate(others):
            for c in unknown[i * 9:(i + 1) * 9]:
                hands[p] |= 1 << c
        if partner_pushed and rejected < 20 * max_samples and max(mode_scores(hands[partner])) >= PUSH_THRESHOLD:
            rejected += 1  # our partner would not have pushed with this hand
            continue
        values = []
        for mode in range(6):
            game = FastGame(hands[:], mode, forehand, [], forehand, 0, [0, 0])
            while not game.is_done():
                game.play(rollout(game, cards_of(game.valid()), rng))
            values.append(game.points[team])
            totals[mode] += game.points[team]
        if may_push:
            push_total += values[heuristic_choice(hands[partner], may_push=False)]
        n += 1
    best = max(range(6), key=lambda m: totals[m])
    if may_push and push_total > totals[best]:
        return PUSH
    return best
