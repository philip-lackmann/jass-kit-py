"""
Lightweight Schieber simulator for MCTS rollouts.

The numpy-based jass.game.GameSim is far too slow to run thousands of playouts per move on a small server, so this
module re-implements the card-play phase with plain Python ints:
- a hand (or any set of cards) is a 36-bit int, bit i set = card i held (same card ids as jass.game.const)
- a trick is a short Python list of card ids in play order

The rules mirror jass.game.rule_schieber.RuleSchieber exactly (including how it determines the "lowest trump played"
for the no-undertrumping rule), so that the simulation agrees with the reference implementation used by the server.
This is checked against RuleSchieber in test_bot.py.
"""
from jass.game.const import OBE_ABE, UNE_UFE, J_offset, card_values, color_of_card, higher_trump, lower_trump

NR_CARDS = 36
ALL_CARDS = (1 << NR_CARDS) - 1

# bitmask of each color
COLOR_MASK = [sum(1 << c for c in range(color * 9, color * 9 + 9)) for color in range(4)]
# color of each card
COLOR = [int(color_of_card[c]) for c in range(NR_CARDS)]
# points of each card under each trump mode: VALUE[trump][card]
VALUE = [[int(card_values[t, c]) for c in range(NR_CARDS)] for t in range(6)]
# bitmask of the trumps that are higher than the given trump card (higher_trump[card, :])
HIGHER_TRUMP_MASK = [sum(1 << c for c in range(NR_CARDS) if higher_trump[card, c]) for card in range(NR_CARDS)]
# bitmask of the trumps that are lower than (or equal to) the given trump card
LOWER_TRUMP_MASK = [sum(1 << c for c in range(NR_CARDS) if lower_trump[card, c]) for card in range(NR_CARDS)]
# bit of the Buur (Jack) of each trump color
BUUR_BIT = [1 << (color * 9 + J_offset) for color in range(4)]


def _trump_rank(card: int) -> int:
    """Strength of a trump card within its color, 0 (Six) .. 8 (Jack)."""
    return int(lower_trump[card, :].sum()) - 1


def _build_rank():
    """
    RANK[trump][card]: strength of a card within its own color under the trump mode, higher is stronger.
    Trump cards get +100, so that comparing (same color or trump) cards by RANK gives the trick winner.
    """
    rank = []
    for trump in range(6):
        row = []
        for card in range(NR_CARDS):
            offset = card % 9  # 0 = Ace .. 8 = Six
            if trump == UNE_UFE:
                row.append(offset)
            elif trump == OBE_ABE or COLOR[card] != trump:
                row.append(8 - offset)
            else:
                row.append(100 + _trump_rank(card))
        rank.append(row)
    return rank


RANK = _build_rank()


def cards_of(mask: int):
    """List of the card ids in a bitmask, in ascending order."""
    cards = []
    while mask:
        low = mask & -mask
        cards.append(low.bit_length() - 1)
        mask ^= low
    return cards


def mask_of(cards) -> int:
    mask = 0
    for c in cards:
        mask |= 1 << int(c)
    return mask


def mask_from_one_hot(one_hot) -> int:
    mask = 0
    for c in range(NR_CARDS):
        if one_hot[c]:
            mask |= 1 << c
    return mask


def valid_cards(hand: int, trick: list, trump: int) -> int:
    """
    Bitmask of the cards in `hand` that may be played onto `trick` (the cards played so far in the current trick).
    Same logic as RuleSchieber.get_valid_cards.
    """
    if not trick:
        return hand
    lead = COLOR[trick[0]]
    of_lead = hand & COLOR_MASK[lead]

    if trump >= OBE_ABE:
        return of_lead if of_lead else hand

    trumps = hand & COLOR_MASK[trump]
    if lead == trump:
        if not trumps or trumps == BUUR_BIT[trump]:
            return hand  # no trump, or only the Buur which does not have to be played
        return trumps

    # the reference implementation takes the trump card with the higher card id as "lowest trump played"
    lowest = -1
    n = len(trick)
    if n > 1 and COLOR[trick[1]] == trump:
        lowest = trick[1]
    if n == 3 and COLOR[trick[2]] == trump and trick[2] > lowest:
        lowest = trick[2]

    if lowest < 0:
        return (of_lead | trumps) if of_lead else hand
    if trumps == hand:
        return hand
    if of_lead:
        return of_lead | (trumps & HIGHER_TRUMP_MASK[lowest])
    return hand & ~(trumps & LOWER_TRUMP_MASK[lowest])


def trick_winner_pos(trick: list, trump: int) -> int:
    """Position (0..len-1) of the card currently winning the (possibly incomplete) trick."""
    rank = RANK[trump]
    lead = COLOR[trick[0]]
    best_pos = 0
    best = rank[trick[0]]
    for pos in range(1, len(trick)):
        card = trick[pos]
        color = COLOR[card]
        if color == lead or (trump < OBE_ABE and color == trump):
            r = rank[card]
            if r > best:
                best = r
                best_pos = pos
    return best_pos


def trick_points(trick: list, trump: int) -> int:
    value = VALUE[trump]
    return value[trick[0]] + value[trick[1]] + value[trick[2]] + value[trick[3]]


class FastGame:
    """
    Card-play state of one round with known hands (a determinization). Players are 0..3, the next player is
    (player - 1) % 4 as in jass-kit (next_player = [3, 0, 1, 2]). Team of a player is player % 2.
    """
    __slots__ = ('hands', 'trump', 'player', 'trick', 'trick_first', 'nr_played', 'points')

    def __init__(self, hands, trump, player, trick, trick_first, nr_played, points):
        self.hands = hands              # list of 4 bitmasks
        self.trump = trump
        self.player = player            # player to move
        self.trick = trick              # cards of the current trick
        self.trick_first = trick_first  # player who led the current trick
        self.nr_played = nr_played      # cards played in the round so far (0..36)
        self.points = points            # [team 0, team 1]

    def copy(self) -> 'FastGame':
        return FastGame(self.hands[:], self.trump, self.player, self.trick[:], self.trick_first, self.nr_played,
                        self.points[:])

    def is_done(self) -> bool:
        return self.nr_played == NR_CARDS

    def valid(self) -> int:
        return valid_cards(self.hands[self.player], self.trick, self.trump)

    def play(self, card: int) -> None:
        self.hands[self.player] &= ~(1 << card)
        self.trick.append(card)
        self.nr_played += 1
        if len(self.trick) == 4:
            winner = (self.trick_first - trick_winner_pos(self.trick, self.trump)) % 4
            points = trick_points(self.trick, self.trump)
            if self.nr_played == NR_CARDS:
                points += 5
            self.points[winner % 2] += points
            self.trick = []
            self.trick_first = winner
            self.player = winner
        else:
            self.player = (self.player - 1) % 4
