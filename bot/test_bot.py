"""
Run from this directory with: python -m unittest
"""
import unittest

import numpy as np
from jass.agents.agent_random_schieber import AgentRandomSchieber
from jass.arena.arena import Arena
from jass.game.const import CLUBS, OBE_ABE, PUSH, UNE_UFE, card_ids
from jass.game.game_observation import GameObservation

from player_service import create_app
from agent_rule_based_v2 import RuleBasedAgentV2 as RuleBasedAgent
from jass.game.const import next_player
from jass.game.rule_schieber import RuleSchieber
from mcts.agent_mcts import MCTSAgent
from agent_adaptive import AdaptiveAgent, RULE_V2
from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.fast_game import FastGame, cards_of, mask_from_one_hot

# example messages from the interface definition (JassInterfaceV02.pdf)
TRUMP_REQUEST = {
    "version": "V0.2", "dealer": 0, "currentPlayer": 3, "playerView": 3, "forehand": -1, "trump": -1, "tricks": [],
    "jassTyp": "SCHIEBER_1000",
    "player": [{"hand": []}, {"hand": []}, {"hand": []},
               {"hand": ["D10", "HA", "HJ", "SQ", "S10", "S7", "S6", "CK", "C7"]}]}
TRUMP_REQUEST_AFTER_PUSH = {
    "version": "V0.2", "dealer": 0, "currentPlayer": 1, "playerView": 1, "forehand": 0, "trump": -1, "tricks": [],
    "jassTyp": "SCHIEBER_1000",
    "player": [{"hand": []}, {"hand": ["DJ", "D9", "H6", "SK", "CA", "CJ", "C9", "C8", "C6"]}, {"hand": []},
               {"hand": []}]}
CARD_REQUEST = {
    "version": "V0.2", "dealer": 1, "currentPlayer": 1, "playerView": 1, "trump": 4, "forehand": 0,
    "tricks": [{"cards": ["SQ", "S9", "S10", "SJ"], "points": 15, "win": 0, "first": 0},
               {"cards": ["DQ", "DA", "D8"], "first": 0}],
    "jassTyp": "SCHIEBER_1000",
    "player": [{"hand": []}, {"hand": ["D7", "D6", "HA", "HK", "H9", "H7", "H6", "C8"]}, {"hand": []}, {"hand": []}]}

# complete round (last example of the interface definition, finished with its last trick), as sent to /game_info
FINISHED_GAME = {
    "version": "V0.2", "dealer": 3, "currentPlayer": -1, "playerView": 1, "trump": 5, "forehand": 0,
    "tricks": [{"cards": ["CA", "CQ", "C10", "CJ"], "points": 15, "win": 0, "first": 2},
               {"cards": ["D7", "D9", "DA", "DQ"], "points": 3, "win": 0, "first": 0},
               {"cards": ["S8", "D10", "SQ", "SK"], "points": 25, "win": 0, "first": 0},
               {"cards": ["C9", "C7", "C8", "S9"], "points": 8, "win": 3, "first": 0},
               {"cards": ["HQ", "H8", "HJ", "HA"], "points": 13, "win": 2, "first": 3},
               {"cards": ["S10", "S6", "S7", "C6"], "points": 32, "win": 1, "first": 2},
               {"cards": ["DK", "D6", "HK", "SA"], "points": 19, "win": 0, "first": 1},
               {"cards": ["H6", "H10", "H9", "D8"], "points": 29, "win": 0, "first": 0},
               {"cards": ["DJ", "CK", "H7", "SJ"], "points": 13, "win": 0, "first": 0}],
    "jassTyp": "SCHIEBER_1000",
    "player": [{"hand": []}, {"hand": []}, {"hand": []}, {"hand": []}]}


def observation(hand, forehand):
    obs = GameObservation()
    obs.hand = np.zeros(36, np.int32)
    obs.hand[[card_ids[card] for card in hand]] = 1
    obs.forehand = forehand
    return obs


class TestRules(unittest.TestCase):
    def test_forehand_pushes_weak_hand(self):
        hand = ['D10', 'HA', 'HJ', 'SQ', 'S10', 'S7', 'S6', 'CK', 'C7']  # best score 54 < PUSH_THRESHOLD
        self.assertEqual(RuleBasedAgent().action_trump(observation(hand, forehand=-1)), PUSH)

    def test_forehand_selects_strong_trump_color(self):
        hand = ['DA', 'H7', 'S6', 'CA', 'CK', 'CQ', 'CJ', 'C9', 'C8']  # Buur and Nell of clubs
        self.assertEqual(RuleBasedAgent().action_trump(observation(hand, forehand=-1)), CLUBS)

    def test_forehand_selects_obe_abe_with_aces(self):
        hand = ['DA', 'DK', 'DQ', 'HA', 'HK', 'HQ', 'SA', 'SK', 'CA']
        self.assertEqual(RuleBasedAgent().action_trump(observation(hand, forehand=-1)), OBE_ABE)

    def test_forehand_selects_une_ufe_with_low_cards(self):
        hand = ['D6', 'D7', 'D8', 'H6', 'H7', 'S6', 'S8', 'C6', 'C7']
        self.assertEqual(RuleBasedAgent().action_trump(observation(hand, forehand=-1)), UNE_UFE)

    def test_partner_must_not_push(self):
        hand = ['D10', 'HA', 'HJ', 'SQ', 'S10', 'S7', 'S6', 'CK', 'C7']  # weak hand that forehand would push
        self.assertNotEqual(RuleBasedAgent().action_trump(observation(hand, forehand=0)), PUSH)

    def test_full_games_are_legal(self):
        # the arena raises on an illegal trump or card
        arena = Arena(nr_games_to_play=200, check_move_validity=True)
        bot, opponent = RuleBasedAgent(), AgentRandomSchieber()
        arena.set_players(bot, opponent, bot, opponent)
        arena.play_all_games()
        self.assertEqual(arena.nr_games_played, 200)


class TestFastGame(unittest.TestCase):
    def test_matches_reference_rules(self):
        # play random rounds with both simulators side by side and compare valid cards, winners and points
        rng = np.random.default_rng(1)
        rule = RuleSchieber()
        for _ in range(2000):
            deal = rng.permutation(36).reshape(4, 9)
            hands = np.zeros((4, 36), np.int32)
            for p in range(4):
                hands[p, deal[p]] = 1
            trump = int(rng.integers(6))
            first = int(rng.integers(4))
            game = FastGame([mask_from_one_hot(h) for h in hands], trump, first, [], first, 0, [0, 0])
            trick, player, points = [], first, [0, 0]
            for nr in range(36):
                ref_valid = rule.get_valid_cards(hands[player], np.array(trick + [-1] * (4 - len(trick))),
                                                 len(trick), trump)
                self.assertEqual(sorted(cards_of(game.valid())), list(np.flatnonzero(ref_valid)))
                card = int(rng.choice(np.flatnonzero(ref_valid)))
                hands[player, card] = 0
                trick.append(card)
                game.play(card)
                if len(trick) == 4:
                    winner = rule.calc_winner(np.array(trick), first, trump)
                    points[winner % 2] += rule.calc_points(np.array(trick), nr == 35, trump)
                    trick, first, player = [], winner, winner
                else:
                    player = next_player[player]
                self.assertEqual(game.player, player)
            self.assertEqual(game.points, points)


class TestMCTS(unittest.TestCase):
    def test_full_games_are_legal(self):
        for mode in ('ismcts', 'pimc'):
            arena = Arena(nr_games_to_play=10, check_move_validity=True, print_every_x_games=1000)
            bot, opponent = MCTSAgent(mode=mode, iterations=100), AgentRandomSchieber()
            arena.set_players(bot, opponent, bot, opponent)
            arena.play_all_games()
            self.assertEqual(arena.nr_games_played, 10)

    def test_service_answers_within_budget(self):
        import time
        client = create_app().test_client()
        start = time.perf_counter()
        response = client.post('/mcts/action_play_card', json=CARD_REQUEST)
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.get_json()['card'], ['D7', 'D6'])
        self.assertLess(time.perf_counter() - start, 5.0)


class TestAdaptive(unittest.TestCase):
    def test_recognises_rule_based_v2_and_plays_legally(self):
        from evaluate import deal, play_round
        bot, opponent = AdaptiveAgent(iterations=50, seed=1), RuleBasedAgentV2()
        for d in range(4):
            play_round([bot, opponent, bot, opponent], deal(1, d), d % 4)
        self.assertEqual(bot.detected, RULE_V2)


class TestService(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_player_is_reachable(self):
        self.assertEqual(self.client.get('/rule_based').status_code, 200)

    def test_trump_requests(self):
        response = self.client.post('/rule_based_v2/action_trump', json=TRUMP_REQUEST)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['trump'], PUSH)  # weak hand, see test_forehand_pushes_weak_hand

        response = self.client.post('/rule_based_v2/action_trump', json=TRUMP_REQUEST_AFTER_PUSH)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['trump'], CLUBS)

    def test_card_request_returns_legal_card(self):
        response = self.client.post('/rule_based/action_play_card', json=CARD_REQUEST)
        self.assertEqual(response.status_code, 200)
        # diamonds were led and D7 and D6 are the only diamonds in hand; under Obe-Abe both are worth 0
        self.assertIn(response.get_json()['card'], ['D7', 'D6'])

    def test_game_info_is_accepted(self):
        self.assertEqual(self.client.post('/rule_based/game_info', json=CARD_REQUEST).status_code, 200)
        self.assertEqual(self.client.post('/adaptive/game_info', json=FINISHED_GAME).status_code, 200)
        self.assertEqual(len(self.client.application.get_player_for_name('adaptive').profiler.decisions) > 0, True)

    def test_adaptive_profile(self):
        self.client.post('/adaptive/game_info', json=FINISHED_GAME)
        response = self.client.get('/adaptive/profile')
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.get_json()['stats']['n'], 0)
        self.assertEqual(self.client.get('/mcts/profile').status_code, 404)

    def test_globi_bot_answers(self):
        self.assertEqual(self.client.get('/globi').status_code, 200)
        response = self.client.post('/globi/action_play_card', json=CARD_REQUEST)
        self.assertIn(response.get_json()['card'], ['D7', 'D6'])


if __name__ == '__main__':
    unittest.main()
