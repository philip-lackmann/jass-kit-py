"""
Serves the bots over HTTP for the Jass server. Requires Python 3.12 or later. Run from this directory with:

    pip install -r requirements.txt
    flask --app player_service run --host=0.0.0.0 --port=8888

In production (Linux only), deploy/jass-bot.service runs it with gunicorn instead. Use a single worker process (the
adaptive bot keeps its opponent profile in memory) with several threads (each request answers within its time budget):

    gunicorn 'player_service:create_app()' --bind 0.0.0.0:8888 --workers 1 --threads 8 --timeout 30 --access-logfile -

The tournament bot URL is http://<public-host>:8888/globi
The MCTS time budget per card is set with the environment variable JASS_MCTS_SECONDS (default 2.0).
"""
import logging
from http import HTTPStatus

from flask import jsonify, request
from jass.game.game_observation import GameObservation
from jass.service.player_service_app import PlayerServiceApp

from agent_adaptive import AdaptiveAgent
from agent_rule_based import RuleBasedAgent
from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.agent_mcts import MCTSAgent

# which bot the tournament plays: 'mcts' or 'adaptive' (decided by the evaluation, see FACTSHEET.md)
FINAL_BOT = 'mcts'


def create_app():
    logging.basicConfig(level=logging.INFO)
    app = PlayerServiceApp('player_service')
    app.add_player('rule_based', RuleBasedAgent())
    app.add_player('rule_based_v2', RuleBasedAgentV2())
    app.add_player('mcts', MCTSAgent())
    app.add_player('adaptive', AdaptiveAgent())
    # stable name for the tournament: always points to the best bot
    app.add_player('globi', app.get_player_for_name(FINAL_BOT))
    _forward_game_info(app)
    _add_profile_route(app)
    return app


def _add_profile_route(app: PlayerServiceApp):
    """
    GET /<player>/profile: for bots with an opponent profiler (adaptive), show the detected opponent class, the
    strategy in use and the profile statistics. Read-only, for testing on the jass server.
    """
    @app.route('/<string:player_name>/profile', methods=['GET'])
    def profile(player_name: str):
        player = app.get_player_for_name(player_name)
        if player is None or not hasattr(player, 'profile'):
            return jsonify(error='player has no opponent profile'), HTTPStatus.NOT_FOUND
        return jsonify(player.profile()), HTTPStatus.OK


def _forward_game_info(app: PlayerServiceApp):
    """
    The library's /game_info route discards the data. Replace its view so that agents with a game_info(obs) method
    (the adaptive bot uses it to profile the opponents) receive the finished game. Always answers 200.
    """
    endpoint = next(e for e in app.view_functions if e.endswith('.game_info'))

    def game_info(player_name: str):
        player = app.get_player_for_name(player_name)
        if player is None:
            return jsonify(error='player not found'), HTTPStatus.BAD_REQUEST
        try:
            if hasattr(player, 'game_info'):
                player.game_info(GameObservation.from_json(request.get_json()))
        except Exception:
            logging.exception('Error in game_info')
        return jsonify(''), HTTPStatus.OK

    app.view_functions[endpoint] = game_info
