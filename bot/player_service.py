"""
Serves the bot over HTTP for the Jass server. Requires Python 3.12 or later. Run from this directory with:

    pip install -r requirements.txt
    flask --app player_service run --host=0.0.0.0 --port=8888

In production (Linux only), deploy/jass-bot.service runs it with gunicorn instead:

    gunicorn 'player_service:create_app()' --bind 0.0.0.0:8888 --workers 2 --timeout 30 --access-logfile -

The tournament bot URL is http://<public-host>:8888/final
The MCTS time budget per card is set with the environment variable JASS_MCTS_SECONDS (default 2.0).
"""
import logging

from jass.service.player_service_app import PlayerServiceApp

from agent_rule_based import RuleBasedAgent
from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.agent_mcts import MCTSAgent


def create_app():
    logging.basicConfig(level=logging.INFO)
    app = PlayerServiceApp('player_service')
    app.add_player('rule_based', RuleBasedAgent())
    app.add_player('rule_based_v2', RuleBasedAgentV2())
    mcts = MCTSAgent()
    app.add_player('mcts', mcts)
    # stable name for the tournament: always points to the best bot
    app.add_player('final', mcts)
    return app
