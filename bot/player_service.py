"""
Serves the bots over HTTP for the Jass server. Requires Python 3.12 or later. Run from this directory with:

    pip install -r requirements.txt
    flask --app player_service run --host=0.0.0.0 --port=8888

In production (Linux only), deploy/jass-bot.service runs it with gunicorn instead. Threads let parallel requests
(several games at once) each answer within the MCTS time budget:

    gunicorn 'player_service:create_app()' --bind 0.0.0.0:8888 --workers 1 --threads 8 --timeout 30 --access-logfile -

The tournament bot URL is http://<public-host>:8888/globi
The MCTS time budget per card is set with the environment variable JASS_MCTS_SECONDS (default 2.0).
"""
import logging

from jass.service.player_service_app import PlayerServiceApp

from agent_rule_based import RuleBasedAgent
from agent_rule_based_v2 import RuleBasedAgentV2
from mcts.agent_mcts import MCTSAgent

# which registered bot the tournament plays (decided by the evaluation, see FACTSHEET.md)
FINAL_BOT = 'mcts_trump'


def create_app():
    logging.basicConfig(level=logging.INFO)
    app = PlayerServiceApp('player_service')
    app.add_player('rule_based', RuleBasedAgent())
    app.add_player('rule_based_v2', RuleBasedAgentV2())
    app.add_player('mcts', MCTSAgent())
    # ISMCTS + trump chosen by simulating sampled deals (+4.8 points per deal vs plain ISMCTS, results/trump_knowledge.md)
    app.add_player('mcts_trump', MCTSAgent(trump='simulation'))
    # stable name for the tournament: always points to the best bot
    app.add_player('globi', app.get_player_for_name(FINAL_BOT))
    return app
