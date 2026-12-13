# Jass bot "Globi"

| Path | Bot |
|---|---|
| `/globi` | **tournament entry**: alias for the bot chosen in `player_service.py` (`FINAL_BOT`) |
| `/mcts` | Information Set MCTS (`mcts/agent_mcts.py`), 2 s per card |
| `/adaptive` | recognises the opponent type and adapts the MCTS opponent model (`agent_adaptive.py`); separate entry for own tests |
| `/rule_based_v2`, `/rule_based` | rule-based bots (baselines) |

URL to submit for the tournament: **`http://<elastic-ip>:8888/globi`**

## Local development
From this directory (`jass-kit-py/bot`):
- Tests: `python -m unittest` (includes a cross-check of the fast simulator against the reference rules)
- Serve locally: `flask --app player_service run --host=0.0.0.0 --port=8888`
- Compare bots on fixed duplicate deals: `python evaluate.py --deals 200 --pairs mcts:rule_based_v2`
  (results are appended with `--out results/<file>.md`, see `results/comparison.md`)
- Opponent recognition check: `python calibrate_profiler.py`

## Deploy the bot (first time)
Connect from PowerShell:
1. `ssh -i path\to\key.pem ubuntu@<elastic-ip>`
2. `cd jass-kit-py && git pull origin`
3. `cd bot`
4. `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
5. `sudo cp deploy/jass-bot.service /etc/systemd/system/`
6. `sudo systemctl daemon-reload && sudo systemctl enable --now jass-bot`

## Update an existing deployment
1. `ssh -i path\to\key.pem ubuntu@<elastic-ip>`
2. `cd jass-kit-py && git pull origin && cd bot`
3. `.venv/bin/pip install -r requirements.txt` (only needed if `requirements.txt` changed)
4. `sudo cp deploy/jass-bot.service /etc/systemd/system/ && sudo systemctl daemon-reload` (the unit file changed
   with the MCTS bot: one worker with 8 threads and `JASS_MCTS_SECONDS`)
5. `sudo systemctl restart jass-bot`
6. `systemctl status jass-bot` should say `active (running)`; logs: `journalctl -u jass-bot -f`

The time budget per card is `Environment=JASS_MCTS_SECONDS=2.0` in the unit file. The server allows 10 s per move;
keep the budget well below that (several games may be played in parallel on one vCPU). Change it in
`/etc/systemd/system/jass-bot.service`, then `sudo systemctl daemon-reload && sudo systemctl restart jass-bot`.

## Check that it works
1. Reachability: from your laptop, `curl http://<elastic-ip>:8888/globi` should return `Player globi here`
   (also try `/mcts` and `/adaptive`).
2. Answer time: send a card request and check that it answers in about 2 s with a legal card (`D7` or `D6`):
   ```
   curl -s -w "\n%{time_total} s\n" -H "Content-Type: application/json" -X POST http://<elastic-ip>:8888/globi/action_play_card -d '{"version": "V0.2", "dealer": 1, "currentPlayer": 1, "playerView": 1, "trump": 4, "forehand": 0, "tricks": [{"cards": ["SQ", "S9", "S10", "SJ"], "points": 15, "win": 0, "first": 0}, {"cards": ["DQ", "DA", "D8"], "first": 0}], "jassTyp": "SCHIEBER_1000", "player": [{"hand": []}, {"hand": ["D7", "D6", "HA", "HK", "H9", "H7", "H6", "C8"]}, {"hand": []}, {"hand": []}]}'
   ```
   (In PowerShell use `curl.exe` and escape the inner quotes, or run it from the ssh session against `localhost`.)
3. Test tournament: register `http://<elastic-ip>:8888/globi` on http://jass.dl4g.labservices.ch and run a test game
   against the provided bots. Watch `journalctl -u jass-bot -f`: there must be no `Error in action_...` lines, and
   each request should take about 2 s.
4. Adaptive bot: register `http://<elastic-ip>:8888/adaptive` as a second bot on the jass server and play it against
   other bots. While or after it plays, `curl http://<elastic-ip>:8888/adaptive/profile` shows the detected opponent
   class (`random`, `rule_based`, `rule_based_v2` or `strong`), the MCTS opponent model in use and the statistics.
   Class changes are also logged (`journalctl -u jass-bot | grep "opponent class"`). The profile spans all games the
   adaptive bot plays (the server sends no game id), so test against one opponent at a time; restart the service to
   reset it.
5. Reboots: run `sudo reboot` on the server, wait a minute, and repeat check 1.
