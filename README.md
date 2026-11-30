# Regime framework

Three-state allocation alerts (Aggressive / Moderate / Bear). Scans 3x/day on GitHub Actions,
alerts on Telegram, and publishes a dashboard from `docs/`.

## Go live (about 15 minutes)
1. **Telegram bot:** message @BotFather, send `/newbot`, copy the token. Send any message to your new bot,
   then open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy `"chat":{"id":...}`.
2. **GitHub repo:** create a new repo, then from this folder run:
   `git init && git add . && git commit -m init && git branch -M main`
   `git remote add origin https://github.com/<you>/<repo>.git && git push -u origin main`
3. **Secrets:** repo Settings > Secrets and variables > Actions > add `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID`.
4. **Pages:** Settings > Pages > Deploy from branch `main`, folder `/docs`. (Private repos need a paid plan.)
5. **First run:** Actions tab > regime-scan > Run workflow. You should get a Telegram test message, and a
   `docs/regime_export.json` commit should appear. Your dashboard is at `https://<you>.github.io/<repo>/`.

The first scan records the current state silently. Alerts fire on later state changes.

## Local use
`pip install -r requirements.txt`, then `python regime_framework.py --backtest` (see results before trusting it),
`--export` (writes the dashboard JSON), `--test-alert`, `--scan`.

Engineering tool, not investment advice. Backtests are not live results.
