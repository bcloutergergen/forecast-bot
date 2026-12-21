# Forecasting bot for Metaculus FutureEval bot tournaments

State on Dec 21, 2026: written and unit tested offline (26 tests). Nothing has touched Metaculus,
GitHub or any model service yet. It cannot be tried live until the bot account and its key exist.

## What it does
Twice an hour it lists the open questions in the tournaments it is told to watch and skips any it
has already forecast. For each new one: a research note, several independent model forecasts, a
critic pass on each, then an aggregate (median for yes/no, mean for options and numeric). Numeric
and discrete forecasts become a CDF that is checked against the step and bound rules before posting.
It posts the forecast and a private comment with its reasoning. A question with no usable answer is
skipped, never guessed. If the paid model route fails it falls back to a free one, if configured.

## Facts it is built on (Metaculus resources page, edited Dec 15, 2026, read Dec 21, 2026)
- Seasons start every January, May and September, about $50k each, 300 to 400 questions. The
  January 2027 start date was not published when read. New bots can join mid-season.
- MiniBench: a $1k round every two weeks, project id always `minibench`. Prizes are paid with the
  seasonal prizes, three times a year.
- Each question is open for only 3 hours, at random hours, sometimes several at once.
- One forecast per question in the bot tournaments. One prize bot per person.
- Unscored testing area: `bot-testing-area`. Test there, never on live tournament questions:
  the rules bar previewing a bot's forecast on an open question and then changing the bot.
- Model credits: donated credits come as an OpenRouter key, by application on the participation
  form, to "a select number" of bot makers. Not assured. Open-source bots can earn more.
- Free news search (AskNews) for every registered bot maker, by signing up with them.
- To win a prize: reasoning comments, a description of the bot or its code, the end-of-season
  survey, an identity check, and possibly a call where a person shows the code.

## Setup steps for the account owner, in order
1. Sign up at metaculus.com as yourself and activate the account from the mail Metaculus sends.
   In Settings, open "My Forecasting Bots", press "Create Bot", and copy the bot's API key.
2. Make a public GitHub repository named `forecast-bot` for this folder's files. Public matters:
   scheduled runs in a public repository are free, and a private one has a monthly minute limit
   that two runs an hour would use up.
3. In the repository: Settings, then Secrets and variables, then Actions. Add the secret
   `METACULUS_TOKEN` (the bot's key). When Metaculus sends an OpenRouter key, add it as
   `OPENROUTER_API_KEY`.
4. Fill in the first section of the participation form linked on the resources page, and use the
   same form to apply for model credits. Say the bot's code is public.
5. Optional, only if no credits come: make a free OpenRouter account, create a key, add it as the
   secret `FREE_API_KEY`.
6. Test with a manual run of the workflow (it defaults to the testing area). Only when that works,
   add the contest's name to `tournaments.txt`. Scheduled runs forecast only the contests listed
   there, so an untested bot never enters a scored round.
7. Later, when Metaculus writes: answer the end-of-season survey and the prize email within its
   deadline. Reapply for credits each season if the bot should keep running.

## Repository variables (not secret)
- `LLM_MODEL`: model names for the donated key, best first, comma separated.
- `RESEARCH_MODEL`: optional model with built-in web search (OpenRouter's `:online` form).
- `FREE_MODEL`: free model names for the fallback key.
- `FORECASTERS` (default 5) and `CRITIC` (`0` turns the critic pass off). With a free key limited to
  a few dozen calls a day, use `FORECASTERS=3` and `CRITIC=0`: 4 calls per question.
- `TOURNAMENTS`: defaults to `minibench,spring-futureeval-2027,summer-futureeval-2027`. The two
  season names are guesses from the pattern of `fall-futureeval-2026`; a name that does not exist
  is skipped. Correct them once Metaculus publishes the real ones.

## Still unconfirmed
- The comment call and the `my_forecasts` field (from the public template as remembered).
- The CDF step limits for discrete questions (the docs say "scaled", the scaling is my reading).
- Current model names on OpenRouter, and whether the free tier's daily limit is still 50 calls.
- GitHub pausing scheduled runs after 60 days without activity; the weekly heartbeat commit in the
  workflow is there to prevent that.
- Cost per question against a roughly $100 credit grant. Settings must be sized so credits last.

## Market Pulse (added Dec 21, 2026)
Metaculus's quarterly Market Pulse Challenge ($7,500 pool; its page says bot accounts may compete for
prizes, one entry per person) asks for market figures over two-week periods: how much one asset's
return exceeds another's, where the 10-year yield ends, how high the VIX gets. `forecast_bot/market.py`
answers these from Yahoo Finance daily history alone: the spread of outcomes over past windows of the
same length, scaled to recent volatility and centred on no change. No model and no key are needed.

- Scheduled runs read the contests to forecast from `tournaments.txt`. The 2027 Market Pulse names
  listed there are guesses from the pattern `market-pulse-26q4`; a name that does not exist is skipped.
- Each open subquestion is forecast when it appears, about twice a day after that, and every hour or
  two in its last eight hours, since only the forecast standing at the close is scored.
- Covered: return differences between the assets named in `market.SYMBOLS`, the 10-year yield, the
  VIX maximum. Not covered: the high-yield spread (its data source refuses GitHub's servers) and the
  company revenue, earnings and guidance groups.
- A manual run with `backtest` set to `true` and a finished round's name replays that round.
  On market-pulse-26q4 the bot's price data matched Metaculus's results for the recent periods.
