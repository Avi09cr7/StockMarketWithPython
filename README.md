# Northstar Market Intelligence

A Django market-analytics dashboard that combines Yahoo Finance daily history, current quote metadata, an auditable five-session model scenario, chronological backtesting, searchable trading records, and CSV export.

## Dashboard features

- Daily OHLCV history, market state, quote timestamp, session change, average volume, and two-year high/low context.
- Interactive price-and-volume chart with one-week, one-month, three-month, and full-history views.
- Searchable recent trading records, with a CSV download of the complete fetched history.
- Manual and periodic same-origin refresh; server-side responses are cached for 60 seconds.
- A dependency-free ridge-regression scenario based on lagged price returns, moving averages, volatility, and volume.
- Chronological holdout directional accuracy and mean absolute return error, with overlapping training/test target windows excluded.
- Default sector overview ranks Indian NSE listings in Yahoo Finance's 11 sector classifications by aggregate reported market capitalization, then shows the five largest stocks in each of the top five sectors.
- The homepage is a focused directory of those 25 stocks. Selecting a stock opens its own live detail page with history, buy-at and sell-at model references, signal-based entry timing, and a five-session exit horizon.

## Data and model limitations

The default symbol is `TATASTEEL.NS`. Set `MARKET_SYMBOL` in the environment to use a different Yahoo Finance symbol. The dashboard fetches two years of daily data from Yahoo Finance's unofficial chart endpoint and market-cap rankings from its unofficial screener endpoint. The 25-stock sector overview uses NSE-listed equities classified into Yahoo Finance's standard sectors; aggregate market caps include all returned listings with reported market caps. Per-symbol dashboard data is cached for 60 seconds and sector rankings/quotes for five minutes. This is not a paid or authenticated market-data feed. Quotes may be delayed, the endpoints can change, and the dashboard reports explicit errors rather than silently reverting to bundled historical data.

The model's projected five-session return is a statistical scenario, not a price guarantee. The displayed buy-at reference is the latest available quote; the modelled sell-at price applies the estimated return to that reference. The signal is thresholded against holdout error. These outputs are illustrative, non-personalized information—not investment advice or a recommendation to transact. Sector categories and market-cap coverage depend on Yahoo Finance's data and classifications. The application does not place trades.

The backtest is a single chronological holdout, not a complete investment strategy simulation. Its metrics do not account for transaction costs, slippage, dividends, survivorship bias, or regime changes and do not establish future performance. Validate the feed, model, and deployment controls before using the prototype for company decisions.

## Run locally

Install the dependencies declared in `Pipfile` in a compatible Python environment:

```bash
pip install pipenv
pipenv install
pipenv shell
python source/manage.py migrate
python source/manage.py runserver
```

Open `http://127.0.0.1:8000/`. Optional ticker configuration:

```bash
MARKET_SYMBOL=MSFT python source/manage.py runserver
```

Run the focused market-data tests and Django checks with:

```bash
python source/manage.py test main
python source/manage.py check
```

## Project layout

- `source/main/market_data.py` — Yahoo Finance client, schema validation, caching, and model/backtest.
- `source/main/views.py` — sector homepage, stock detail, JSON refresh endpoint, and CSV export.
- `source/main/tests.py` — offline provider, model, API, and export tests.
- `source/content/templates/main/` — sector homepage, stock detail, and application templates.
- `source/content/assets/` — dashboard styling and browser-side chart interactions.

This is a prototype, not a production market-data platform. Production use would require a supported market-data agreement, robust observability, security and access controls, model governance, and a broader walk-forward evaluation.
