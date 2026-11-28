# Northstar Market Intelligence

A Django-based market analytics prototype for exploring historical securities data. The dashboard turns the included NSE Tata Steel BSL sample into a compact analyst workspace with price and liquidity indicators, a responsive historical chart, source-health checks, searchable daily records, and CSV export.

## What it demonstrates

- A market overview built from validated OHLC, volume, and turnover records.
- Session return, sample-period price range, and average daily volume calculations.
- An interactive price-and-volume chart with 1-week, 1-month, 3-month, and full-sample views.
- A searchable daily market-data table and downloadable CSV export.
- Basic data-quality safeguards for schema, numeric values, duplicate dates, and price ranges.
- Existing Django account flows, including registration, sign-in, and profile management.

## Data notice

The bundled `NSE-TATASTLBSL.csv` file is a small historical sample from 2018–2019. The dashboard labels it as historical and not live. It is an example dataset for analysis and software demonstration, not investment advice or a trading signal.

The application currently reads the sample from `source/content/media/NSE-TATASTLBSL.csv`. Replace it with a CSV using the same column names and data types to explore another history. The `data/` directory also contains the original project datasets.

## Run locally

The project uses the dependency versions declared in `Pipfile` and expects a compatible Python environment.

```bash
pip install pipenv
pipenv install
pipenv shell
python source/manage.py migrate
python source/manage.py runserver
```

Open `http://127.0.0.1:8000/` to view the dashboard. Run the focused market-data tests with:

```bash
python source/manage.py test main
```

## Project layout

- `source/main/` — dashboard view, market-data validation, CSV export, and tests.
- `source/content/templates/main/` — dashboard and application templates.
- `source/content/assets/` — dashboard styling and browser-side chart interactions.
- `source/content/media/` — bundled historical sample data.

This is a prototype, not a production market-data platform. A production deployment would need an authenticated and monitored market-data provider, operational database, access controls, observability, and deployment settings appropriate to its environment.
