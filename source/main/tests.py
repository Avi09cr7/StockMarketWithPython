import calendar
import json
import math
from datetime import datetime, timedelta
from unittest.mock import patch

from django.test import RequestFactory, SimpleTestCase

from .market_data import (
    MarketDataError,
    _build_dashboard,
    _chart_url,
    _parse_chart_response,
    _rank_sector_snapshots,
    build_model_scenario,
)
from .views import export_market_data, market_data_api


def synthetic_rows(count=300):
    rows = []
    start = datetime(2023, 1, 1)
    for index in range(count):
        close = 100 + index * 0.08 + math.sin(index / 9) * 3 + math.sin(index / 2) * 0.3
        open_price = close + math.sin(index * 1.3) * 0.2
        rows.append({
            'date_iso': (start + timedelta(days=index)).date().isoformat(),
            'date_display': (start + timedelta(days=index)).strftime('%b %d, %Y'),
            'open': open_price,
            'high': max(open_price, close) + 0.6,
            'low': min(open_price, close) - 0.6,
            'close': close,
            'volume': 100000 + (index * 7919 % 40000),
            'turnover': close * (100000 + (index * 7919 % 40000)) / 100000,
        })
    return rows


def yahoo_payload(rows):
    timestamps = [
        calendar.timegm(datetime.strptime(row['date_iso'], '%Y-%m-%d').timetuple())
        for row in rows
    ]
    return {
        'chart': {
            'error': None,
            'result': [{
                'meta': {
                    'symbol': 'TATASTEEL.NS',
                    'longName': 'Tata Steel Limited',
                    'fullExchangeName': 'NSE',
                    'currency': 'INR',
                    'gmtoffset': 0,
                    'timezone': 'UTC',
                    'regularMarketPrice': rows[-1]['close'],
                    'chartPreviousClose': rows[0]['close'],
                    'regularMarketTime': timestamps[-1],
                    'marketState': 'CLOSED',
                },
                'timestamp': timestamps,
                'indicators': {
                    'quote': [{
                        name: [row[name] for row in rows]
                        for name in ('open', 'high', 'low', 'close', 'volume')
                    }]
                },
            }],
        }
    }


class MarketDataTests(SimpleTestCase):
    def setUp(self):
        self.request_factory = RequestFactory()

    def test_yahoo_history_is_parsed_and_validated(self):
        rows = synthetic_rows()

        snapshot = _parse_chart_response(yahoo_payload(rows))

        self.assertEqual(snapshot['symbol'], 'TATASTEEL.NS')
        self.assertEqual(len(snapshot['rows']), len(rows))
        self.assertEqual(snapshot['rows'][0]['date_iso'], rows[0]['date_iso'])
        self.assertEqual(snapshot['rows'][-1]['volume'], rows[-1]['volume'])
        self.assertEqual(snapshot['market_state'], 'CLOSED')
        self.assertAlmostEqual(
            snapshot['change_percent'],
            (rows[-1]['close'] / rows[-2]['close'] - 1) * 100,
        )

    def test_yahoo_chart_url_contains_encoded_symbol_and_range(self):
        self.assertEqual(
            _chart_url('TATASTEEL.NS'),
            'https://query1.finance.yahoo.com/v8/finance/chart/TATASTEEL.NS?range=2y&interval=1d',
        )
        self.assertIn('%20', _chart_url('BRK B'))

    def test_incomplete_yahoo_response_returns_clear_error(self):
        with self.assertRaisesRegex(MarketDataError, 'incomplete market-data response'):
            _parse_chart_response({'chart': {'result': [{
                'meta': {},
                'timestamp': [1],
                'indicators': {'quote': [{}]},
            }]}})

    def test_model_returns_scenario_and_chronological_holdout_metrics(self):
        rows = synthetic_rows()

        scenario = build_model_scenario(rows, rows[-1]['close'])

        self.assertEqual(scenario['horizon_sessions'], 5)
        self.assertGreaterEqual(scenario['backtest_directional_accuracy'], 0)
        self.assertGreater(scenario['backtest_samples'], 10)
        self.assertGreater(scenario['training_samples'], 50)
        self.assertAlmostEqual(
            scenario['sell_scenario'],
            rows[-1]['close'] * (1 + scenario['projected_return_percent'] / 100),
        )

    def test_sector_ranking_uses_aggregate_market_cap_and_keeps_five_stocks(self):
        snapshots = []
        market_caps = {
            'Financial Services': [100, 90, 80, 70, 60, 50],
            'Technology': [200, 150, 100, 50, 40],
            'Healthcare': [100, 100, 100, 100, 100],
            'Energy': [90, 90, 90, 90, 90],
            'Industrials': [80, 80, 80, 80, 80],
            'Real Estate': [1, 2, 3, 4, 5],
        }
        for sector_name, caps in market_caps.items():
            quotes = [{
                'symbol': '{}{}.NS'.format(sector_name[:3].upper(), index),
                'longName': '{} Company {}'.format(sector_name, index),
                'marketCap': cap * 10000000,
                'regularMarketPrice': 100 + index,
                'regularMarketChangePercent': 0.5,
            } for index, cap in enumerate(caps)]
            snapshots.append({
                'name': sector_name,
                'total': len(quotes),
                'quotes': quotes,
            })

        rankings = _rank_sector_snapshots(snapshots)

        self.assertEqual(len(rankings), 5)
        self.assertEqual(rankings[0]['name'], 'Technology')
        self.assertEqual(rankings[0]['market_cap_crore'], 540)
        self.assertEqual(len(rankings[0]['stocks']), 5)
        self.assertEqual(rankings[0]['stocks'][0]['market_cap_crore'], 200)
        self.assertNotIn('Real Estate', [sector['name'] for sector in rankings])

    def test_live_api_returns_dashboard_without_export_history(self):
        dashboard = {
            'price': 100,
            'chart_rows': [],
            'market_rows': [],
            'export_rows': [{'date_iso': '2024-01-01'}],
        }
        with patch('main.views._dashboard_or_error', return_value=dashboard) as get_dashboard:
            response = market_data_api(
                self.request_factory.get('/market-data/api/?symbol=TATASTEEL.NS')
            )

        self.assertEqual(response.status_code, 200)
        data = json.loads(response.content.decode('utf-8'))
        self.assertNotIn('export_rows', data)
        self.assertNotIn('sectors', data)
        get_dashboard.assert_called_once_with('TATASTEEL.NS')
        self.assertEqual(response['Cache-Control'], 'no-store')

    def test_api_rejects_non_nse_symbols(self):
        response = market_data_api(
            self.request_factory.get('/market-data/api/?symbol=../../invalid')
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(
            'valid NSE-listed',
            json.loads(response.content.decode('utf-8'))['error'],
        )

    def test_live_api_reports_provider_failure(self):
        with patch(
                'main.views._dashboard_or_error',
                side_effect=MarketDataError('Yahoo Finance is unavailable.'),
        ):
            response = market_data_api(self.request_factory.get('/market-data/api/'))

        self.assertEqual(response.status_code, 503)
        self.assertIn(
            'Yahoo Finance is unavailable.',
            json.loads(response.content.decode('utf-8'))['error'],
        )

    def test_export_contains_live_ohlcv_columns_and_rows(self):
        dashboard = {
            'export_rows': [{
                'date_iso': '2024-01-01',
                'open': 10,
                'high': 12,
                'low': 9,
                'close': 11,
                'volume': 100,
                'turnover': 0.011,
            }]
        }
        with patch('main.views._dashboard_or_error', return_value=dashboard):
            response = export_market_data(self.request_factory.get('/market-data/export/'))

        content = response.content.decode('utf-8')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Date,Open,High,Low,Close,Volume,Estimated Turnover (Lacs)', content)
        self.assertIn('2024-01-01,10,12,9,11,100,0.01', content)

    def test_homepage_contains_only_five_stock_links_for_each_sector(self):
        sectors = []
        for sector_rank in range(1, 6):
            sectors.append({
                'rank': sector_rank,
                'name': 'Sector {}'.format(sector_rank),
                'market_cap_crore': 1000,
                'market_cap_coverage': '5/5',
                'stock_count': 5,
                'stocks': [{
                    'symbol': 'TEST{}{}.NS'.format(sector_rank, stock_rank),
                    'company_name': 'Test Company {}'.format(stock_rank),
                    'price': 100,
                    'change_percent': 0.5,
                    'change_positive': True,
                    'market_cap_crore': 100,
                } for stock_rank in range(5)],
            })
        with patch(
                'main.views._sector_rankings_or_error',
                return_value=({'sectors': sectors, 'updated_at': 'Today'}, None),
        ):
            response = self.client.get('/')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content.count(b'class="sector-stock-link"'), 25)
        self.assertNotIn(b'Historical performance', response.content)
        self.assertNotIn(b'Recent trading activity', response.content)

    def test_stock_detail_shows_model_buy_and_sell_timing(self):
        rows = synthetic_rows()
        dashboard = _build_dashboard({
            'symbol': 'TATASTEEL.NS',
            'company_name': 'Tata Steel Limited',
            'exchange': 'NSE',
            'currency': 'INR',
            'price': rows[-1]['close'],
            'change_percent': 0.5,
            'as_of': 'Nov 27, 2026 03:29 PM IST',
            'market_state': 'CLOSED',
            'rows': rows,
        })
        with patch('main.views._dashboard_or_error', return_value=dashboard):
            response = self.client.get('/stocks/TATASTEEL.NS/')

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Buy timing')
        self.assertContains(response, 'Sell timing')
        self.assertContains(response, 'Model horizon: next 5 sessions')
        self.assertContains(response, '?symbol=TATASTEEL.NS')
        self.assertContains(response, 'Modelled sell-at scenario')
