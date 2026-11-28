import json
import math
import os
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from django.core.cache import cache


HORIZON_SESSIONS = 5
HISTORY_RANGE = '2y'
CACHE_SECONDS = 60
FEATURE_LOOKBACK = 50
MIN_TRAINING_SAMPLES = 50
YAHOO_CHART_URL = 'https://query1.finance.yahoo.com/v8/finance/chart/{}'


class MarketDataError(Exception):
    pass


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_chart_response(payload):
    if not isinstance(payload, dict):
        raise MarketDataError('Yahoo Finance returned an invalid market-data response.')
    chart = payload.get('chart')
    if not isinstance(chart, dict):
        raise MarketDataError('Yahoo Finance returned an invalid market-data response.')
    if chart.get('error'):
        raise MarketDataError('Yahoo Finance could not find this market symbol.')
    results = chart.get('result')
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        raise MarketDataError('Yahoo Finance returned no market history for this symbol.')

    result = results[0]
    metadata = result.get('meta')
    if not isinstance(metadata, dict):
        raise MarketDataError('Yahoo Finance returned incomplete market metadata.')
    timestamps = result.get('timestamp') or []
    indicators = result.get('indicators')
    if not isinstance(indicators, dict):
        raise MarketDataError('Yahoo Finance returned an incomplete market-data response.')
    quote_data = indicators.get('quote')
    quotes = quote_data[0] if isinstance(quote_data, list) and quote_data else None
    fields = ('open', 'high', 'low', 'close', 'volume')
    if (
            not isinstance(timestamps, list)
            or not timestamps
            or not isinstance(quotes, dict)
            or any(not isinstance(quotes.get(name), list) for name in fields)
    ):
        raise MarketDataError('Yahoo Finance returned an incomplete market-data response.')

    try:
        offset = int(metadata.get('gmtoffset', 0))
    except (TypeError, ValueError):
        offset = 0
    rows = []
    seen_dates = set()
    for index, timestamp in enumerate(timestamps):
        try:
            date = datetime.utcfromtimestamp(int(timestamp) + offset).date()
        except (OverflowError, TypeError, ValueError):
            continue

        values = {
            field: _finite_number(quotes[field][index])
            for field in fields
            if index < len(quotes[field])
        }
        if len(values) != len(fields) or any(value is None for value in values.values()):
            continue
        if (
                values['close'] <= 0
                or values['open'] <= 0
                or values['low'] <= 0
                or values['high'] < max(values['open'], values['close'])
                or values['low'] > min(values['open'], values['close'])
                or values['volume'] < 0
        ):
            continue
        if date in seen_dates:
            continue

        seen_dates.add(date)
        volume = int(values['volume'])
        rows.append({
            'date_iso': date.isoformat(),
            'date_display': date.strftime('%b %d, %Y'),
            'open': values['open'],
            'high': values['high'],
            'low': values['low'],
            'close': values['close'],
            'volume': volume,
            'turnover': values['close'] * volume / 100000,
        })

    rows.sort(key=lambda row: row['date_iso'])
    if len(rows) < FEATURE_LOOKBACK + HORIZON_SESSIONS + MIN_TRAINING_SAMPLES:
        raise MarketDataError('Not enough valid history is available to build and validate the model.')

    price = _finite_number(metadata.get('regularMarketPrice'))
    if price is None or price <= 0:
        price = rows[-1]['close']
    previous_close = rows[-2]['close']

    quote_timestamp = metadata.get('regularMarketTime') or timestamps[-1]
    try:
        quote_datetime = datetime.utcfromtimestamp(int(quote_timestamp) + offset)
    except (OverflowError, TypeError, ValueError):
        quote_datetime = datetime.strptime(rows[-1]['date_iso'], '%Y-%m-%d')
    timezone = metadata.get('timezone') or metadata.get('exchangeTimezoneName') or 'exchange time'
    as_of = '{} {}'.format(quote_datetime.strftime('%b %d, %Y %I:%M %p'), timezone)
    market_state = metadata.get('marketState') or 'UNKNOWN'

    return {
        'symbol': metadata.get('symbol') or '',
        'company_name': metadata.get('longName') or metadata.get('shortName') or metadata.get('symbol') or '',
        'exchange': metadata.get('fullExchangeName') or metadata.get('exchangeName') or 'Market',
        'currency': metadata.get('currency') or '',
        'price': price,
        'previous_close': previous_close,
        'change_percent': ((price - previous_close) / previous_close) * 100,
        'as_of': as_of,
        'market_state': market_state,
        'rows': rows,
    }


def _features(rows, index):
    closes = [row['close'] for row in rows]
    volumes = [row['volume'] for row in rows]

    def average(values):
        return sum(values) / len(values)

    daily_returns = [
        closes[position] / closes[position - 1] - 1
        for position in range(index - 19, index + 1)
    ]
    return_mean = average(daily_returns)
    volatility = math.sqrt(
        sum((value - return_mean) ** 2 for value in daily_returns) / len(daily_returns)
    )
    average_volume = average(volumes[index - 19:index + 1])
    volume_ratio = volumes[index] / average_volume - 1 if average_volume else 0

    return [
        closes[index] / closes[index - 1] - 1,
        closes[index] / closes[index - 5] - 1,
        closes[index] / closes[index - 20] - 1,
        closes[index] / average(closes[index - 19:index + 1]) - 1,
        closes[index] / average(closes[index - 49:index + 1]) - 1,
        volatility,
        volume_ratio,
    ]


def _solve_linear_system(matrix, vector):
    size = len(vector)
    values = [matrix[row][:] + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(values[row][column]))
        if abs(values[pivot][column]) < 1e-12:
            raise MarketDataError('The model could not solve this history reliably.')
        values[column], values[pivot] = values[pivot], values[column]

        scale = values[column][column]
        values[column] = [value / scale for value in values[column]]
        for row in range(size):
            if row == column:
                continue
            scale = values[row][column]
            values[row] = [
                values[row][item] - scale * values[column][item]
                for item in range(size + 1)
            ]
    return [values[row][-1] for row in range(size)]


def _fit_ridge(features, targets):
    feature_count = len(features[0])
    feature_means = [
        sum(row[column] for row in features) / len(features)
        for column in range(feature_count)
    ]
    feature_scales = []
    for column in range(feature_count):
        variance = sum(
            (row[column] - feature_means[column]) ** 2 for row in features
        ) / len(features)
        feature_scales.append(math.sqrt(variance) or 1)

    target_mean = sum(targets) / len(targets)
    target_variance = sum((value - target_mean) ** 2 for value in targets) / len(targets)
    target_scale = math.sqrt(target_variance) or 1
    normalized_x = [
        [
            (row[column] - feature_means[column]) / feature_scales[column]
            for column in range(feature_count)
        ]
        for row in features
    ]
    normalized_y = [(value - target_mean) / target_scale for value in targets]

    regularization = 10.0
    matrix = [
        [
            sum(row[left] * row[right] for row in normalized_x)
            + (regularization if left == right else 0)
            for right in range(feature_count)
        ]
        for left in range(feature_count)
    ]
    vector = [
        sum(row[column] * target for row, target in zip(normalized_x, normalized_y))
        for column in range(feature_count)
    ]
    return {
        'means': feature_means,
        'scales': feature_scales,
        'target_mean': target_mean,
        'target_scale': target_scale,
        'weights': _solve_linear_system(matrix, vector),
    }


def _predict(model, features):
    normalized = [
        (value - mean) / scale
        for value, mean, scale in zip(features, model['means'], model['scales'])
    ]
    prediction = model['target_mean'] + model['target_scale'] * sum(
        value * weight for value, weight in zip(normalized, model['weights'])
    )
    if not math.isfinite(prediction):
        raise MarketDataError('The model returned an invalid price scenario.')
    return prediction


def build_model_scenario(rows, current_price):
    samples = []
    last_target_index = len(rows) - HORIZON_SESSIONS
    for index in range(FEATURE_LOOKBACK, last_target_index):
        samples.append({
            'index': index,
            'features': _features(rows, index),
            'target': rows[index + HORIZON_SESSIONS]['close'] / rows[index]['close'] - 1,
        })

    split = int(len(samples) * 0.8)
    if split >= len(samples):
        raise MarketDataError('Not enough history is available to validate the model.')
    test_samples = samples[split:]
    first_test_index = test_samples[0]['index']
    training_samples = [
        sample for sample in samples[:split]
        if sample['index'] + HORIZON_SESSIONS < first_test_index
    ]
    if len(training_samples) < MIN_TRAINING_SAMPLES or len(test_samples) < 10:
        raise MarketDataError('Not enough history is available to validate the model.')

    backtest_model = _fit_ridge(
        [sample['features'] for sample in training_samples],
        [sample['target'] for sample in training_samples],
    )
    predictions = [
        _predict(backtest_model, sample['features'])
        for sample in test_samples
    ]
    actuals = [sample['target'] for sample in test_samples]
    directional_accuracy = sum(
        1 for predicted, actual in zip(predictions, actuals)
        if (predicted >= 0) == (actual >= 0)
    ) / len(actuals) * 100
    mean_absolute_error = sum(
        abs(predicted - actual) for predicted, actual in zip(predictions, actuals)
    ) / len(actuals)

    production_model = _fit_ridge(
        [sample['features'] for sample in samples],
        [sample['target'] for sample in samples],
    )
    projected_return = _predict(production_model, _features(rows, len(rows) - 1))
    threshold = max(mean_absolute_error, 0.0025)
    if projected_return > threshold:
        signal = 'Bullish scenario'
        signal_type = 'positive'
    elif projected_return < -threshold:
        signal = 'Bearish scenario'
        signal_type = 'negative'
    else:
        signal = 'Neutral scenario'
        signal_type = 'neutral'

    return {
        'horizon_sessions': HORIZON_SESSIONS,
        'signal': signal,
        'signal_type': signal_type,
        'projected_return_percent': projected_return * 100,
        'buy_reference': current_price,
        'sell_scenario': current_price * (1 + projected_return),
        'backtest_directional_accuracy': directional_accuracy,
        'backtest_mae_percent': mean_absolute_error * 100,
        'backtest_samples': len(test_samples),
        'training_samples': len(training_samples),
    }


def _market_state_label(market_state):
    return {
        'REGULAR': 'Market open',
        'CLOSED': 'Market closed',
        'PRE': 'Pre-market',
        'PREPRE': 'Pre-market',
        'POST': 'After-hours',
        'POSTPOST': 'After-hours',
    }.get(market_state, 'Latest available quote')


def _chart_url(symbol):
    return '{}?range={}&interval=1d'.format(
        YAHOO_CHART_URL.format(quote(symbol, safe='')),
        HISTORY_RANGE,
    )


def _build_dashboard(snapshot):
    rows = snapshot['rows']
    recent_rows = list(reversed(rows[-40:]))
    last_twenty = rows[-20:]
    model = build_model_scenario(rows, snapshot['price'])
    return {
        'source': 'Yahoo Finance',
        'source_note': 'Unofficial feed; quotes may be delayed',
        'symbol': snapshot['symbol'],
        'company_name': snapshot['company_name'],
        'exchange': snapshot['exchange'],
        'currency': snapshot['currency'],
        'price': snapshot['price'],
        'change_percent': snapshot['change_percent'],
        'change_positive': snapshot['change_percent'] >= 0,
        'as_of': snapshot['as_of'],
        'market_state': _market_state_label(snapshot['market_state']),
        'average_volume': sum(row['volume'] for row in last_twenty) / len(last_twenty),
        'period_high': max(row['high'] for row in rows),
        'period_low': min(row['low'] for row in rows),
        'record_count': len(rows),
        'first_date': rows[0]['date_display'],
        'last_date': rows[-1]['date_display'],
        'market_rows': recent_rows,
        'export_rows': rows,
        'chart_rows': [
            {
                'date': row['date_iso'],
                'close': row['close'],
                'volume': row['volume'],
            }
            for row in rows
        ],
        'model': model,
    }


def get_live_dashboard(symbol=None):
    symbol = symbol or os.environ.get('MARKET_SYMBOL', 'TATASTEEL.NS')
    cache_key = 'market-dashboard:{}'.format(symbol.upper())
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    request = Request(_chart_url(symbol), headers={
        'Accept': 'application/json',
        'User-Agent': 'Mozilla/5.0 (compatible; MarketIntelligenceDashboard/1.0)',
    })
    try:
        with urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode('utf-8'))
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, UnicodeDecodeError):
        raise MarketDataError('Yahoo Finance is temporarily unavailable. Please try again shortly.')

    dashboard = _build_dashboard(_parse_chart_response(payload))
    cache.set(cache_key, dashboard, CACHE_SECONDS)
    return dashboard
