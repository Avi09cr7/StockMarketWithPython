import csv
import math
import os
from datetime import datetime

from django.conf import settings
from django.http import HttpResponse
from django.shortcuts import render
from django.views.generic import TemplateView


DATASET_FILENAME = 'NSE-TATASTLBSL.csv'
REQUIRED_COLUMNS = (
    'Date',
    'Open',
    'High',
    'Low',
    'Last',
    'Close',
    'Total Trade Quantity',
    'Turnover (Lacs)',
)


class MarketDataError(Exception):
    pass


def load_market_rows():
    dataset_path = os.path.join(settings.MEDIA_ROOT, DATASET_FILENAME)
    try:
        dataset = open(dataset_path, 'r', newline='')
    except IOError:
        raise MarketDataError('The historical market dataset is unavailable.')

    with dataset:
        reader = csv.DictReader(dataset)
        if not reader.fieldnames or any(
                column not in reader.fieldnames for column in REQUIRED_COLUMNS):
            raise MarketDataError('The market dataset does not match the expected schema.')

        rows = []
        seen_dates = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                date = datetime.strptime(row['Date'], '%Y-%m-%d').date()
                record = {
                    'date': date,
                    'date_iso': date.isoformat(),
                    'date_display': date.strftime('%b %d, %Y'),
                    'open': float(row['Open']),
                    'high': float(row['High']),
                    'low': float(row['Low']),
                    'last': float(row['Last']),
                    'close': float(row['Close']),
                    'volume': float(row['Total Trade Quantity']),
                    'turnover': float(row['Turnover (Lacs)']),
                }
            except (TypeError, ValueError, KeyError):
                raise MarketDataError(
                    'The market dataset contains an invalid record on line {}.'.format(
                        line_number
                    )
                )

            prices = (
                record['open'],
                record['high'],
                record['low'],
                record['last'],
                record['close'],
            )
            if (
                    date in seen_dates
                    or not all(math.isfinite(price) and price > 0 for price in prices)
                    or record['low'] > min(record['open'], record['close'])
                    or record['high'] < max(record['open'], record['close'])
                    or not math.isfinite(record['volume'])
                    or record['volume'] < 0
                    or not record['volume'].is_integer()
                    or not math.isfinite(record['turnover'])
                    or record['turnover'] < 0
            ):
                raise MarketDataError(
                    'The market dataset failed validation on line {}.'.format(line_number)
                )
            record['volume'] = int(record['volume'])
            seen_dates.add(date)
            rows.append(record)

    if not rows:
        raise MarketDataError('The historical market dataset contains no records.')

    return sorted(rows, key=lambda record: record['date'])


def index(request):
    try:
        rows = load_market_rows()
    except MarketDataError as error:
        return render(request, 'main/index.html', {'data_error': str(error)})

    latest = rows[-1]
    previous = rows[-2] if len(rows) > 1 else None
    change_percent = (
        ((latest['close'] - previous['close']) / previous['close']) * 100
        if previous and previous['close']
        else 0
    )
    context = {
        'market_rows': list(reversed(rows)),
        'latest': latest,
        'change_percent': change_percent,
        'change_positive': change_percent >= 0,
        'average_volume': sum(row['volume'] for row in rows) / len(rows),
        'period_high': max(row['high'] for row in rows),
        'period_low': min(row['low'] for row in rows),
        'record_count': len(rows),
        'first_date': rows[0]['date_display'],
        'last_date': latest['date_display'],
        'chart_rows': [
            {
                'date': row['date_iso'],
                'close': row['close'],
                'volume': row['volume'],
            }
            for row in rows
        ],
    }
    return render(request, 'main/index.html', context)


def export_market_data(request):
    try:
        rows = load_market_rows()
    except MarketDataError as error:
        return HttpResponse(str(error), status=503, content_type='text/plain')

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="NSE-TATASTLBSL.csv"'
    writer = csv.writer(response)
    writer.writerow(REQUIRED_COLUMNS)
    for row in rows:
        writer.writerow([
            row['date_iso'],
            row['open'],
            row['high'],
            row['low'],
            row['last'],
            row['close'],
            row['volume'],
            row['turnover'],
        ])
    return response


class ChangeLanguageView(TemplateView):
    template_name = 'main/change_language.html'
