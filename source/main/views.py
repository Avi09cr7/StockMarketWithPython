import csv
import re

from django.conf import settings
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.generic import TemplateView

from .market_data import MarketDataError, get_live_dashboard, get_sector_rankings


EXPORT_COLUMNS = (
    'Date',
    'Open',
    'High',
    'Low',
    'Close',
    'Volume',
    'Estimated Turnover (Lacs)',
)
NSE_SYMBOL_PATTERN = re.compile(r'^[A-Za-z0-9&-]+\.NS$')


def _dashboard_or_error(symbol=None):
    return get_live_dashboard(symbol or settings.MARKET_SYMBOL)


def _request_symbol(request):
    symbol = request.GET.get('symbol')
    if not symbol:
        return settings.MARKET_SYMBOL
    if not NSE_SYMBOL_PATTERN.fullmatch(symbol):
        raise MarketDataError('Select a valid NSE-listed stock symbol.')
    return symbol.upper()


def _sector_rankings_or_error():
    try:
        return get_sector_rankings(), None
    except MarketDataError as error:
        return {'sectors': [], 'updated_at': ''}, str(error)


def index(request):
    sector_data, sector_error = _sector_rankings_or_error()
    sector_data['sector_error'] = sector_error
    return render(request, 'main/sector_overview.html', sector_data)


def stock_detail(request, symbol):
    if not NSE_SYMBOL_PATTERN.fullmatch(symbol):
        raise Http404('Stock not found.')
    try:
        dashboard = _dashboard_or_error(symbol.upper())
    except MarketDataError as error:
        return render(
            request,
            'main/index.html',
            {'data_error': str(error), 'symbol': symbol},
            status=503,
        )
    return render(request, 'main/index.html', {'dashboard': dashboard})


def market_data_api(request):
    try:
        symbol = _request_symbol(request)
    except MarketDataError as error:
        return JsonResponse({'error': str(error)}, status=400)
    try:
        dashboard = _dashboard_or_error(symbol)
    except MarketDataError as error:
        return JsonResponse({'error': str(error)}, status=503)

    response_data = dict(dashboard)
    response_data.pop('export_rows', None)
    response = JsonResponse(response_data)
    response['Cache-Control'] = 'no-store'
    return response


def export_market_data(request):
    try:
        symbol = _request_symbol(request)
    except MarketDataError as error:
        return HttpResponse(str(error), status=400, content_type='text/plain')
    try:
        dashboard = _dashboard_or_error(symbol)
    except MarketDataError as error:
        return HttpResponse(str(error), status=503, content_type='text/plain')

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="market-history-2y.csv"'
    writer = csv.writer(response)
    writer.writerow(EXPORT_COLUMNS)
    for row in dashboard['export_rows']:
        writer.writerow([
            row['date_iso'],
            row['open'],
            row['high'],
            row['low'],
            row['close'],
            row['volume'],
            round(row['turnover'], 2),
        ])
    return response


class ChangeLanguageView(TemplateView):
    template_name = 'main/change_language.html'
