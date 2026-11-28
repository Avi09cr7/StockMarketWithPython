import csv

from django.conf import settings
from django.http import HttpResponse, JsonResponse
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


def _dashboard_or_error():
    return get_live_dashboard(settings.MARKET_SYMBOL)


def _sector_rankings_or_error():
    try:
        return get_sector_rankings(), None
    except MarketDataError as error:
        return {'sectors': [], 'updated_at': ''}, str(error)


def index(request):
    try:
        dashboard = _dashboard_or_error()
    except MarketDataError as error:
        return render(request, 'main/index.html', {'data_error': str(error)})
    sector_data, sector_error = _sector_rankings_or_error()
    template_dashboard = dict(dashboard)
    template_dashboard.pop('export_rows', None)
    template_dashboard.update(sector_data)
    template_dashboard['sector_error'] = sector_error
    return render(request, 'main/index.html', {'dashboard': template_dashboard})


def market_data_api(request):
    try:
        dashboard = _dashboard_or_error()
    except MarketDataError as error:
        return JsonResponse({'error': str(error)}, status=503)

    response_data = dict(dashboard)
    response_data.pop('export_rows', None)
    sector_data, sector_error = _sector_rankings_or_error()
    response_data.update(sector_data)
    response_data['sector_error'] = sector_error
    response = JsonResponse(response_data)
    response['Cache-Control'] = 'no-store'
    return response


def export_market_data(request):
    try:
        dashboard = _dashboard_or_error()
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
