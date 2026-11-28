from django.contrib import admin
from django.conf import settings
from django.urls import path, include
from django.conf.urls.static import static

from main.views import (
    ChangeLanguageView,
    export_market_data,
    index,
    market_data_api,
    stock_detail,
)


urlpatterns = [
    path('admin/', admin.site.urls),
    path('', index, name='index'),
    path('stocks/<str:symbol>/', stock_detail, name='stock_detail'),
    path('market-data/api/', market_data_api, name='market_data_api'),
    path('market-data/export/', export_market_data, name='market_data_export'),

    path('i18n/', include('django.conf.urls.i18n')),
    path('language/', ChangeLanguageView.as_view(), name='change_language'),

    path('accounts/', include('accounts.urls')),

]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
