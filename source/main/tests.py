import os
import tempfile

from django.test import SimpleTestCase, override_settings

from .views import MarketDataError, export_market_data, load_market_rows


CSV_HEADER = (
    'Date,Open,High,Low,Last,Close,Total Trade Quantity,Turnover (Lacs)\n'
)


class MarketDataTests(SimpleTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.override = override_settings(MEDIA_ROOT=self.directory.name)
        self.override.enable()
        self.addCleanup(self.override.disable)
        self.addCleanup(self.directory.cleanup)
        self.dataset_path = os.path.join(self.directory.name, 'NSE-TATASTLBSL.csv')

    def write_dataset(self, rows):
        with open(self.dataset_path, 'w') as dataset:
            dataset.write(CSV_HEADER + ''.join(rows))

    def test_market_rows_are_validated_and_sorted_oldest_first(self):
        self.write_dataset([
            '2019-01-02,12,14,11,13,13,200,30\n',
            '2019-01-01,10,12,9,11,11,100,20\n',
        ])

        rows = load_market_rows()

        self.assertEqual([row['date_iso'] for row in rows], ['2019-01-01', '2019-01-02'])
        self.assertEqual(rows[1]['volume'], 200)

    def test_duplicate_trading_dates_are_rejected(self):
        self.write_dataset([
            '2019-01-01,10,12,9,11,11,100,20\n',
            '2019-01-01,10,12,9,11,11,100,20\n',
        ])

        with self.assertRaises(MarketDataError):
            load_market_rows()

    def test_fractional_share_volume_is_rejected(self):
        self.write_dataset(['2019-01-01,10,12,9,11,11,100.5,20\n'])

        with self.assertRaises(MarketDataError):
            load_market_rows()

    def test_export_preserves_the_market_data_columns(self):
        self.write_dataset(['2019-01-01,10,12,9,11,11,100,20\n'])

        response = export_market_data(None)

        self.assertEqual(response.status_code, 200)
        self.assertIn('Last,Close,Total Trade Quantity', response.content.decode('utf-8'))
