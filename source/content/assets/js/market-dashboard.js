(function () {
    'use strict';

    var chartElement = document.getElementById('price-chart');
    var dataElement = document.getElementById('market-dashboard-data');
    if (!chartElement || !dataElement) {
        return;
    }

    var dashboard = JSON.parse(dataElement.textContent);
    var records = dashboard.chart_rows;
    var svgNamespace = 'http://www.w3.org/2000/svg';
    var chartStart = document.getElementById('chart-start');
    var chartEnd = document.getElementById('chart-end');
    var volumeElement = document.getElementById('volume-chart');
    var tableBody = document.getElementById('record-rows');
    var searchInput = document.getElementById('record-search');
    var emptySearch = document.getElementById('empty-search');
    var visibleRecordCount = document.getElementById('visible-record-count');
    var selectedRange = '22';
    var refreshButton = document.getElementById('refresh-data');
    var updateStatus = document.getElementById('update-status');
    var sectorContainer = document.getElementById('sector-groups');
    var sectorError = document.getElementById('sector-error');
    var sectorEmpty = document.getElementById('sector-empty');

    function svgNode(name, attributes, text) {
        var node = document.createElementNS(svgNamespace, name);
        Object.keys(attributes || {}).forEach(function (key) {
            node.setAttribute(key, attributes[key]);
        });
        if (text) {
            node.textContent = text;
        }
        return node;
    }

    function readableDate(value) {
        return new Intl.DateTimeFormat('en', {
            day: 'numeric',
            month: 'short',
            timeZone: 'UTC'
        }).format(new Date(value + 'T00:00:00Z'));
    }

    function number(value, decimals) {
        return new Intl.NumberFormat('en-IN', {
            minimumFractionDigits: decimals,
            maximumFractionDigits: decimals
        }).format(value);
    }

    function drawChart(selectedRecords) {
        var width = 1000;
        var height = 300;
        var left = 66;
        var right = 18;
        var top = 18;
        var bottom = 25;
        var values = selectedRecords.map(function (record) { return record.close; });
        var min = Math.min.apply(null, values);
        var max = Math.max.apply(null, values);
        var spread = max - min || 1;
        var chartHeight = height - top - bottom;
        var chartWidth = width - left - right;

        while (chartElement.firstChild) {
            chartElement.removeChild(chartElement.firstChild);
        }
        while (volumeElement.firstChild) {
            volumeElement.removeChild(volumeElement.firstChild);
        }

        var defs = svgNode('defs');
        var gradient = svgNode('linearGradient', { id: 'price-gradient', x1: '0', x2: '0', y1: '0', y2: '1' });
        gradient.appendChild(svgNode('stop', { offset: '0%', 'stop-color': '#127d78', 'stop-opacity': '.16' }));
        gradient.appendChild(svgNode('stop', { offset: '100%', 'stop-color': '#127d78', 'stop-opacity': '0' }));
        defs.appendChild(gradient);
        chartElement.appendChild(defs);

        for (var gridIndex = 0; gridIndex <= 4; gridIndex += 1) {
            var y = top + (chartHeight * gridIndex / 4);
            var labelValue = max - (spread * gridIndex / 4);
            chartElement.appendChild(svgNode('line', {
                x1: left,
                x2: width - right,
                y1: y,
                y2: y,
                class: 'chart-grid-line'
            }));
            chartElement.appendChild(svgNode('text', {
                x: left - 12,
                y: y + 4,
                'text-anchor': 'end',
                class: 'chart-axis-label'
            }, '₹' + number(labelValue, 2)));
        }

        var points = selectedRecords.map(function (record, index) {
            return {
                x: left + (selectedRecords.length === 1 ? chartWidth / 2 : chartWidth * index / (selectedRecords.length - 1)),
                y: top + ((max - record.close) / spread * chartHeight),
                record: record
            };
        });
        var linePath = points.map(function (point, index) {
            return (index === 0 ? 'M' : 'L') + point.x.toFixed(2) + ',' + point.y.toFixed(2);
        }).join(' ');
        var areaPath = linePath + ' L' + points[points.length - 1].x.toFixed(2) + ',' + (top + chartHeight) +
            ' L' + points[0].x.toFixed(2) + ',' + (top + chartHeight) + ' Z';

        chartElement.appendChild(svgNode('path', { d: areaPath, class: 'chart-area' }));
        chartElement.appendChild(svgNode('path', { d: linePath, class: 'chart-line' }));
        points.forEach(function (point) {
            var marker = svgNode('circle', {
                cx: point.x,
                cy: point.y,
                r: selectedRecords.length < 10 ? 4 : 2.5,
                class: 'chart-point'
            });
            marker.appendChild(svgNode('title', {}, readableDate(point.record.date) + ' · ₹' + number(point.record.close, 2)));
            chartElement.appendChild(marker);
        });

        var maxVolume = Math.max.apply(null, selectedRecords.map(function (record) { return record.volume; })) || 1;
        selectedRecords.forEach(function (record) {
            var bar = document.createElement('span');
            bar.className = 'volume-bar';
            bar.style.height = Math.max(4, record.volume / maxVolume * 34) + 'px';
            bar.title = readableDate(record.date) + ' · ' + new Intl.NumberFormat('en-IN').format(record.volume) + ' shares';
            volumeElement.appendChild(bar);
        });

        chartStart.textContent = readableDate(selectedRecords[0].date);
        chartEnd.textContent = readableDate(selectedRecords[selectedRecords.length - 1].date);
    }

    function applyChartRange() {
        var visibleRecords = selectedRange === 'all' ? records : records.slice(-Number(selectedRange));
        drawChart(visibleRecords);
    }

    function applySearch() {
        var query = searchInput.value.trim().toLowerCase();
        var visibleCount = 0;
        Array.prototype.forEach.call(tableBody.querySelectorAll('tr'), function (row) {
            var matches = row.getAttribute('data-date').indexOf(query) !== -1;
            row.hidden = !matches;
            if (matches) {
                visibleCount += 1;
            }
        });
        visibleRecordCount.textContent = String(visibleCount);
        emptySearch.hidden = visibleCount > 0;
    }

    function renderRows(rows) {
        while (tableBody.firstChild) {
            tableBody.removeChild(tableBody.firstChild);
        }
        rows.forEach(function (row) {
            var tableRow = document.createElement('tr');
            tableRow.setAttribute('data-date', row.date_display.toLowerCase() + ' ' + row.date_iso);
            [
                { value: row.date_display, className: 'table-date' },
                { value: '₹' + number(row.open, 2) },
                { value: '₹' + number(row.high, 2) },
                { value: '₹' + number(row.low, 2) },
                { value: '₹' + number(row.close, 2), className: 'table-close' },
                { value: new Intl.NumberFormat('en-IN').format(row.volume) },
                { value: number(row.turnover, 2) }
            ].forEach(function (cellData) {
                var cell = document.createElement('td');
                cell.textContent = cellData.value;
                if (cellData.className) {
                    cell.className = cellData.className;
                }
                tableRow.appendChild(cell);
            });
            tableBody.appendChild(tableRow);
        });
        applySearch();
    }

    function renderSectors(sectors, error) {
        while (sectorContainer.firstChild) {
            sectorContainer.removeChild(sectorContainer.firstChild);
        }
        sectorError.textContent = error || '';
        sectorError.hidden = !error;
        sectorContainer.hidden = !sectors.length;
        sectorEmpty.hidden = Boolean(error) || Boolean(sectors.length);

        sectors.forEach(function (sector) {
            var card = document.createElement('article');
            card.className = 'sector-card';
            var heading = document.createElement('div');
            heading.className = 'sector-card-heading';
            var rank = document.createElement('span');
            rank.className = 'sector-rank';
            rank.textContent = sector.rank < 10 ? '0' + sector.rank : String(sector.rank);
            var headingText = document.createElement('div');
            var title = document.createElement('h4');
            title.textContent = sector.name;
            var summary = document.createElement('p');
            summary.textContent = '₹' + number(sector.market_cap_crore, 0) + ' Cr · ' +
                new Intl.NumberFormat('en-IN').format(sector.stock_count) + ' listed';
            summary.title = 'Market-cap coverage ' + sector.market_cap_coverage;
            headingText.appendChild(title);
            headingText.appendChild(summary);
            heading.appendChild(rank);
            heading.appendChild(headingText);
            card.appendChild(heading);

            var list = document.createElement('ol');
            list.className = 'sector-stock-list';
            sector.stocks.forEach(function (stock) {
                var row = document.createElement('li');
                var identity = document.createElement('span');
                identity.className = 'sector-stock-name';
                var company = document.createElement('strong');
                company.textContent = stock.company_name;
                var symbol = document.createElement('small');
                symbol.textContent = stock.symbol;
                identity.appendChild(company);
                identity.appendChild(symbol);

                var metrics = document.createElement('span');
                metrics.className = 'sector-stock-metrics';
                var price = document.createElement('strong');
                price.textContent = '₹' + number(stock.price, 2);
                var change = document.createElement('small');
                change.className = stock.change_positive ? 'positive' : 'negative';
                change.textContent = (stock.change_positive ? '+' : '') +
                    number(stock.change_percent, 2) + '%';
                var marketCap = document.createElement('small');
                marketCap.className = 'stock-market-cap';
                marketCap.textContent = '₹' + number(stock.market_cap_crore, 0) + ' Cr';
                metrics.appendChild(price);
                metrics.appendChild(change);
                metrics.appendChild(marketCap);
                row.appendChild(identity);
                row.appendChild(metrics);
                list.appendChild(row);
            });
            card.appendChild(list);
            sectorContainer.appendChild(card);
        });
    }

    function updateDashboard(nextDashboard) {
        dashboard = nextDashboard;
        records = dashboard.chart_rows;
        var positive = dashboard.change_positive;
        var signedChange = (positive ? '+' : '') + number(dashboard.change_percent, 2) + '%';
        var changeClass = positive ? 'positive' : 'negative';
        document.getElementById('company-name').textContent = dashboard.company_name;
        document.getElementById('market-symbol').textContent = dashboard.symbol;
        document.getElementById('market-exchange').textContent = dashboard.exchange;
        document.getElementById('market-state').textContent = dashboard.market_state;
        document.getElementById('quote-as-of').textContent = dashboard.as_of;
        document.getElementById('latest-price').textContent = '₹' + number(dashboard.price, 2);
        document.getElementById('quote-change').textContent = signedChange + ' vs. previous close';
        document.getElementById('quote-change').className = changeClass;
        document.getElementById('metric-price').textContent = '₹' + number(dashboard.price, 2);
        var metricChange = document.getElementById('metric-change');
        metricChange.textContent = signedChange;
        metricChange.className = 'metric-value ' + changeClass;
        document.getElementById('metric-volume').textContent = new Intl.NumberFormat('en-IN', {
            maximumFractionDigits: 0
        }).format(dashboard.average_volume);
        document.getElementById('metric-range').textContent = '₹' + number(dashboard.period_low, 2) +
            ' — ₹' + number(dashboard.period_high, 2);
        document.getElementById('model-signal').textContent = dashboard.model.signal;
        document.getElementById('model-signal').className = 'signal-badge signal-' + dashboard.model.signal_type;
        document.getElementById('model-buy').textContent = '₹' + number(dashboard.model.buy_reference, 2);
        document.getElementById('model-sell').textContent = '₹' + number(dashboard.model.sell_scenario, 2);
        document.getElementById('model-return').textContent =
            (dashboard.model.projected_return_percent > 0 ? '+' : '') +
            number(dashboard.model.projected_return_percent, 2) + '% projected';
        document.getElementById('model-accuracy').textContent =
            number(dashboard.model.backtest_directional_accuracy, 1) + '%';
        document.getElementById('model-mae').textContent =
            number(dashboard.model.backtest_mae_percent, 2) + '%';
        document.getElementById('model-samples').textContent =
            String(dashboard.model.backtest_samples);
        document.querySelectorAll('.metric-timestamp').forEach(function (element) {
            element.textContent = dashboard.as_of;
        });
        document.getElementById('record-count').textContent = String(dashboard.record_count);
        document.getElementById('sector-as-of').textContent = dashboard.updated_at || 'not available';
        document.querySelector('.records-heading .panel-subtitle').textContent = 'Source checks passed · ' +
            dashboard.record_count + ' daily records · ' + dashboard.first_date + ' – ' + dashboard.last_date;
        renderRows(dashboard.market_rows);
        renderSectors(dashboard.sectors || [], dashboard.sector_error);
        applyChartRange();
        updateStatus.textContent = 'Updated ' + dashboard.as_of;
    }

    function refreshData() {
        refreshButton.disabled = true;
        updateStatus.textContent = 'Refreshing market data…';
        fetch(refreshButton.getAttribute('data-url'), {
            headers: { Accept: 'application/json' },
            credentials: 'same-origin'
        }).then(function (response) {
            return response.json().then(function (payload) {
                if (!response.ok) {
                    throw new Error(payload.error || 'Market data could not be refreshed.');
                }
                return payload;
            });
        }).then(function (payload) {
            updateDashboard(payload);
        }).catch(function (error) {
            updateStatus.textContent = error.message || 'Market data refresh failed; showing the last successful snapshot.';
        }).then(function () {
            refreshButton.disabled = false;
        });
    }

    document.querySelectorAll('.range-switch button').forEach(function (button) {
        button.addEventListener('click', function () {
            document.querySelectorAll('.range-switch button').forEach(function (item) {
                item.classList.remove('selected');
                item.setAttribute('aria-pressed', 'false');
            });
            button.classList.add('selected');
            button.setAttribute('aria-pressed', 'true');
            selectedRange = button.getAttribute('data-range');
            applyChartRange();
        });
    });

    searchInput.addEventListener('input', applySearch);
    refreshButton.addEventListener('click', refreshData);
    renderRows(dashboard.market_rows);
    renderSectors(dashboard.sectors || [], dashboard.sector_error);
    applyChartRange();
    window.setInterval(function () {
        if (!document.hidden && !refreshButton.disabled) {
            refreshData();
        }
    }, 60000);
}());
