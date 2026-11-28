(function () {
    'use strict';

    var chartElement = document.getElementById('price-chart');
    var dataElement = document.getElementById('market-chart-data');
    if (!chartElement || !dataElement) {
        return;
    }

    var records = JSON.parse(dataElement.textContent);
    var svgNamespace = 'http://www.w3.org/2000/svg';
    var chartStart = document.getElementById('chart-start');
    var chartEnd = document.getElementById('chart-end');
    var volumeElement = document.getElementById('volume-chart');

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
            }, '₹' + labelValue.toFixed(2)));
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
            marker.appendChild(svgNode('title', {}, readableDate(point.record.date) + ' · ₹' + point.record.close.toFixed(2)));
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

    document.querySelectorAll('.range-switch button').forEach(function (button) {
        button.addEventListener('click', function () {
            document.querySelectorAll('.range-switch button').forEach(function (item) {
                item.classList.remove('selected');
                item.setAttribute('aria-pressed', 'false');
            });
            button.classList.add('selected');
            button.setAttribute('aria-pressed', 'true');
            var range = button.getAttribute('data-range');
            var visibleRecords = range === 'all' ? records : records.slice(-Number(range));
            drawChart(visibleRecords);
        });
    });

    var searchInput = document.getElementById('record-search');
    var tableRows = Array.prototype.slice.call(document.querySelectorAll('#record-rows tr'));
    var emptySearch = document.getElementById('empty-search');
    var visibleRecordCount = document.getElementById('visible-record-count');
    searchInput.addEventListener('input', function () {
        var query = searchInput.value.trim().toLowerCase();
        var visibleCount = 0;
        tableRows.forEach(function (row) {
            var matches = row.getAttribute('data-date').indexOf(query) !== -1;
            row.hidden = !matches;
            if (matches) {
                visibleCount += 1;
            }
        });
        visibleRecordCount.textContent = String(visibleCount);
        emptySearch.hidden = visibleCount > 0;
    });

    drawChart(records.slice(-22));
}());
