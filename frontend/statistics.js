function toFiniteNumber(value) {
  if (value === null || value === undefined) return NaN;
  if (typeof value === 'string' && value.trim() === '') return NaN;

  const normalized = typeof value === 'string'
    ? value.replace(',', '.').replace('%', '').trim()
    : value;

  const number = Number(normalized);
  return Number.isFinite(number) ? number : NaN;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

function getNumbers(rows, column) {
  return rows.map((row) => toFiniteNumber(row[column])).filter((value) => Number.isFinite(value));
}

function mean(values) {
  if (!values.length) return NaN;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function std(values) {
  if (values.length < 2) return 0;
  const avg = mean(values);
  const variance = values.reduce((sum, value) => sum + (value - avg) ** 2, 0) / (values.length - 1);
  return Math.sqrt(variance);
}

function quantile(values, q) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return NaN;
  const position = (sorted.length - 1) * q;
  const base = Math.floor(position);
  const rest = position - base;

  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }

  return sorted[base];
}

function describe(values) {
  return {
    count: values.length,
    mean: mean(values),
    std: std(values),
    min: values.length ? Math.min(...values) : NaN,
    q1: quantile(values, 0.25),
    median: quantile(values, 0.5),
    q3: quantile(values, 0.75),
    max: values.length ? Math.max(...values) : NaN,
  };
}

function fmt(value, digits = 2) {
  if (!Number.isFinite(value)) return '—';
  return value.toLocaleString('ru-RU', { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function rank(values) {
  const indexed = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value);
  const ranks = new Array(values.length);
  let i = 0;

  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].value === indexed[i].value) {
      j += 1;
    }

    const avgRank = (i + j + 2) / 2;
    for (let k = i; k <= j; k += 1) {
      ranks[indexed[k].index] = avgRank;
    }

    i = j + 1;
  }

  return ranks;
}

function pearson(x, y) {
  const pairs = x.map((value, index) => [value, y[index]]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
  if (pairs.length < 3) return NaN;

  const xs = pairs.map(([a]) => a);
  const ys = pairs.map(([, b]) => b);
  const mx = mean(xs);
  const my = mean(ys);
  const numerator = pairs.reduce((sum, [a, b]) => sum + (a - mx) * (b - my), 0);
  const dx = Math.sqrt(xs.reduce((sum, a) => sum + (a - mx) ** 2, 0));
  const dy = Math.sqrt(ys.reduce((sum, b) => sum + (b - my) ** 2, 0));

  if (dx === 0 || dy === 0) return NaN;
  return numerator / (dx * dy);
}

function spearman(x, y) {
  const pairs = x.map((value, index) => [value, y[index]]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
  if (pairs.length < 3) return NaN;

  const xs = pairs.map(([a]) => a);
  const ys = pairs.map(([, b]) => b);
  return pearson(rank(xs), rank(ys));
}

function correlationTable(rows, rowColumns, colColumns, method = 'pearson') {
  const corr = method === 'spearman' ? spearman : pearson;

  return rowColumns.map((rowCol) => ({
    name: rowCol,
    values: colColumns.map((colCol) => corr(rows.map((row) => toFiniteNumber(row[rowCol])), rows.map((row) => toFiniteNumber(row[colCol])))),
  }));
}

function renderDescribeTable(rows, columns, title) {
  const body = columns.map((col) => {
    const d = describe(getNumbers(rows, col));
    return `
      <tr>
        <td>${escapeHtml(col)}</td>
        <td>${fmt(d.count, 0)}</td>
        <td>${fmt(d.mean)}</td>
        <td>${fmt(d.std)}</td>
        <td>${fmt(d.min)}</td>
        <td>${fmt(d.q1)}</td>
        <td>${fmt(d.median)}</td>
        <td>${fmt(d.q3)}</td>
        <td>${fmt(d.max)}</td>
      </tr>
    `;
  }).join('');

  return `
    <section class="analysis-block">
      <h3>${escapeHtml(title)}</h3>
      <div class="analysis-table-wrap">
        <table class="analysis-table">
          <thead>
            <tr>
              <th>Признак</th>
              <th>Количество</th>
              <th>Среднее</th>
              <th>Станд. отклонение</th>
              <th>Минимум</th>
              <th>25%</th>
              <th>Медиана</th>
              <th>75%</th>
              <th>Максимум</th>
            </tr>
          </thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>
  `;
}

function histogramSvg(values) {
  const clean = values.filter(Number.isFinite);
  const width = 320;
  const height = 170;
  const pad = 28;

  if (!clean.length) return '';

  const minValue = Math.min(...clean);
  const maxValue = Math.max(...clean);
  const binsCount = 10;
  const step = maxValue === minValue ? 1 : (maxValue - minValue) / binsCount;
  const bins = new Array(binsCount).fill(0);

  clean.forEach((value) => {
    const index = maxValue === minValue ? 0 : Math.min(binsCount - 1, Math.floor((value - minValue) / step));
    bins[index] += 1;
  });

  const maxBin = Math.max(...bins, 1);
  const barWidth = (width - 2 * pad) / binsCount;

  const bars = bins.map((count, index) => {
    const barHeight = ((height - 2 * pad) * count) / maxBin;
    const x = pad + index * barWidth + 2;
    const y = height - pad - barHeight;
    return `<rect x="${x}" y="${y}" width="${Math.max(1, barWidth - 4)}" height="${barHeight}" rx="4"></rect>`;
  }).join('');

  return `
    <svg class="analysis-svg" viewBox="0 0 ${width} ${height}" role="img">
      <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}"></line>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${height - pad}"></line>
      ${bars}
      <text x="${pad}" y="${height - 7}">${fmt(minValue, 1)}</text>
      <text x="${width - pad}" y="${height - 7}" text-anchor="end">${fmt(maxValue, 1)}</text>
    </svg>
  `;
}

function boxplotSvg(rows, columns) {
  const width = 760;
  const rowHeight = 58;
  const padLeft = 145;
  const padRight = 78;
  const padTop = 18;
  const height = padTop * 2 + columns.length * rowHeight;

  const plots = columns.map((col, index) => {
    const values = getNumbers(rows, col).sort((a, b) => a - b);

    if (!values.length) {
      return '';
    }

    const d = describe(values);
    const iqr = d.q3 - d.q1;
    const lowerFence = d.q1 - 1.5 * iqr;
    const upperFence = d.q3 + 1.5 * iqr;

    const inlierValues = values.filter((value) => value >= lowerFence && value <= upperFence);
    const outlierValues = values.filter((value) => value < lowerFence || value > upperFence);

    const whiskerMin = inlierValues.length ? Math.min(...inlierValues) : d.min;
    const whiskerMax = inlierValues.length ? Math.max(...inlierValues) : d.max;

    const localMin = Math.min(whiskerMin, ...outlierValues, d.min);
    const localMax = Math.max(whiskerMax, ...outlierValues, d.max);

    const y = padTop + index * rowHeight + rowHeight / 2;
    const boxY = y - 11;

    const scale = (value) => {
      if (!Number.isFinite(value)) return padLeft;
      if (localMax === localMin) return padLeft + (width - padLeft - padRight) / 2;
      return padLeft + ((value - localMin) / (localMax - localMin)) * (width - padLeft - padRight);
    };

    const outlierDots = outlierValues
      .slice(0, 80)
      .map((value) => `<circle cx="${scale(value)}" cy="${y}" r="3.2" class="outlier-point"></circle>`)
      .join('');

    return `
      <text x="8" y="${y + 4}" class="box-label">${escapeHtml(col)}</text>
      <text x="${padLeft}" y="${y - 18}" class="box-scale">${fmt(localMin, 2)}</text>
      <text x="${width - padRight}" y="${y - 18}" text-anchor="end" class="box-scale">${fmt(localMax, 2)}</text>
      <line x1="${padLeft}" y1="${y}" x2="${width - padRight}" y2="${y}" class="box-axis"></line>
      <line x1="${scale(whiskerMin)}" y1="${y}" x2="${scale(whiskerMax)}" y2="${y}" class="box-line"></line>
      <line x1="${scale(whiskerMin)}" y1="${y - 8}" x2="${scale(whiskerMin)}" y2="${y + 8}" class="box-line"></line>
      <line x1="${scale(whiskerMax)}" y1="${y - 8}" x2="${scale(whiskerMax)}" y2="${y + 8}" class="box-line"></line>
      <rect x="${scale(d.q1)}" y="${boxY}" width="${Math.max(4, scale(d.q3) - scale(d.q1))}" height="22" rx="5"></rect>
      <line x1="${scale(d.median)}" y1="${boxY}" x2="${scale(d.median)}" y2="${boxY + 22}" class="median-line"></line>
      ${outlierDots}
      ${outlierValues.length > 80 ? `<text x="${width - padRight}" y="${y + 21}" text-anchor="end" class="box-scale">+${outlierValues.length - 80} выбросов</text>` : ''}
    `;
  }).join('');

  return `
    <svg class="analysis-svg boxplot-svg" viewBox="0 0 ${width} ${height}" role="img">
      ${plots}
    </svg>
  `;
}

function scatterSvg(rows, xCol, yCol) {
  const xs = getNumbers(rows, xCol);
  const ys = getNumbers(rows, yCol);
  const pairs = rows.map((row) => [toFiniteNumber(row[xCol]), toFiniteNumber(row[yCol])]).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  const width = 320;
  const height = 210;
  const pad = 32;

  if (!pairs.length) return '';

  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const sx = (value) => pad + ((value - minX) / (maxX - minX || 1)) * (width - 2 * pad);
  const sy = (value) => height - pad - ((value - minY) / (maxY - minY || 1)) * (height - 2 * pad);

  const points = pairs.slice(0, 1200).map(([x, y]) => `<circle cx="${sx(x)}" cy="${sy(y)}" r="2.5"></circle>`).join('');

  return `
    <svg class="analysis-svg scatter-svg" viewBox="0 0 ${width} ${height}" role="img">
      <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}"></line>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${height - pad}"></line>
      ${points}
      <text x="${pad}" y="${height - 7}">${escapeHtml(xCol)}</text>
      <text x="${width - 8}" y="18" text-anchor="end">${escapeHtml(yCol)}</text>
    </svg>
  `;
}

function renderChartGrid(rows, columns, title, type = 'histogram') {
  const cards = columns.map((col) => `
    <article class="analysis-chart-card">
      <h4>${escapeHtml(col)}</h4>
      ${type === 'histogram' ? histogramSvg(getNumbers(rows, col)) : ''}
    </article>
  `).join('');

  return `
    <section class="analysis-block">
      <h3>${escapeHtml(title)}</h3>
      <div class="analysis-chart-grid">${cards}</div>
    </section>
  `;
}

function renderBoxplot(rows, columns, title) {
  return `
    <section class="analysis-block">
      <h3>${escapeHtml(title)}</h3>
      <div class="analysis-wide-chart">${boxplotSvg(rows, columns)}</div>
    </section>
  `;
}

function heatColor(value) {
  if (!Number.isFinite(value)) return 'transparent';
  const abs = Math.min(1, Math.abs(value));
  if (value >= 0) {
    return `rgba(255, 0, 51, ${0.12 + abs * 0.46})`;
  }
  return `rgba(120, 120, 120, ${0.12 + abs * 0.46})`;
}

function renderCorrelationTable(rows, rowColumns, colColumns, method, title) {
  const table = correlationTable(rows, rowColumns, colColumns, method);
  const header = colColumns.map((name) => `<th scope="col">${escapeHtml(name)}</th>`).join('');
  const body = table.map((row) => `<tr><th scope="row">${escapeHtml(row.name)}</th>${row.values.map((value, index) => {
    const precise = Number.isFinite(value) ? String(value) : 'не определено';
    return `<td style="background:${heatColor(value)}" title="${escapeHtml(row.name)} × ${escapeHtml(colColumns[index])}: ${escapeHtml(precise)}">${fmt(value, 2)}</td>`;
  }).join('')}</tr>`).join('');
  return `<section class="analysis-block"><h3>${escapeHtml(title)}</h3><div class="analysis-table-wrap"><table class="analysis-table heatmap-table"><thead><tr><th>Признак</th>${header}</tr></thead><tbody>${body}</tbody></table></div></section>`;
}

function renderCorrelationHeatmap(rows, rowColumns, colColumns, method, title) {
  const table = correlationTable(rows, rowColumns, colColumns, method);
  const labelWidth = 190, headerHeight = 185, cellWidth = 112, cellHeight = 44;
  const width = labelWidth + colColumns.length * cellWidth, height = headerHeight + table.length * cellHeight;
  const header = colColumns.map((name, col) => `<text class="map-label" transform="translate(${labelWidth + col * cellWidth + cellWidth / 2},${headerHeight - 8}) rotate(-55)">${escapeHtml(name)}</text>`).join('');
  const body = table.map((row, i) => `<text class="map-label map-row" x="${labelWidth - 10}" y="${headerHeight + i * cellHeight + cellHeight / 2}">${escapeHtml(row.name)}</text>${row.values.map((value, j) => {
    const x = labelWidth + j * cellWidth, y = headerHeight + i * cellHeight;
    const precise = Number.isFinite(value) ? String(value) : 'не определено';
    return `<g class="map-cell"><title>${escapeHtml(row.name)} × ${escapeHtml(colColumns[j])}: ${escapeHtml(precise)}</title><rect x="${x}" y="${y}" width="${cellWidth}" height="${cellHeight}" fill="${heatColor(value)}"></rect><text x="${x + cellWidth / 2}" y="${y + cellHeight / 2}">${fmt(value, 2)}</text></g>`;
  }).join('')}`).join('');
  return `<section class="analysis-block"><h3>${escapeHtml(title)}</h3><div class="map-shell"><div class="correlation-map" data-width="${width}" data-height="${height}" aria-label="${escapeHtml(title)}: перетащите матрицу или измените масштаб"><svg aria-hidden="true"><g>${header}${body}</g></svg></div><div class="map-controls"><button type="button" data-map-action="in" aria-label="Увеличить">+</button><button type="button" data-map-action="out" aria-label="Уменьшить">−</button><button type="button" data-map-action="reset">Сбросить вид</button></div><div class="map-legend"><span>−1</span><i></i><span>0</span><i></i><span>+1</span></div></div></section>`;
}

function renderScatterSection(rows, xCols, yCols) {
  const pairs = [];

  yCols.forEach((yCol) => {
    xCols.slice(0, 6).forEach((xCol) => {
      pairs.push([xCol, yCol]);
    });
  });

  const cards = pairs.map(([xCol, yCol]) => `
    <article class="analysis-chart-card">
      <h4>${escapeHtml(xCol)} → ${escapeHtml(yCol)}</h4>
      ${scatterSvg(rows, xCol, yCol)}
    </article>
  `).join('');

  return `
    <section class="analysis-block">
      <h3>Точечные диаграммы X → y</h3>
      <div class="analysis-chart-grid">${cards}</div>
    </section>
  `;
}

function addDominantDummies(rows) {
  return rows.map((row) => ({
    ...row,
    dominant_R: row.dominant_channel === 'R' ? 1 : 0,
    dominant_G: row.dominant_channel === 'G' ? 1 : 0,
    dominant_B: row.dominant_channel === 'B' ? 1 : 0,
  }));
}

function renderDominantChannel(rows) {
  const counts = { R: 0, G: 0, B: 0 };

  rows.forEach((row) => {
    const channel = String(row.dominant_channel || '').toUpperCase();
    if (channel in counts) counts[channel] += 1;
  });

  const maxCount = Math.max(counts.R, counts.G, counts.B, 1);
  const body = Object.entries(counts).map(([channel, count]) => `
    <tr>
      <td>${channel}</td>
      <td>${count}</td>
      <td>${fmt((count / rows.length) * 100, 1)}%</td>
      <td><div class="freq-bar"><span style="width:${(count / maxCount) * 100}%"></span></div></td>
    </tr>
  `).join('');

  return `
    <section class="analysis-block">
      <h3>Частоты доминирующего канала</h3>
      <div class="analysis-table-wrap">
        <table class="analysis-table">
          <thead><tr><th>Канал</th><th>Количество</th><th>Доля</th><th></th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>
  `;
}
