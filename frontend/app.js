const fileInput = document.getElementById('fileInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const preview = document.getElementById('preview');
const statusEl = document.getElementById('status');
const summaryEl = document.getElementById('summary');
const statsGridEl = document.getElementById('statsGrid');
const traitsEl = document.getElementById('traits');
const uploadText = document.getElementById('uploadText');
const dropzone = document.querySelector('.dropzone');
const formatHint = dropzone.querySelector('small');
const themeToggle = document.getElementById('themeToggle');
const themeLabel = document.getElementById('themeLabel');
const zipAnalysisPanel = document.getElementById('zipAnalysisPanel');
const zipAnalysisEl = document.getElementById('zipAnalysis');

const statsPanel = statsGridEl.closest('.panel');
const traitsPanel = traitsEl.closest('.panel');

const oceanOrder = [
  'openness',
  'conscientiousness',
  'extraversion',
  'agreeableness',
  'neuroticism',
];

const traitNames = {
  openness: { letter: 'O', title: 'Открытость' },
  conscientiousness: { letter: 'C', title: 'Добросовестность' },
  extraversion: { letter: 'E', title: 'Экстраверсия' },
  agreeableness: { letter: 'A', title: 'Доброжелательность' },
  neuroticism: { letter: 'N', title: 'Нейротизм' },
};

const statsOrder = [
  'mean_r',
  'mean_g',
  'mean_b',
  'dominant_channel',
  'std_r',
  'std_g',
  'std_b',
  'brightness',
  'contrast',
  'saturation',
  'bright_pixel_ratio',
  'dark_pixel_ratio',
];

const statLabels = {
  mean_r: 'Средний R',
  mean_g: 'Средний G',
  mean_b: 'Средний B',
  dominant_channel: 'Доминирующий канал',
  std_r: 'Разброс R',
  std_g: 'Разброс G',
  std_b: 'Разброс B',
  brightness: 'Яркость',
  contrast: 'Контраст',
  saturation: 'Насыщенность',
  bright_pixel_ratio: 'Светлые пиксели',
  dark_pixel_ratio: 'Тёмные пиксели',
};

const xColumns = [
  'mean_r',
  'mean_g',
  'mean_b',
  'std_r',
  'std_g',
  'std_b',
  'brightness',
  'contrast',
  'saturation',
  'dark_pixel_ratio',
  'bright_pixel_ratio',
];

const modelColumns = [
  'O_model',
  'C_model',
  'E_model',
  'A_model',
  'N_model',
];

const testColumns = [
  'O_test',
  'C_test',
  'E_test',
  'A_test',
  'N_test',
];

function isZip(file) {
  if (!file) return false;
  const name = file.name.toLowerCase();
  return name.endsWith('.zip') || file.type === 'application/zip' || file.type === 'application/x-zip-compressed';
}

function setStatus(text, isError = false) {
  statusEl.textContent = text || '';
  statusEl.classList.toggle('error', Boolean(isError));
}

function applyTheme(theme) {
  const isDark = theme === 'dark';
  document.body.classList.toggle('dark', isDark);
  themeLabel.textContent = isDark ? 'Тёмная' : 'Светлая';
  themeToggle.setAttribute('aria-pressed', isDark ? 'true' : 'false');
  localStorage.setItem('rgb-theme', theme);
}

function hideAnalysisPanels() {
  statsPanel.classList.add('hidden');
  traitsPanel.classList.add('hidden');
  zipAnalysisPanel.classList.add('hidden');
}

function showImagePanels() {
  statsPanel.classList.remove('hidden');
  traitsPanel.classList.remove('hidden');
  zipAnalysisPanel.classList.add('hidden');
}

function showZipAnalysisPanel() {
  statsPanel.classList.add('hidden');
  traitsPanel.classList.add('hidden');
  zipAnalysisPanel.classList.remove('hidden');
}

function resetSummaryText() {
  summaryEl.classList.add('empty');
  summaryEl.classList.remove('cat-summary', 'processing', 'ready');
  summaryEl.textContent = 'Загрузите файл, чтобы увидеть краткий итог анализа.';
}

function resetResultForZip() {
  summaryEl.classList.remove('empty', 'processing', 'ready');
  summaryEl.classList.add('cat-summary');
  summaryEl.innerHTML = `<div class="cat-widget" id="catWidget">
  <div class="cat-scene">
    <div class="cat">
      <div class="cat-ear left"></div>
      <div class="cat-ear right"></div>
      <div class="cat-head">
        <span class="cat-eye left"></span>
        <span class="cat-eye right"></span>
        <span class="cat-nose"></span>
        <span class="cat-mouth"></span>
      </div>
      <div class="cat-body"></div>
      <div class="cat-paw left"></div>
      <div class="cat-paw right"></div>
      <div class="cat-thumb">👍</div>
    </div>
    <div class="cat-laptop">
      <span>&lt;/&gt;</span>
    </div>
  </div>
  <div class="cat-text" id="catText"></div>
</div>`;
}

function handleSelectedFile(file) {
  hideAnalysisPanels();
  zipAnalysisEl.innerHTML = '';

  if (!file) {
    preview.classList.add('hidden');
    preview.removeAttribute('src');
    uploadText.textContent = 'Выбери или перетащи файл';
    if (formatHint) formatHint.hidden = false;
    analyzeBtn.textContent = 'Анализировать';
    resetSummaryText();
    return;
  }

  uploadText.textContent = file.name;
  if (formatHint) formatHint.hidden = true;

  if (isZip(file)) {
    preview.classList.add('hidden');
    preview.removeAttribute('src');
    analyzeBtn.textContent = 'Скачать CSV';
    setStatus('Архив готов к обработке.');
    resetResultForZip();
    return;
  }

  analyzeBtn.textContent = 'Анализировать';
  resetSummaryText();
  const reader = new FileReader();
  reader.onload = (event) => {
    preview.src = event.target.result;
    preview.classList.remove('hidden');
  };
  reader.readAsDataURL(file);
}

function showCsvProcessing() {
  summaryEl.classList.remove('ready');
  summaryEl.classList.add('processing');
  const catText = document.getElementById('catText');

  if (catText) {
    catText.textContent = 'Готовится анализ';
  }
}

function showCsvReady() {
  summaryEl.classList.remove('processing');
  summaryEl.classList.add('ready');
  const catText = document.getElementById('catText');

  if (catText) {
    catText.textContent = 'Готово';
  }
}

function formatValue(key, value) {
  if (value === null || value === undefined || value === '') return '—';

  if (key === 'dominant_channel') {
    return String(value).toUpperCase();
  }

  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);

  if (key === 'saturation') return n.toFixed(3);
  if (key.includes('ratio') || key.includes('share')) return `${Math.round(n * 100)}%`;
  return Number.isInteger(n) ? String(n) : n.toFixed(2);
}

function extractDominantChannel(data) {
  const stats = data?.rgb_statistics || {};
  if (stats.dominant_channel) return stats.dominant_channel;
  if (data?.dominant_channel) return data.dominant_channel;

  const match = String(data?.summary || '').match(/Доминирующий канал:\s*([RGB])/i);
  if (match) return match[1].toUpperCase();

  const r = Number(stats.mean_r);
  const g = Number(stats.mean_g);
  const b = Number(stats.mean_b);
  if ([r, g, b].every(Number.isFinite)) {
    if (g >= r && g >= b) return 'G';
    if (b >= r && b >= g) return 'B';
    return 'R';
  }
  return '—';
}

function renderStats(data) {
  const stats = { ...(data.rgb_statistics || {}) };
  stats.dominant_channel = extractDominantChannel(data);

  statsGridEl.classList.remove('empty');
  statsGridEl.innerHTML = '';

  statsOrder.forEach((key) => {
    const item = document.createElement('article');
    item.className = 'stat-card';
    item.innerHTML = `
      <span class="stat-label">${statLabels[key] || key}</span>
      <strong class="stat-value">${formatValue(key, stats[key])}</strong>
    `;
    statsGridEl.appendChild(item);
  });
}

function renderTraits(scores = {}, explanations = {}) {
  traitsEl.classList.remove('empty');
  traitsEl.innerHTML = '';

  oceanOrder.forEach((key) => {
    if (!(key in scores)) return;

    const value = Math.max(0, Math.min(100, Number(scores[key]) || 0));
    const trait = document.createElement('article');
    trait.className = 'trait-card';
    const traitInfo = traitNames[key] || { letter: key.slice(0, 1).toUpperCase(), title: key };
    trait.innerHTML = `
      <div class="trait-top">
        <span class="trait-name">
          <span class="trait-letter">${traitInfo.letter}</span>
          <span class="trait-title">${traitInfo.title}</span>
        </span>
        <strong class="trait-score">${value.toFixed(1)}%</strong>
      </div>
      <div class="bar" aria-hidden="true"><span style="width: ${value}%"></span></div>
      <p>${explanations[key] || ''}</p>
    `;
    traitsEl.appendChild(trait);
  });
}

async function analyzeImage(file) {
  const formData = new FormData();
  formData.append('file', file);

  analyzeBtn.disabled = true;
  setStatus('Анализ изображения...');

  try {
    const response = await fetch('/api/analyze', { method: 'POST', body: formData });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || data.error || 'Ошибка анализа');
    }

    summaryEl.classList.remove('empty', 'cat-summary', 'processing', 'ready');
    summaryEl.textContent = data.summary || 'Изображение обработано.';
    renderStats(data);
    renderTraits(data.personality_scores || {}, data.personality_explanations || {});
    showImagePanels();
    setStatus('');
  } catch (error) {
    setStatus(error.message || 'Произошла ошибка.', true);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Анализировать';
  }
}

async function analyzeZip(file) {
  const formData = new FormData();
  formData.append('file', file);

  analyzeBtn.disabled = true;
  showCsvProcessing();
  setStatus('Формирую CSV и строю анализ...');

  try {
    const response = await fetch('/api/analyze-zip', { method: 'POST', body: formData });

    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.detail || data.error || 'Ошибка анализа архива');
    }

    const blob = await response.blob();
    const csvText = await blob.text();
    const rows = parseCsv(csvText);

    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'personality_scores.csv';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);

    renderZipAnalysis(rows);
    showZipAnalysisPanel();
    showCsvReady();
    setStatus('CSV скачан, анализ построен.');
  } catch (error) {
    summaryEl.classList.remove('processing');
    setStatus(error.message || 'Произошла ошибка.', true);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Скачать CSV';
  }
}

async function handleAction() {
  const file = fileInput.files[0];
  if (!file) {
    setStatus('Сначала выбери изображение или ZIP-архив.', true);
    return;
  }

  if (isZip(file)) {
    await analyzeZip(file);
    return;
  }

  await analyzeImage(file);
}

function parseCsvLine(line, delimiter = ';') {
  const cells = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    const next = line[i + 1];

    if (ch === '"' && inQuotes && next === '"') {
      current += '"';
      i += 1;
    } else if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === delimiter && !inQuotes) {
      cells.push(current);
      current = '';
    } else {
      current += ch;
    }
  }

  cells.push(current);
  return cells;
}

function parseCsv(text) {
  const lines = text.replace(/\r/g, '').split('\n').filter((line) => line.trim() !== '');
  const usefulLines = lines[0]?.toLowerCase().startsWith('sep=') ? lines.slice(1) : lines;

  if (usefulLines.length < 2) {
    return [];
  }

  const headers = parseCsvLine(usefulLines[0]).map((h) => h.trim());

  return usefulLines.slice(1).map((line) => {
    const values = parseCsvLine(line);
    const row = {};

    headers.forEach((header, index) => {
      const raw = (values[index] || '').trim();
      const normalized = raw.replace(',', '.');
      const numeric = Number(normalized);

      row[header] = raw !== '' && Number.isFinite(numeric) ? numeric : raw;
    });

    return row;
  });
}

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
    values: colColumns.map((colCol) => corr(getNumbers(rows, rowCol), getNumbers(rows, colCol))),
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
              <th>count</th>
              <th>mean</th>
              <th>std</th>
              <th>min</th>
              <th>25%</th>
              <th>median</th>
              <th>75%</th>
              <th>max</th>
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
  return `rgba(0, 120, 255, ${0.12 + abs * 0.46})`;
}

function renderCorrelationHeatmap(rows, rowColumns, colColumns, method, title) {
  const table = correlationTable(rows, rowColumns, colColumns, method);
  const header = colColumns.map((col) => `<th>${escapeHtml(col)}</th>`).join('');
  const body = table.map((row) => `
    <tr>
      <th>${escapeHtml(row.name)}</th>
      ${row.values.map((value) => `<td style="background:${heatColor(value)}">${fmt(value, 2)}</td>`).join('')}
    </tr>
  `).join('');

  return `
    <section class="analysis-block">
      <h3>${escapeHtml(title)}</h3>
      <div class="analysis-table-wrap">
        <table class="analysis-table heatmap-table">
          <thead><tr><th></th>${header}</tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>
  `;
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
      <h3>Частоты dominant_channel</h3>
      <div class="analysis-table-wrap">
        <table class="analysis-table">
          <thead><tr><th>Канал</th><th>Количество</th><th>Доля</th><th></th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>
  `;
}

function renderModelMetrics(rows) {
  const hasTests = hasCompleteTestRows(rows);

  if (!hasTests) {
    return `
      <section class="analysis-block">
        <h3>Метрики MAE / RMSE / R²</h3>
        <p class="analysis-note">В ZIP-анализе нет колонок O_test, C_test, E_test, A_test, N_test, поэтому метрики качества относительно опросника не считаются на сайте. Их можно посчитать после добавления тестовых значений в CSV.</p>
      </section>
    `;
  }

  const body = ['O', 'C', 'E', 'A', 'N'].map((trait) => {
    const pred = getNumbers(rows, `${trait}_model`);
    const real = getNumbers(rows, `${trait}_test`);
    const pairs = rows.map((row) => [Number(row[`${trait}_model`]), Number(row[`${trait}_test`])]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
    const errors = pairs.map(([a, b]) => Math.abs(a - b));
    const squared = pairs.map(([a, b]) => (a - b) ** 2);
    const yMean = mean(pairs.map(([, b]) => b));
    const ssRes = squared.reduce((sum, value) => sum + value, 0);
    const ssTot = pairs.reduce((sum, [, b]) => sum + (b - yMean) ** 2, 0);

    return `
      <tr>
        <td>${trait}</td>
        <td>${fmt(mean(errors))}</td>
        <td>${fmt(Math.sqrt(mean(squared)))}</td>
        <td>${fmt(ssTot === 0 ? NaN : 1 - ssRes / ssTot, 3)}</td>
        <td>${fmt(pearson(pred, real), 3)}</td>
        <td>${fmt(spearman(pred, real), 3)}</td>
      </tr>
    `;
  }).join('');

  return `
    <section class="analysis-block">
      <h3>Метрики качества модели</h3>
      <div class="analysis-table-wrap">
        <table class="analysis-table">
          <thead><tr><th>Шкала</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Pearson</th><th>Spearman</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>
  `;
}


function hasNumericColumn(rows, column) {
  return rows.some((row) => Number.isFinite(toFiniteNumber(row[column])));
}

function hasCompleteTestRows(rows) {
  return rows.some((row) => testColumns.every((col) => Number.isFinite(toFiniteNumber(row[col]))));
}

function getYColumns(rows) {
  return hasCompleteTestRows(rows) ? testColumns : [];
}

function renderErrorDescribeAndHist(rows) {
  const hasTests = hasCompleteTestRows(rows);

  if (!hasTests) {
    return '';
  }

  const errorColumns = ['O_error_abs', 'C_error_abs', 'E_error_abs', 'A_error_abs', 'N_error_abs'];

  rows.forEach((row) => {
    ['O', 'C', 'E', 'A', 'N'].forEach((trait) => {
      const model = toFiniteNumber(row[`${trait}_model`]);
      const test = toFiniteNumber(row[`${trait}_test`]);

      if (Number.isFinite(model) && Number.isFinite(test)) {
        row[`${trait}_error_abs`] = Math.abs(model - test);
      }
    });
  });

  return `
    ${renderDescribeTable(rows, errorColumns, 'Describe: абсолютные ошибки модели')}
    ${renderChartGrid(rows, errorColumns, 'Гистограммы абсолютных ошибок модели')}
    ${renderBoxplot(rows, errorColumns, 'Boxplot абсолютных ошибок модели')}
  `;
}

function solveLinearSystem(matrix, vector) {
  const n = matrix.length;
  const a = matrix.map((row, i) => [...row, vector[i]]);

  for (let col = 0; col < n; col += 1) {
    let pivot = col;

    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) {
        pivot = row;
      }
    }

    if (Math.abs(a[pivot][col]) < 1e-12) {
      a[pivot][col] = 1e-8;
    }

    [a[col], a[pivot]] = [a[pivot], a[col]];

    const divider = a[col][col] || 1e-8;

    for (let j = col; j <= n; j += 1) {
      a[col][j] /= divider;
    }

    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;

      const factor = a[row][col];

      for (let j = col; j <= n; j += 1) {
        a[row][j] -= factor * a[col][j];
      }
    }
  }

  return a.map((row) => row[n]);
}

function linearRegressionFit(xRows, yValues, alpha = 0.5) {
  const n = xRows.length;
  const p = xRows[0].length + 1;
  const xtx = Array.from({ length: p }, () => Array(p).fill(0));
  const xty = Array(p).fill(0);

  for (let i = 0; i < n; i += 1) {
    const row = [1, ...xRows[i]];

    for (let a = 0; a < p; a += 1) {
      xty[a] += row[a] * yValues[i];

      for (let b = 0; b < p; b += 1) {
        xtx[a][b] += row[a] * row[b];
      }
    }
  }

  for (let i = 1; i < p; i += 1) {
    xtx[i][i] += alpha;
  }

  return solveLinearSystem(xtx, xty);
}

function linearRegressionPredict(coefficients, xRow) {
  return coefficients.reduce((sum, coef, index) => {
    if (index === 0) return sum + coef;
    return sum + coef * xRow[index - 1];
  }, 0);
}

function prepareMlRows(rows, xCols, targetCol) {
  const numericRows = rows.map((row) => {
    const x = xCols.map((col) => toFiniteNumber(row[col]));
    const channel = String(row.dominant_channel || '').toUpperCase();
    x.push(channel === 'R' ? 1 : 0);
    x.push(channel === 'G' ? 1 : 0);
    x.push(channel === 'B' ? 1 : 0);

    return {
      x,
      y: toFiniteNumber(row[targetCol]),
    };
  }).filter((row) => row.x.every(Number.isFinite) && Number.isFinite(row.y));

  if (!numericRows.length) {
    return [];
  }

  const p = numericRows[0].x.length;
  const means = Array(p).fill(0);
  const sds = Array(p).fill(0);

  numericRows.forEach((row) => {
    row.x.forEach((value, index) => {
      means[index] += value;
    });
  });

  means.forEach((_, index) => {
    means[index] /= numericRows.length;
  });

  numericRows.forEach((row) => {
    row.x.forEach((value, index) => {
      sds[index] += (value - means[index]) ** 2;
    });
  });

  sds.forEach((_, index) => {
    sds[index] = Math.sqrt(sds[index] / Math.max(1, numericRows.length - 1)) || 1;
  });

  return numericRows.map((row) => ({
    x: row.x.map((value, index) => (value - means[index]) / sds[index]),
    y: row.y,
  }));
}

function kFoldLinearMetrics(rows, xCols, yCols, k = 5) {
  const result = [];

  yCols.forEach((target) => {
    const data = prepareMlRows(rows, xCols, target);

    if (data.length < k || data.length < 10) {
      result.push({ target, model: 'LinearRegression KFold', MAE: NaN, RMSE: NaN, R2: NaN });
      return;
    }

    const predictions = [];
    const trueValues = [];

    for (let fold = 0; fold < k; fold += 1) {
      const train = [];
      const test = [];

      data.forEach((row, index) => {
        if (index % k === fold) {
          test.push(row);
        } else {
          train.push(row);
        }
      });

      const coefficients = linearRegressionFit(train.map((row) => row.x), train.map((row) => row.y));

      test.forEach((row) => {
        predictions.push(linearRegressionPredict(coefficients, row.x));
        trueValues.push(row.y);
      });
    }

    const errors = predictions.map((prediction, index) => Math.abs(prediction - trueValues[index]));
    const squared = predictions.map((prediction, index) => (prediction - trueValues[index]) ** 2);
    const trueMean = mean(trueValues);
    const ssRes = squared.reduce((sum, value) => sum + value, 0);
    const ssTot = trueValues.reduce((sum, value) => sum + (value - trueMean) ** 2, 0);

    result.push({
      target,
      model: 'LinearRegression KFold',
      MAE: mean(errors),
      RMSE: Math.sqrt(mean(squared)),
      R2: ssTot === 0 ? NaN : 1 - ssRes / ssTot,
    });
  });

  return result;
}

function renderKFoldBaseline(rows, xCols, yCols) {
  const hasTests = hasCompleteTestRows(rows);

  if (!hasTests) {
    return `
      <section class="analysis-block">
        <h3>Train/test и Cross Validation</h3>
        <p class="analysis-note">Для KFold-оценки нужны реальные целевые значения O_test, C_test, E_test, A_test, N_test. Положи CSV с результатами теста внутрь ZIP, и этот блок будет построен автоматически.</p>
      </section>
    `;
  }

  const metrics = kFoldLinearMetrics(rows, xCols, yCols);
  const body = metrics.map((row) => `
    <tr>
      <td>${escapeHtml(row.target)}</td>
      <td>${escapeHtml(row.model)}</td>
      <td>${fmt(row.MAE)}</td>
      <td>${fmt(row.RMSE)}</td>
      <td>${fmt(row.R2, 3)}</td>
    </tr>
  `).join('');

  return `
    <section class="analysis-block">
      <h3>Train/test: 5-fold Cross Validation</h3>
      <div class="analysis-table-wrap">
        <table class="analysis-table">
          <thead><tr><th>Цель</th><th>Модель</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>
  `;
}


function renderZipAnalysis(inputRows) {
  let rows = addDominantDummies(inputRows);
  rows = rows.filter((row) => xColumns.some((col) => Number.isFinite(toFiniteNumber(row[col]))));

  if (!rows.length) {
    zipAnalysisEl.innerHTML = `<p class="analysis-note">В архиве не найдено изображений для анализа.</p>`;
    return;
  }

  const availableX = xColumns.filter((col) => col in rows[0]);
  const availableModels = modelColumns.filter((col) => col in rows[0]);
  const hasTests = hasCompleteTestRows(rows);
  const yCols = hasTests ? testColumns : [];
  const corrX = availableX.filter((col) => col in rows[0]);

  if (!hasTests) {
    zipAnalysisEl.innerHTML = `
      <section class="analysis-overview">
        <div class="analysis-kpi">
          <span>Изображений</span>
          <strong>${rows.length}</strong>
        </div>
        <div class="analysis-kpi">
          <span>RGB-признаков X</span>
          <strong>${availableX.length + 3}</strong>
        </div>

      </section>

      ${renderDescribeTable(rows, availableX, 'Describe: RGB-признаки X')}
      ${renderDominantChannel(rows)}
      ${renderChartGrid(rows, availableX.slice(0, 11), 'Гистограммы RGB-признаков X')}
      ${renderBoxplot(rows, availableX.slice(0, 11), 'Boxplot RGB-признаков X')}
      ${renderCorrelationHeatmap(rows, corrX, corrX, 'pearson', 'Pearson: X на X')}
      ${renderCorrelationHeatmap(rows, corrX, corrX, 'spearman', 'Spearman: X на X')}
    `;
    return;
  }

  zipAnalysisEl.innerHTML = `
    <section class="analysis-overview">
      <div class="analysis-kpi">
        <span>Изображений</span>
        <strong>${rows.length}</strong>
      </div>
      <div class="analysis-kpi">
        <span>RGB-признаков X</span>
        <strong>${availableX.length + 3}</strong>
      </div>
      <div class="analysis-kpi">
        <span>Целевые y из теста</span>
        <strong>${yCols.length}</strong>
      </div>
    </section>

    ${renderDescribeTable(rows, availableX, 'Describe: RGB-признаки X')}
    ${renderDescribeTable(rows, yCols, 'Describe: реальные значения y')}
    ${renderDominantChannel(rows)}
    ${renderChartGrid(rows, availableX.slice(0, 11), 'Гистограммы RGB-признаков X')}
    ${renderChartGrid(rows, yCols, 'Гистограммы реальных шкал OCEAN')}
    ${renderBoxplot(rows, availableX.slice(0, 11), 'Boxplot RGB-признаков X')}
    ${renderBoxplot(rows, yCols, 'Boxplot реальных шкал OCEAN')}
    ${renderErrorDescribeAndHist(rows)}
    ${renderCorrelationHeatmap(rows, corrX, corrX, 'pearson', 'Pearson: X на X')}
    ${renderCorrelationHeatmap(rows, corrX, yCols, 'pearson', 'Pearson: X на y')}
    ${renderCorrelationHeatmap(rows, corrX, yCols, 'spearman', 'Spearman: X на y')}
    ${renderCorrelationHeatmap(rows, yCols, yCols, 'pearson', 'Pearson: y на y')}
    ${renderCorrelationHeatmap(rows, yCols, yCols, 'spearman', 'Spearman: y на y')}
    ${availableModels.length ? renderCorrelationHeatmap(rows, availableModels, yCols, 'pearson', 'Pearson: model на y') : ''}
    ${availableModels.length ? renderCorrelationHeatmap(rows, availableModels, yCols, 'spearman', 'Spearman: model на y') : ''}
    ${renderScatterSection(rows, availableX, yCols)}
    ${renderModelMetrics(rows)}
    ${renderKFoldBaseline(rows, availableX, testColumns)}
  `;
}

fileInput.addEventListener('change', () => {
  handleSelectedFile(fileInput.files[0]);
  if (!isZip(fileInput.files[0])) setStatus('');
});

analyzeBtn.addEventListener('click', handleAction);

themeToggle.addEventListener('click', () => {
  document.body.classList.add('no-theme-transition');
  applyTheme(document.body.classList.contains('dark') ? 'light' : 'dark');

  window.setTimeout(() => {
    document.body.classList.remove('no-theme-transition');
  }, 120);
});

['dragenter', 'dragover'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add('dragover');
  });
});

['dragleave', 'drop'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove('dragover');
  });
});

dropzone.addEventListener('drop', (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;

  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;
  handleSelectedFile(file);
});

window.__rgbAnalyzerVersion = 'boxplot-outliers-v1';
applyTheme(localStorage.getItem('rgb-theme') || 'light');
hideAnalysisPanels();
