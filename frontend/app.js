const fileInput = document.getElementById('fileInput');
const uploadForm = document.getElementById('uploadForm');
const analyzeBtn = document.getElementById('analyzeBtn');
const statusEl = document.getElementById('status');
const resultEl = document.getElementById('mainResult');
const statisticsEl = document.getElementById('statisticsContent');
const traitNames = { O: 'Открытость', C: 'Добросовестность', E: 'Экстраверсия', A: 'Доброжелательность', N: 'Нейротизм' };
const targets = Object.keys(traitNames).map((key) => key + '_test');
const modelNames = { DummyRegressor: 'Предсказание среднего', LinearRegression: 'Линейная регрессия', Ridge: 'Гребневая регрессия', Lasso: 'Lasso', ElasticNet: 'Elastic Net', DecisionTreeRegressor: 'Дерево решений', RandomForestRegressor: 'Случайный лес', ExtraTreesRegressor: 'Сверхслучайные деревья', GradientBoostingRegressor: 'Градиентный бустинг', HistGradientBoostingRegressor: 'Гистограммный градиентный бустинг', AdaBoostRegressor: 'AdaBoost', BaggingRegressor: 'Бэггинг', KNeighborsRegressor: 'Ближайшие соседи', SVR: 'Метод опорных векторов', MLPRegressor: 'Многослойный перцептрон', XGBRegressor: 'XGBoost', CatBoostRegressor: 'CatBoost', LGBMRegressor: 'LightGBM' };
let currentDatasetId = null;
let currentDatasetInfo = null;
let previewUrl = null;
let busy = false;

function setTheme(theme) {
  document.body.classList.toggle('dark', theme === 'dark');
  document.getElementById('themeToggle').setAttribute('aria-pressed', String(theme === 'dark'));
  document.getElementById('themeLabel').textContent = theme === 'dark' ? 'Тёмная' : 'Светлая';
  try { localStorage.setItem('rgb-theme', theme); } catch {}
}
let savedTheme = 'light';
try { savedTheme = localStorage.getItem('rgb-theme') || 'light'; } catch {}
setTheme(savedTheme);
document.getElementById('themeToggle').addEventListener('click', () => setTheme(document.body.classList.contains('dark') ? 'light' : 'dark'));

document.addEventListener('click', (event) => {
  if (!event.target.closest('[data-show-statistics]')) return;
  document.getElementById('analysisView').hidden = true;
  document.getElementById('statisticsPanel').hidden = false;
  requestAnimationFrame(() => initCorrelationMaps());
  window.scrollTo(0, 0);
});
document.getElementById('backToAnalysis').addEventListener('click', () => {
  document.getElementById('statisticsPanel').hidden = true;
  document.getElementById('analysisView').hidden = false;
  window.scrollTo(0, 0);
});

async function jsonRequest(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || 'Не удалось выполнить запрос. Проверьте, что сервер работает.');
  return data;
}
function prepDescription(settings) {
  const scale = { standard: 'стандартизация', robust: 'масштабирование по медиане и IQR', none: 'без масштабирования' };
  const featureSet = { A: 'A: числовые RGB', B: 'B: числовые и прежние категории', C: 'C: числовые и расширенные категории' };
  return `${featureSet[settings.feature_set] || 'RGB-признаки'} · ${scale[settings.scaling]}; ${settings.encoding === 'onehot' ? 'One-Hot для категорий' : settings.encoding === 'native' ? 'нативные категории CatBoost' : 'категории исключены'}${settings.clip ? '; ограничение выбросов по IQR' : ''}.`;
}
function formatR2(value) {
  if (value < 0 && Math.abs(value) < 0.0005) return value <= -0.000001 ? fmt(value, 6) : '−<0,000001';
  return fmt(value, 3);
}
function renderBest(model, summary) {
  resultEl.innerHTML = `<div class="result-title winner-title"><span class="section-kicker">Обучение завершено</span><h2>${escapeHtml(modelNames[model.name] || model.name)}</h2><p>${escapeHtml(prepDescription(model.settings))}</p></div>
    <div class="compact-kpis"><div><span>MAE · ${model.folds} фолдов</span><strong>${fmt(model.selection_cv_mae, 2)}</strong></div><div><span>В обучающей выборке</span><strong>${model.train_rows}</strong></div><div><span>В тестовой выборке</span><strong>${model.test_rows}</strong></div><div><span>Всего изображений</span><strong>${model.rows_used}</strong></div></div>
    <div class="table-heading"><h3>Независимая тестовая часть</h3><span>${model.test_rows} изображений</span></div>
    <div class="analysis-table-wrap"><table class="analysis-table best-metrics"><thead><tr><th>Шкала</th><th>MAE ↓</th><th>RMSE ↓</th><th>R² ↑</th></tr></thead><tbody>${model.test_metrics.map((row) => `<tr><th><b>${row.trait}</b> ${traitNames[row.trait]}</th><td>${fmt(row.mae, 2)}</td><td>${fmt(row.rmse, 2)}</td><td>${formatR2(row.r2)}</td></tr>`).join('')}</tbody></table></div>
    <div class="result-actions"><button type="button" class="action-button" data-show-statistics>Посмотреть статистику →</button><button type="button" class="action-button" data-open-manual>Другие модели →</button></div>`;
}

function renderPrediction(data, file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  resultEl.innerHTML = `<div class="prediction-layout"><div class="prediction-image"><img class="avatar-preview" alt="Загруженное изображение"></div><div class="prediction-content">
    ${data.prediction ? `<div class="ocean-scores">${Object.entries(data.prediction).map(([trait, value]) => `<article class="ocean-score" data-trait="${trait}"><span><b>${trait}</b> ${traitNames[trait]}</span><strong>${fmt(value, 1)}</strong><div class="score-track" aria-hidden="true"><i style="--score:${Math.max(0, Math.min(100, value))}%"></i></div></article>`).join('')}</div><p class="result-footnote">${escapeHtml(modelNames[data.model.name] || data.model.name)} · шкала опросника 0–100. ${Object.values(data.prediction).some((v) => v < 0 || v > 100) ? 'Часть прогнозов вышла за диапазон шкалы; показаны исходные значения модели.' : ''}${data.model.baseline_selected ? 'Это базовый прогноз среднего, одинаковый для всех изображений.' : ''}</p>` : '<p class="quality-note">Для прогноза загрузите обучающий ZIP с оценками опросника. Эвристика не используется.</p>'}
    </div></div>`;
  resultEl.querySelector('img').src = previewUrl;
}

function statisticsBlock(title, render) {
  const section = document.createElement('section');
  section.className = 'statistics-block';
  const heading = document.createElement('h3'); heading.textContent = title; section.append(heading);
  const body = document.createElement('div'); body.className = 'statistics-body'; body.innerHTML = render(); section.append(body);
  statisticsEl.append(section);
}
function renderStatistics(dataset, label) {
  statisticsEl.querySelectorAll('.correlation-map').forEach(view => view.matrixObserver?.disconnect());
  const rows = dataset.rows;
  const numeric = dataset.features.filter((column) => column !== 'dominant_channel');
  const y = targets.filter((column) => rows.some((row) => Number.isFinite(toFiniteNumber(row[column]))));
  document.getElementById('statisticsCaption').textContent = `${label} · ${rows.length} обработанных изображений · ${dataset.features.length} RGB-признаков`;
  statisticsEl.innerHTML = '';
  if (dataset.summary) {
    const s = dataset.summary;
    statisticsBlock('Проверка и сопоставление датасета', () => `<div class="profile-summary"><div><strong>${s.images_total}</strong><span>изображений в ZIP</span></div><div><strong>${s.matched}</strong><span>сопоставлено с анкетами</span></div><div><strong>${s.excluded_images}</strong><span>исключено из обучения</span></div><div><strong>${s.excluded_csv_rows}</strong><span>строк CSV не использовано</span></div></div><p class="analysis-note">${escapeHtml(s.csv_error || (s.grouped ? 'Разбиения выполняются по participant_id.' : 'Разбиения по изображениям. Если у человека несколько аватарок, добавьте participant_id.'))}</p>${dataset.issues.length ? `<div class="analysis-table-wrap"><table class="analysis-table"><thead><tr><th>Объект</th><th>Причина</th></tr></thead><tbody>${dataset.issues.map((issue) => `<tr><td>${escapeHtml(issue.item)}</td><td>${escapeHtml(issue.reason)}</td></tr>`).join('')}</tbody></table></div>` : '<p class="analysis-note">Все изображения и строки CSV сопоставлены.</p>'}`, true);
  }
  if (!rows.length) { statisticsEl.insertAdjacentHTML('beforeend', '<p class="analysis-note">Нет корректных изображений для статистики.</p>'); return; }
  statisticsBlock('Описательная статистика признаков', () => renderDescribeTable(rows, numeric, 'Числовые RGB-признаки'), rows.length === 1);
  statisticsBlock('Частоты категориальных признаков', () => renderDominantChannel(rows));
  if (rows.length < 2) {
    statisticsEl.insertAdjacentHTML('beforeend', '<p class="analysis-note">Для распределений и корреляций загрузите набор изображений.</p>'); return;
  }
  statisticsBlock('Распределения и гистограммы RGB', () => renderChartGrid(rows, numeric, 'Распределения RGB-признаков'));
  statisticsBlock('Boxplot и выбросы Тьюки · 1,5 IQR', () => renderBoxplot(rows, numeric, 'Распределение и выбросы'));
  statisticsBlock('Корреляции признаков · Pearson и Spearman', () => renderCorrelationHeatmap(rows, numeric, numeric, 'pearson', 'Pearson') + renderCorrelationHeatmap(rows, numeric, numeric, 'spearman', 'Spearman'));
  if (y.length) {
    statisticsBlock('Оценки Big Five · статистика и распределения', () => renderDescribeTable(rows, y, 'Оценки опросника') + renderChartGrid(rows, y, 'Распределения Big Five') + renderBoxplot(rows, y, 'Выбросы в оценках опросника'));
    statisticsBlock('Связь RGB с Big Five', () => renderCorrelationTable(rows, numeric, y, 'pearson', 'Pearson: признаки и цели') + renderCorrelationTable(rows, numeric, y, 'spearman', 'Spearman: признаки и цели'));
  }
  statisticsBlock('Точечные диаграммы', () => renderScatterSection(rows, numeric, y.length ? y : numeric.slice(0, 3)));
  requestAnimationFrame(() => initCorrelationMaps());
}

function setStatus(text, error = false) { statusEl.textContent = text; statusEl.classList.toggle('error', error); }
async function handleDataset(file) {
  const form = new FormData(); form.append('file', file);
  const {job_id} = await jsonRequest('/api/datasets', {method: 'POST', body: form});
  const progress = document.getElementById('jobProgress');
  let job;
  while (true) {
    job = await jsonRequest(`/api/jobs/${job_id}`);
    const match = job.message.match(/(\d+)\s+из\s+(\d+)/);
    if (job.status === 'running' && match && Number(match[2]) > 0) {
      progress.max = Number(match[2]); progress.value = Number(match[1]); progress.hidden = false;
    } else { progress.hidden = true; }
    setStatus(job.message.replace('Извлечение RGB:', 'Извлечение RGB-признаков:'));
    if (job.status !== 'running') break;
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
  let dataset = null;
  try { dataset = await jsonRequest(`/api/jobs/${job_id}/dataset`); } catch {}
  if (dataset && job.result) {
    renderStatistics(dataset, file.name);
    const download = document.getElementById('downloadCsv'); download.href = `/api/jobs/${job_id}/csv`; download.hidden = false;
  }
  if (job.result) { currentDatasetId = job_id; currentDatasetInfo = job.result; renderBest(job.result, dataset.summary); document.getElementById('resultPanel').hidden = false; }
  else {
    resultEl.innerHTML = `<div class="result-title"><span class="section-kicker">Анализ архива</span><h2>Обучение не завершено</h2><p>${escapeHtml(job.message)}</p></div>`;
  }
  setStatus(job.message, job.status === 'failed');
}

uploadForm.addEventListener('submit', async (event) => {
  event.preventDefault(); if (busy || !fileInput.files[0]) return;
  const file = fileInput.files[0]; busy = true; fileInput.disabled = true; analyzeBtn.disabled = true;
  const isZip = file.name.toLowerCase().endsWith('.zip');
  if (!isZip) {
    setStatus('Проверяю наличие обученной модели…');
    try {
      const model = await jsonRequest('/api/model');
      if (!model.available) throw new Error('Нет активной обученной модели. Сначала загрузите датасет с изображениями и результатами опросника.');
    } catch (error) {
      setStatus(error.message, true);
      busy = false; fileInput.disabled = false; analyzeBtn.disabled = false;
      return;
    }
  }
  const priorResult = !document.getElementById('resultPanel').hidden;
  document.getElementById('resultPanel').hidden = false;
  analyzeBtn.textContent = 'Обработка…'; resultEl.setAttribute('aria-busy', 'true');
  setStatus('Обрабатываю файл…');
  resultEl.hidden = true;
  const catArea = document.getElementById('catArea'); catArea.hidden = false; catArea.innerHTML = `<div class="cat-widget" id="catWidget">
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
  document.getElementById('catText').textContent = 'Готовится анализ';
  document.getElementById('jobProgress').hidden = true;
  try {
    if (isZip) await handleDataset(file);
    else {
      const form = new FormData(); form.append('file', file);
      const data = await jsonRequest('/api/predict-image', {method: 'POST', body: form});
      renderPrediction(data, file);

      setStatus(data.prediction ? 'Прогноз и RGB-признаки готовы.' : 'RGB-признаки готовы. Для прогноза нужно обучить модель.');
    }
  } catch (error) { setStatus(error.message, true); if (!priorResult) document.getElementById('resultPanel').hidden = true; }
  finally { document.getElementById('catArea').hidden = true; document.getElementById('jobProgress').hidden = true; resultEl.hidden = false; busy = false; fileInput.disabled = false; analyzeBtn.disabled = false; analyzeBtn.textContent = 'Анализировать'; resultEl.setAttribute('aria-busy', 'false'); }
});
fileInput.addEventListener('change', () => { document.getElementById('uploadText').textContent = fileInput.files[0]?.name || 'Выберите или перетащите файл'; });
const dropzone = document.querySelector('.dropzone');
['dragenter', 'dragover', 'dragleave', 'drop'].forEach((name) => dropzone.addEventListener(name, (event) => {
  event.preventDefault(); dropzone.classList.toggle('dragover', ['dragenter', 'dragover'].includes(name));
}));
dropzone.addEventListener('drop', (event) => {
  if (busy || !event.dataTransfer.files[0]) return;
  const transfer = new DataTransfer(); transfer.items.add(event.dataTransfer.files[0]); fileInput.files = transfer.files;
  fileInput.dispatchEvent(new Event('change'));
});
