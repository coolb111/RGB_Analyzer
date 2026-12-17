export const approaches = {
  heuristic: 'Эвристика', color_parameterization: 'Математика', cnn: 'CNN', lstm: 'LSTM', transformer: 'Transformer',
};
export const depthNames = {anything: 'Depth Anything V2 Small', midas: 'MiDaS Small'};
export const traits = {O: 'Открытость', C: 'Добросовестность', E: 'Экстраверсия', A: 'Доброжелательность', N: 'Нейротизм'};
export const splitNames = {train:'Train', validation:'Validation', test:'Test'};
export const metricNames = {mae: 'MAE', rmse: 'RMSE', r2: 'R²'};
export const headNames = {
  linear: 'Linear', features_gradient: 'Признаки → Gradient Boosting',
  features_catboost: 'Признаки → CatBoost', residual_gradient: 'Linear + Gradient Boosting', residual_catboost: 'Linear + CatBoost',
};
const numberFormat = new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 3});

export function fmt(value, digits = 3) {
  if (!Number.isFinite(value)) return '—';
  if (digits === 3) return numberFormat.format(value);
  return value.toLocaleString('ru-RU', {maximumFractionDigits: digits});
}

export function formatMetric(value, key) {
  if (key === 'r2' && value < 0 && value > -.0005) return value > -.000001 ? '−<0,000001' : fmt(value, 6);
  return fmt(value);
}

function averageMetrics(metrics = []) {
  return Object.fromEntries(Object.keys(metricNames).map(key => {
    const values = metrics.map(row => row[key]).filter(Number.isFinite);
    return [key, values.length ? values.reduce((a, b) => a + b, 0) / values.length : null];
  }));
}

export function metricsFor(row, selection) {
  return row?.error ? undefined : row?.metrics?.[selection];
}

export function scoresFor(row, selection) {
  return averageMetrics(metricsFor(row, selection));
}

function bestConfiguration(candidates) {
  let best = null;
  let lowest = Infinity;
  for (const row of candidates) {
    const mae = scoresFor(row, 'validation').mae;
    if (Number.isFinite(mae) && mae < lowest) {
      best = row;
      lowest = mae;
    }
  }
  return best;
}
export const isNeuralApproach = family => ['cnn', 'lstm', 'transformer'].includes(family);
const approachTones = {heuristic:0, color_parameterization:1, cnn:2, lstm:3, transformer:15};
export const networkTone = row => row.family === 'transformer' ? approachTones.transformer
  : row.settings?.model === 'LSTM' ? approachTones.lstm : approachTones.cnn;

export const displayModelName = value => typeof value === 'string'
  ? value.replace(/Frozen (?=DINOv2|Decoder)/g, '') : value;

export function comparisonRows(experiments) {
  const overview = [];
  const byApproach = {};
  for (const [family, label] of Object.entries(approaches)) {
    const candidates = experiments.filter(row => row.family === family && displayModelName(row.name) !== 'DINOv2 + Mean Pooling');
    const tone = approachTones[family];
    const winner = bestConfiguration(candidates);
    overview.push({key:family, family, label, winner, candidates, tone});
    if (isNeuralApproach(family)) {
      byApproach[family] = candidates.map(row=>({
        key:row.id, family, label:displayModelName(row.name), winner:row.error ? null : row, candidates:[row],
        tone:row.settings?.boosting || row.name==='CNN + CatBoost' ? 7 : tone,
      }));
      continue;
    }
    const groups = new Map();
    for (const row of candidates) {
      const key = row.representation;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    }
    let nextTone = 5;
    byApproach[family] = Array.from(groups, ([key, rows]) => ({
      key, family, label:rows[0].method_label, winner:bestConfiguration(rows), candidates:rows,
      tone: rows.includes(winner) ? tone : nextTone++,
    }));
  }
  return {overview, byApproach, baseline:experiments.find(row => row.family === 'baseline')};
}

const representationDescriptions = {
  rgb_hard: 'Цветовые и глубинные статистики с фиксированными порогами',
  rgb_soft: 'Цветовые и глубинные статистики с плавными переходами порогов',
  linear: 'Распределение яркостной проекции цвета и статистики глубины',
  bezier: 'Распределение проекций цвета на кривую и статистики глубины',
  polar: 'Распределения радиуса и угла цвета со статистиками глубины',
  cylindrical: 'Распределения радиуса, угла и синего канала со статистиками глубины',
  spherical_angles: 'Распределения углов цвета со статистиками глубины',
  rgbd_distance: 'Распределение расстояния в пространстве цвета и глубины',
  rgbd_morton: 'Координаты цвета и глубины вдоль кривой Мортона',
  rgbd_hilbert: 'Координаты цвета и глубины вдоль кривой Гильберта',
};

export function networkDescription(row) {
  if (!row) return undefined;
  if (row.family === 'transformer') {
    const model = row.settings?.model || row.name;
    const parameters = row.settings?.parameters;
    if (!parameters) return undefined;
    const multi = model?.includes('Multi-Feature');
    const inputs = [
      parameters.visual && 'DINOv2 Patch', parameters.rgb && 'RGB',
      parameters.depth_cnn && 'Depth CNN', parameters.depth_stats && 'статистики глубины',
    ].filter(Boolean);
    const groups = Number(Boolean(parameters.visual)) + Number(Boolean(parameters.rgb)) +
      Number(Boolean(parameters.depth_cnn || parameters.depth_stats));
    const parts = model === 'CNN + Transformer Encoder' ? ['RGBD']
      : multi ? ['Multi-Feature', `ветвей ${groups}`]
      : [inputs.join(' + ') || 'DINOv2'];
    if (Number.isFinite(parameters.d_model)) parts.push(`d_model ${parameters.d_model}`);
    if (Number.isFinite(parameters.nhead)) parts.push(`голов ${parameters.nhead}`);
    if (Number.isFinite(parameters.encoder_layers)) parts.push(`Encoder ×${parameters.encoder_layers}`);
    if (Number.isFinite(parameters.decoder_layers)) parts.push(`Decoder ×${parameters.decoder_layers}`);
    if (Number.isFinite(parameters.unfrozen_blocks)) {
      const count = parameters.unfrozen_blocks;
      const unit = count === 1 ? 'блок' : count >= 2 && count <= 4 ? 'блока' : 'блоков';
      parts.push(`FT ${count} ${unit}`);
    }
    return parts.join(' · ');
  }
  if (row.family === 'cnn') {
    return row.settings?.boosting || row.name === 'CNN + CatBoost'
      ? 'Усреднение признаков фотографий с коррекцией прогноза бустингом'
      : 'Усреднение локальных признаков фотографий для прогноза участника';
  }
  if (row.family === 'lstm') {
    return row.settings?.parameters?.bidirectional || row.name === 'Двунаправленная LSTM'
      ? 'Анализ последовательности фотографий в двух направлениях'
      : 'Анализ последовательности фотографий участника';
  }
  const representation = row.representation || row.settings?.representation;
  const method = representation?.split(':')[0];
  if (method?.startsWith('helix_')) {
    return 'Проекция цвета на винтовую кривую и статистики глубины';
  }
  return representationDescriptions[method] || row.method_label;
}
