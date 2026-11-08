const manualPanel = document.getElementById('manualPanel');
const manualModels = document.getElementById('manualModels');
const manualHistory = document.getElementById('manualHistory');
let manualCatalog = null;
let manualSortAscending = true;
let manualDatasetId = null;
let manualHistoryItems = [];
let manualRefreshEpoch = 0;
let manualDetailId = null;
const manualDescriptions = {
  LinearRegression:'Обычная линейная регрессия', Ridge:'Линейная регрессия с L2-регуляризацией', Lasso:'Линейная регрессия с L1-регуляризацией', ElasticNet:'Сочетание L1 и L2',
  DecisionTreeRegressor:'Одно дерево решений', RandomForestRegressor:'Ансамбль случайных деревьев', ExtraTreesRegressor:'Ансамбль сверхслучайных деревьев', GradientBoostingRegressor:'Последовательный градиентный бустинг', HistGradientBoostingRegressor:'Бустинг на гистограммах', AdaBoostRegressor:'Усиление слабых моделей', BaggingRegressor:'Ансамбль на подвыборках', KNeighborsRegressor:'Поиск похожих наблюдений', SVR:'Регрессия методом опорных векторов', MLPRegressor:'Многослойная нейронная сеть', XGBRegressor:'Градиентный бустинг XGBoost', CatBoostRegressor:'Градиентный бустинг CatBoost', LGBMRegressor:'Градиентный бустинг LightGBM',
};
function fieldMarkup(key, field) {
  const [value, kind, min, max, hint] = field;
  const safe=escapeHtml(key);
  let input;
  if(kind==='boolean') input=`<label class="manual-checkbox"><input type="checkbox" name="param.${safe}" ${value?'checked':''}> Включено</label>`;
  else if(kind==='enum') input=`<select name="param.${safe}">${min.map(option=>`<option ${option===value?'selected':''} value="${escapeHtml(option)}">${escapeHtml(option)}</option>`).join('')}</select>`;
  else input=`<input type="number" name="param.${safe}" value="${value}" min="${min}" max="${max}" step="${kind==='integer'?'1':'any'}" required>`;
  return `<label class="manual-field" ${key==='degree'?'data-degree hidden':key==='one_hot_max_size'?'data-native-param hidden':''}><span>${safe}</span>${input}<small>${escapeHtml(hint)}</small></label>`;
}
function optionsMarkup(catalog) {
  return [...catalog.numeric,...catalog.categorical].map(name=>`<label class="manual-feature"><input type="checkbox" name="feature" value="${escapeHtml(name)}" checked> ${escapeHtml(name)}</label>`).join('');
}
function modelMarkup(model) {
  const disabled = !model.available;
  const paramFields=Object.entries(model.parameters).map(([key,field])=>fieldMarkup(key,field)).join('');
  return `<details class="manual-model" data-model-name="${escapeHtml(model.name)}"><summary><span><strong>${escapeHtml(model.name)}</strong><small>${escapeHtml(manualDescriptions[model.name] || '')}</small></span>${disabled ? '<span class="manual-kind">Библиотека недоступна</span>' : ''}<span class="manual-last"></span></summary>
    ${disabled ? `<p class="analysis-note">Модель недоступна: ${escapeHtml(model.reason || 'библиотека не установлена или не загрузилась')}</p>` : `<form class="manual-form"><h4>Гиперпараметры</h4><div class="manual-grid">${paramFields}</div><div class="manual-form-actions"><button type="reset" class="secondary-btn">Сбросить параметры</button></div>
    <h4>Предобработка данных</h4><div class="manual-grid"><label class="manual-field"><span>Масштабирование</span><select name="scaling"><option value="standard">StandardScaler</option><option value="none">Без масштабирования</option><option value="minmax">MinMaxScaler</option><option value="robust">RobustScaler</option></select><small>Параметры рассчитываются на обучающем фолде.</small></label>
    <label class="manual-field"><span>Пропуски</span><select name="missing"><option value="median">Медиана</option><option value="mean">Среднее</option><option value="constant">Константа</option><option value="none">Без заполнения</option></select><small>Целевые значения не заполняются.</small></label><label class="manual-field"><span>Значение константы</span><input name="constant" type="number" value="0" min="-1000000" max="1000000" step="any"><small>При выборе заполнения константой.</small></label>
    <label class="manual-field"><span>Категории</span><select name="encoding">${model.name==='CatBoostRegressor'?'<option value="native" selected>Нативная обработка CatBoost</option>':''}<option value="onehot">One-Hot</option>${model.name!=='CatBoostRegressor'?'<option value="ordinal">OrdinalEncoder</option>':''}<option value="drop">Исключить</option></select><small>${model.name==='CatBoostRegressor'?'Категории передаются в CatBoost по именам признаков.':'OrdinalEncoder задаёт категориям искусственный порядок.'}</small></label><label class="manual-field"><span>Выбросы</span><select name="outliers"><option value="none">Без обработки</option><option value="quantile">Ограничить по 1–99% квантилям</option><option value="iqr">Ограничить по 1,5 IQR</option></select><small>Границы изучаются только по обучению. Для RobustScaler выберите его выше.</small></label>
    <label class="manual-field"><span>Признаки</span><select name="feature_set"><option value="A">A — числовые RGB</option><option value="B">B — числовые и исходные категории</option><option value="C" selected>C — все RGB-категории</option><option value="manual">Выбрать вручную</option></select><small>Целевые значения не используются как признаки.</small></label></div>
    <div class="manual-feature-list" hidden>${optionsMarkup(manualCatalog)}</div><button type="submit" class="primary-btn manual-submit">Запустить эксперимент</button></form><p class="manual-model-status status" role="status"></p><div class="manual-model-results"></div>`}</details>`;
}
async function openManual() {
  if(!currentDatasetId) return;
  document.getElementById('analysisView').hidden=true;document.getElementById('statisticsPanel').hidden=true;manualPanel.hidden=false;window.scrollTo(0,0);
  try {
    if(!manualCatalog) manualCatalog=await jsonRequest('/api/manual/catalog');
    if(manualDatasetId!==currentDatasetId) { manualDatasetId=currentDatasetId; manualDetailId=null; manualHistoryItems=[]; manualModels.innerHTML=manualCatalog.models.map(modelMarkup).join(''); bindManualForms(); }
    document.getElementById('manualDataset').innerHTML=`<div><b>${currentDatasetInfo.rows_used}</b><span>изображений</span></div><div><b>${manualCatalog.numeric.length+manualCatalog.categorical.length}</b><span>доступных признаков</span></div><div><b>${manualCatalog.numeric.length}</b><span>числовых</span></div><div><b>${manualCatalog.categorical.length}</b><span>категориальных</span></div><div><b>${currentDatasetInfo.train_rows} / ${currentDatasetInfo.test_rows}</b><span>обучение / тест</span></div>`;
    await refreshManualHistory();
  } catch(error) {document.getElementById('manualStatus').textContent=error.message;}
}
document.addEventListener('click',event=>{if(event.target.closest('[data-open-manual]'))openManual();});
document.getElementById('manualBack').addEventListener('click',()=>{manualPanel.hidden=true;document.getElementById('analysisView').hidden=false;window.scrollTo(0,0);});

function bindManualForms() {
  manualModels.querySelectorAll('.manual-form').forEach(form=>{
    const update=()=>{ const manual=form.elements.feature_set.value==='manual';form.querySelector('.manual-feature-list').hidden=!manual;const degree=form.querySelector('[data-degree]');if(degree)degree.hidden=form.elements['param.kernel'].value!=='poly';const native=form.querySelector('[data-native-param]');if(native)native.hidden=form.elements.encoding.value!=='native'; };
    form.addEventListener('change',update);form.addEventListener('reset',()=>setTimeout(update,0));update();
    form.addEventListener('submit',async event=>{
      event.preventDefault(); if(!form.reportValidity())return;
      const card=form.closest('.manual-model'), model=card.dataset.modelName, schema=manualCatalog.models.find(m=>m.name===model), params={};
      for(const [name,field] of Object.entries(schema.parameters)){const el=form.elements['param.'+name];params[name]=field[1]==='boolean'?el.checked:field[1]==='enum'?el.value:Number(el.value);}
      const preprocessing={scaling:form.elements.scaling.value,missing:form.elements.missing.value,constant:Number(form.elements.constant.value),encoding:form.elements.encoding.value,outliers:form.elements.outliers.value,feature_set:form.elements.feature_set.value};
      if(preprocessing.feature_set==='manual')preprocessing.features=[...form.querySelectorAll('[name="feature"]:checked')].map(el=>el.value);
      if(preprocessing.feature_set==='manual'&&!preprocessing.features.length){card.querySelector('.manual-model-status').textContent='Выберите хотя бы один признак.';return;}
      const status=card.querySelector('.manual-model-status'); const button=form.querySelector('.manual-submit');const datasetId=currentDatasetId;let accepted=false;button.disabled=true;status.textContent=`${model}: отправка настроек…`;
      try {
        const response=await jsonRequest('/api/manual',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:datasetId,config:{model,parameters:params,preprocessing}})});accepted=true;
        if(currentDatasetId===datasetId) await refreshManualHistory();
        let item;
        do { item=await jsonRequest('/api/manual/'+response.id);status.textContent=`${model}: ${item.message}`;if(item.status==='running')await new Promise(resolve=>setTimeout(resolve,700)); } while(item.status==='running');
        if(item.status==='failed')throw new Error(item.message);
      }catch(error){status.textContent=error.message;}finally{if(accepted&&currentDatasetId===datasetId) {try{await refreshManualHistory();}catch(error){status.textContent=error.message;}}button.disabled=false;}
    });
  });
}

function metricTable(metrics) {
  return `<div class="analysis-table-wrap"><table class="analysis-table manual-metrics"><thead><tr><th>Шкала</th><th>MAE ↓</th><th>RMSE ↓</th><th>R² ↑</th></tr></thead><tbody>${metrics.map(m=>`<tr><th>${escapeHtml(m.trait)} · ${escapeHtml(traitNames[m.trait])}</th><td>${fmt(m.mae,3)}</td><td>${fmt(m.rmse,3)}</td><td>${formatR2(m.r2)}</td></tr>`).join('')}</tbody></table></div>`;
}
function chartSvg(points,trait,kind) {
  const values=points.map(p=>[p.actual[trait],p.predicted[trait]]).filter(([a,b])=>Number.isFinite(a)&&Number.isFinite(b));
  if(!values.length)return '';
  const w=360,h=180,pad=28;
  if(kind==='scatter') {
    const min=Math.min(...values.flat()),max=Math.max(...values.flat()),range=max-min||1;
    const sx=x=>pad+(x-min)/range*(w-2*pad),sy=x=>h-pad-(x-min)/range*(h-2*pad);
    return `<svg viewBox="0 0 ${w} ${h}" class="manual-chart" role="img" aria-label="Реальные значения и прогноз"><line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${pad}" class="chart-reference"/>${values.map(([a,b])=>`<circle cx="${sx(a)}" cy="${sy(b)}" r="3"/>`).join('')}<text x="${pad}" y="${h-5}">факт →</text><text x="${pad}" y="15">прогноз</text></svg>`;
  }
  if(kind==='series') {
    const min=Math.min(...values.flat()),max=Math.max(...values.flat()),range=max-min||1;
    const series=which=>values.map((v,i)=>`${pad+i/Math.max(1,values.length-1)*(w-2*pad)},${h-pad-(v[which]-min)/range*(h-2*pad)}`).join(' ');
    return `<svg viewBox="0 0 ${w} ${h}" class="manual-chart" role="img" aria-label="Факт и прогноз по объектам"><polyline class="chart-actual" points="${series(0)}"/><polyline class="chart-predicted" points="${series(1)}"/><text x="${pad}" y="15">факт ——— прогноз - - -</text></svg>`;
  }
  const residual=values.map(([a,b])=>b-a),min=Math.min(...residual),max=Math.max(...residual),range=max-min||1,bins=Array(10).fill(0);
  residual.forEach(v=>bins[Math.min(9,Math.floor((v-min)/range*10))]++);const top=Math.max(...bins,1),bw=(w-2*pad)/bins.length;
  return `<svg viewBox="0 0 ${w} ${h}" class="manual-chart" role="img" aria-label="Распределение остатков">${bins.map((n,i)=>`<rect x="${pad+i*bw+2}" y="${h-pad-n/top*(h-2*pad)}" width="${bw-4}" height="${n/top*(h-2*pad)}"/>`).join('')}<text x="${pad}" y="${h-5}">${fmt(min,1)}</text><text x="${w-pad}" y="${h-5}" text-anchor="end">${fmt(max,1)}</text></svg>`;
}
function charts(points) {
  return `<div class="manual-charts">${['O','C','E','A','N'].map((trait,i)=>`<details><summary>${trait} · ${traitNames[trait]}</summary><div class="manual-chart-grid"><article><h5>Факт и прогноз по объектам</h5>${chartSvg(points,i,'series')}</article><article><h5>Факт → прогноз</h5>${chartSvg(points,i,'scatter')}</article><article><h5>Остатки: прогноз − факт</h5>${chartSvg(points,i,'hist')}</article></div></details>`).join('')}</div>`;
}
function resultMarkup(item) {
  const result=item.result;const s=result.settings;const p=s.preprocessing;
  const range=result.feature_count_range || [result.feature_count,result.feature_count];
  const features=range[0]===range[1]?range[0]:`${range[0]}–${range[1]}`;
  return `<article class="manual-run"><div class="manual-run-head"><strong>Запуск · MAE CV ${fmt(result.cv_mae,3)}</strong><span>${fmt(result.seconds,1)} с · ${features} признаков после кодирования по фолдам · ${result.folds} фолдов</span></div>
  <p class="analysis-note">Признаки: ${escapeHtml(p.feature_set)} · Масштабирование: ${escapeHtml(p.scaling)} · Пропуски: ${escapeHtml(p.missing)} · Категории: ${escapeHtml(p.encoding)} · Выбросы: ${escapeHtml(p.outliers)}</p><details class="manual-settings"><summary>Гиперпараметры и признаки</summary><pre>${escapeHtml(JSON.stringify(s,null,2))}</pre></details>
  ${result.warnings?.length?`<p class="analysis-note">Предупреждения: ${result.warnings.map(escapeHtml).join('; ')}</p>`:''}<h4>Кросс-валидация · только обучающая часть</h4>${metricTable(result.cv_metrics)}${charts(result.predictions)}
  <div class="manual-run-actions"><a class="text-action" href="/api/manual/${item.id}/csv?source=cv">Скачать прогнозы CV ↓</a><button type="button" class="secondary-btn" data-final-id="${item.id}" ${item.test_status==='running'?'disabled':''}>Финальная оценка на тесте</button></div>
  <p class="analysis-note">Повторное использование теста для выбора конфигураций приводит к переобучению на тестовую выборку.</p>
  ${item.test_status==='running'?'<p class="analysis-note">Финальная оценка выполняется…</p>':''}${item.test_status==='failed'?`<p class="status error">${escapeHtml(item.test_message)}</p>`:''}
  ${item.test_result?`<h4>Независимая тестовая часть</h4>${metricTable(item.test_result.metrics)}${charts(item.test_result.predictions)}<a class="text-action" href="/api/manual/${item.id}/csv?source=test">Скачать прогнозы теста ↓</a>`:''}</article>`;
}
function experimentDetails(item) {
  const split=item.split||{};
  const metadata=`<p class="analysis-note">Запуск: ${escapeHtml(item.created_at?new Date(item.created_at).toLocaleString('ru-RU'):'—')} · Датасет: ${escapeHtml(item.dataset_id)} · Обучение / тест: ${escapeHtml(split.train_rows??'—')} / ${escapeHtml(split.test_rows??'—')} · Фолды: ${escapeHtml(split.folds??'—')} · ${split.grouped?'Групповое':'По изображениям'} разбиение · seed: ${escapeHtml(split.seed??'—')} · random_state модели: ${escapeHtml(item.random_state??'—')} · Время: ${item.duration_seconds!=null?fmt(item.duration_seconds,1)+' с':'—'}</p><details class="manual-settings"><summary>Разбиение и настройки</summary><pre>${escapeHtml(JSON.stringify({split,config:item.config},null,2))}</pre></details>`;
  if(item.result) return metadata+resultMarkup(item);
  return metadata+`<p class="status ${item.status==='failed'?'error':''}">${escapeHtml(item.message || '')}</p>`;
}
async function refreshManualHistory() {
  const datasetId=currentDatasetId,epoch=++manualRefreshEpoch;
  const list=await jsonRequest('/api/manual?dataset_id='+encodeURIComponent(datasetId));
  if(epoch!==manualRefreshEpoch || datasetId!==currentDatasetId || datasetId!==manualDatasetId) return;
  manualHistoryItems=list;
  for(const card of manualModels.querySelectorAll('.manual-model')) {
    const items=list.filter(item=>item.status==='completed'&&item.result?.settings.model===card.dataset.modelName)
      .sort((a,b)=>(b.completion_order||0)-(a.completion_order||0));
    const target=card.querySelector('.manual-model-results'),latest=items[0],signature=latest?`${latest.id}:${latest.test_status||''}`:'';if(target&&target.dataset.signature!==signature){target.innerHTML=latest?resultMarkup(latest):'';target.dataset.signature=signature;}
    card.querySelector('.manual-last').textContent=items.length?`Последняя MAE: ${fmt(items[0].result.cv_mae,3)}`:'';
  }
  const order=new Map(list.map((item,index)=>[item.id,index+1]));
  const sorted=[...list].sort((a,b)=>{
    const aDone=a.status==='completed'&&a.result,bDone=b.status==='completed'&&b.result;
    if(aDone&&bDone)return manualSortAscending?a.result.cv_mae-b.result.cv_mae:b.result.cv_mae-a.result.cv_mae;
    return aDone===bDone?order.get(a.id)-order.get(b.id):aDone?-1:1;
  });
  const avg=(metrics,key)=>{const values=(metrics||[]).map(x=>x[key]).filter(Number.isFinite);return values.length?fmt(values.reduce((a,b)=>a+b,0)/values.length,3):'—';};
  manualHistory.innerHTML=sorted.length?`<div class="analysis-table-wrap"><table class="analysis-table manual-history-table"><thead><tr><th>№ · Модель и настройки</th><th>Признаки / предобработка</th><th>MAE CV</th><th>RMSE CV</th><th>R² CV</th><th>Статус</th><th>Действия</th></tr></thead><tbody>${sorted.map(item=>{
    const settings=item.result?.settings||item.config||{},p=settings.preprocessing||{},m=item.result?.cv_metrics||[],id=escapeHtml(item.id);
    const when=item.created_at?new Date(item.created_at).toLocaleString('ru-RU'):'';
    const status=item.status==='completed'?'Завершён':item.status==='failed'?'Ошибка':'Выполняется';
    return `<tr><td>${order.get(item.id)} · ${escapeHtml(settings.model||'Модель')}<small>${escapeHtml(when)} · ${id}</small><small>${escapeHtml(JSON.stringify(settings.parameters||{}))}</small></td><td>${escapeHtml(p.feature_set||'—')} / ${escapeHtml(p.scaling||'—')} / ${escapeHtml(p.encoding||'—')} / ${escapeHtml(p.missing||'—')} / ${escapeHtml(p.outliers||'—')}</td><td>${item.result?fmt(item.result.cv_mae,3):'—'}</td><td>${avg(m,'rmse')}</td><td>${avg(m,'r2')}</td><td>${status}${item.status==='failed'?`<small>${escapeHtml(item.message||'')}</small>`:''}</td><td><button type="button" class="secondary-btn" data-repeat-id="${id}">Повторить</button> <button type="button" class="secondary-btn" data-detail-id="${id}">${manualDetailId===item.id?'Скрыть':'Подробнее'}</button></td></tr>`;
  }).join('')}</tbody></table></div>${manualDetailId&&list.some(item=>item.id===manualDetailId)?`<div class="manual-history-details"><h4>Подробности эксперимента</h4>${experimentDetails(list.find(item=>item.id===manualDetailId))}</div>`:''}`:'<p class="analysis-note">Запустите модель, чтобы добавить результат.</p>';
}
function restoreExperiment(item) {
  if(!item || item.dataset_id!==currentDatasetId) throw new Error('Эксперимент относится к другому датасету.');
  const settings=item.result?.settings||item.config,p=settings?.preprocessing||{};
  const catalogOrder=[...manualCatalog.numeric,...manualCatalog.categorical],available=new Set(catalogOrder),numbers=new Set(manualCatalog.numeric),categories=new Set(manualCatalog.categorical);
  if(!settings || !Array.isArray(p.features) || p.features.some(name=>!available.has(name)) || new Set(p.features).size!==p.features.length) throw new Error('Сохранённые признаки несовместимы с текущим датасетом.');
  const expected=p.feature_set==='manual'?catalogOrder.filter(name=>p.features.includes(name)):manualCatalog.feature_sets?.[p.feature_set];
  const effective=p.encoding==='drop'?p.features.filter(name=>numbers.has(name)):p.features;
  if(!expected || JSON.stringify(expected)!==JSON.stringify(p.features) || (p.effective_features && JSON.stringify(effective)!==JSON.stringify(p.effective_features)) || (p.categorical_features && JSON.stringify(effective.filter(name=>categories.has(name)))!==JSON.stringify(p.categorical_features))) throw new Error('Порядок или состав сохранённых признаков несовместим с текущим датасетом.');
  const card=[...manualModels.querySelectorAll('.manual-model')].find(row=>row.dataset.modelName===settings.model);
  const form=card?.querySelector('.manual-form');if(!form)throw new Error('Модель недоступна для повторения.');
  const schema=manualCatalog.models.find(model=>model.name===settings.model);
  for(const [name,field] of Object.entries(schema.parameters)) {
    const input=form.elements['param.'+name],value=settings.parameters?.[name];
    if(value===undefined)throw new Error('Сохранены не все параметры модели.');
    if(field[1]==='boolean')input.checked=value;else {input.value=String(value);if(input.value!==String(value))throw new Error('Сохранённый параметр больше не поддерживается: '+name);}
  }
  for(const name of ['scaling','missing','constant','encoding','outliers','feature_set']) {
    const input=form.elements[name],value=p[name];if(value===undefined)throw new Error('Сохранены не все параметры предобработки.');
    input.value=String(value);if(input.value!==String(value))throw new Error('Сохранённая предобработка больше не поддерживается: '+name);
  }
  const selected=new Set(p.features);form.querySelectorAll('[name="feature"]').forEach(input=>{input.checked=selected.has(input.value);});
  form.dispatchEvent(new Event('change',{bubbles:true}));card.open=true;card.scrollIntoView({behavior:'smooth',block:'start'});
}
async function manualAction(event) {
  const detail=event.target.closest('[data-detail-id]');
  if(detail){manualDetailId=manualDetailId===detail.dataset.detailId?null:detail.dataset.detailId;try{await refreshManualHistory();}catch(error){document.getElementById('manualStatus').textContent=error.message;}return;}
  const repeat=event.target.closest('[data-repeat-id]');
  if(repeat){try{restoreExperiment(manualHistoryItems.find(item=>item.id===repeat.dataset.repeatId));document.getElementById('manualStatus').textContent='Настройки восстановлены. Запустите эксперимент вручную.';}catch(error){document.getElementById('manualStatus').textContent=error.message;}return;}
  const button=event.target.closest('[data-final-id]');if(!button)return;
  const id=button.dataset.finalId,datasetId=currentDatasetId;button.disabled=true;
  try {await jsonRequest('/api/manual/'+id+'/test',{method:'POST'});let item;do{await new Promise(resolve=>setTimeout(resolve,700));item=await jsonRequest('/api/manual/'+id);}while(item.test_status==='running');if(datasetId===currentDatasetId)await refreshManualHistory();}
  catch(error){button.disabled=false;button.insertAdjacentText('afterend',error.message);}
}
manualModels.addEventListener('click',manualAction);
manualHistory.addEventListener('click',manualAction);
document.getElementById('manualSort').addEventListener('click',()=>{manualSortAscending=!manualSortAscending;document.getElementById('manualSort').textContent='Сортировать по MAE '+(manualSortAscending?'↑':'↓');refreshManualHistory();});
