import {useEffect, useMemo, useRef, useState} from 'react';
import {photoForm, post} from './api.js';
import {ComparisonCharts, ExperimentDetails, FitModel, LearningChart, Segments, SplitSelector} from './Charts.jsx';
import {approaches, comparisonRows, depthNames, displayModelName, fmt, formatMetric, isNeuralApproach, metricNames, metricsFor, networkDescription, scoresFor, traits} from './report.js';

function ProcessingCat({ready,stage,progress}) {
  return <div className={`working ${ready ? 'is-ready' : ''}`} role="status">
    <div className="cat-scene" aria-hidden="true">
      <div className="cat">
        <span className="cat-ear left"/><span className="cat-ear right"/>
        <div className="cat-head">
          <span className="cat-eye left"/><span className="cat-eye right"/>
          <span className="cat-nose"/><span className="cat-mouth"/>
        </div>
        <span className="cat-body"/>
        <span className="cat-paw left"/><span className="cat-paw right"/>
        <span className="cat-thumb">👍</span>
      </div>
      <div className="cat-laptop"><span>&lt;/&gt;</span></div>
    </div>
    <div className="working-content">
      <div className="working-label">
        <strong>{ready ? 'Готово' : stage}</strong>
        {Number.isFinite(progress) && <span>{progress}%</span>}
      </div>
      {!ready && <progress max="100" value={progress ?? undefined} aria-label="Ход обработки"/>}
    </div>
  </div>;
}

const comparisonViews = {overview:'Общее', ...approaches};
function ComparisonTable({rows,view,selection,selected,onSelect}) {
  const overview = view==='overview';
  const neural = isNeuralApproach(view);
  const showModel = !neural;
  const heading = overview ? 'Подход' : neural ? 'Архитектура' : 'Представление';
  return <div className="table-scroll"><table className={`data-table comparison-table ${onSelect ? 'has-details' : ''}`}>
    <thead><tr>
      <th scope="col">{heading}</th>
      <th scope="col" className="comparison-description">Краткое описание</th>
      {showModel && <th scope="col" className="comparison-model">Модель</th>}
      {Object.entries(metricNames).map(([key,label])=><th key={key} scope="col">{label}</th>)}
      <th scope="col">Время</th>
      {onSelect && <th scope="col">Подробнее</th>}
    </tr></thead>
    <tbody>{rows.map(({key,family,label,winner,candidates})=>{
      const scores = scoresFor(winner,selection);
      const attempt = winner || (candidates.length===1 ? candidates[0] : null);
      const error = attempt?.error || (!winner && candidates.some(row=>row.error) && 'Ошибка обучения');
      const expanded = selected===key;
      const initialization = attempt?.initialization;
      const trainingTime = initialization?.mode === 'warm_start'
        ? `Decoder · ${fmt(initialization.source_training_seconds,2)} с · Fine-tuning · ${fmt(initialization.fine_tuning_seconds,2)} с · Всего обучение · ${fmt(initialization.combined_training_seconds,2)} с`
        : undefined;
      return <tr key={key} data-approach={family} data-experiment={winner?.id}>
        <th scope="row">{label}{error && <small className="comparison-error">{displayModelName(error)}</small>}</th>
        <td className="comparison-description">
          {networkDescription(attempt) || 'Недоступно'}
        </td>
        {showModel && <td className="comparison-model" data-label="Модель">{displayModelName(winner?.name) || '—'}</td>}
        {Object.entries(metricNames).map(([metric,title])=><td key={metric} data-label={title}>
          {formatMetric(scores[metric],metric)}
        </td>)}
        <td className="comparison-time" data-label="Время" title={trainingTime}>{Number.isFinite(attempt?.seconds) ?
          (attempt.seconds>0 && attempt.seconds<.01 ? '<0,01 с' : `${fmt(attempt.seconds,2)} с`) : '—'}</td>
        {onSelect && <td className="comparison-action">
          {candidates.length>0 && <button type="button" className="btn small details-toggle" aria-expanded={expanded}
            onClick={()=>onSelect(expanded ? '' : key)}>{expanded ? 'Скрыть' : 'Подробнее'}</button>}
        </td>}
      </tr>;
    })}</tbody>
  </table></div>;
}

function ComparisonDetails({active,selection,jobId,...fitProps}) {
  const {winner,candidates,label} = active;
  const [candidate,setCandidate] = useState(winner?.id || candidates[0]?.id);
  const chosen = candidates.find(row=>row.id===candidate);
  return <div>
    {candidates.length>1 && <label className="inline-field">Конфигурация
      <select value={candidate} onChange={event=>setCandidate(event.target.value)}>
        {candidates.map(row=><option key={row.id} value={row.id}>
          {row.method_label!==label && !isNeuralApproach(active.family) ? row.method_label+' · ' : ''}
          {displayModelName(row.name)}{row.error ? ' · ошибка' : ''}
        </option>)}
      </select>
    </label>}
    {chosen && <ExperimentDetails key={chosen.id} row={chosen} selection={selection} jobId={jobId} rowId={chosen.id}>
      {!chosen.error && <FitModel jobId={jobId} rowId={chosen.id} {...fitProps}/>}
    </ExperimentDetails>}
  </div>;
}

const regressorNames = {RandomForestRegressor:'Random Forest', ExtraTreesRegressor:'Extra Trees',
  GradientBoostingRegressor:'Gradient Boosting', CatBoostRegressor:'CatBoost', XGBRegressor:'XGBoost'};

function Comparison({dataset,view,setView,selection,setSelection,...fitProps}) {
  const {id,report} = dataset;
  const {overview,byApproach,baseline} = useMemo(()=>comparisonRows(report.experiments),[report]);
  const [selected,setSelected] = useState('');
  const [metric,setMetric] = useState('mae');
  const isOverview = view==='overview';
  const rows = isOverview ? overview : byApproach[view];
  const active = rows.find(row=>row.key===selected);
  const baselineScores = scoresFor(baseline,selection);
  const tabular = view==='heuristic' || view==='color_parameterization';

  return <>
    <section className="section surface results" aria-labelledby="results-heading">
      <div className="section-heading">
        <h2 id="results-heading">Сравнение подходов</h2>
        <a className="btn small" href={dataset.excelUrl} download>Скачать Excel</a>
      </div>
      <div className="comparison-controls">
        <Segments label="Подходы" options={comparisonViews} value={view}
          onChange={next=>{if (next!==view) {setView(next);setSelected('');}}}/>
        <SplitSelector value={selection} onChange={setSelection}/>
      </div>
      {isOverview && report.conflicting_participants>0 &&
        <p className="caption">Участники исключены из-за расхождений в оценках OCEAN · {report.conflicting_participants}</p>}
      {report.cohort_warning && (isOverview || view==='lstm' || view==='transformer') && <p className="caption">{report.cohort_warning}</p>}
      {tabular && <p className="caption">Модели · {report.regressors.map(name=>regressorNames[name] || name).join(', ')}</p>}
      {rows.length>0
        ? <ComparisonTable rows={rows} view={view} selection={selection} selected={selected} onSelect={setSelected}/>
        : <p className="caption">Для этого подхода нет результатов.</p>}
      {isOverview && <div className="baseline">
        <strong>DummyRegressor</strong>
        {metricsFor(baseline,selection) ? <><span className="caption">Предсказание медианы</span><span>MAE {fmt(baselineScores.mae)}</span>
          <span>RMSE {fmt(baselineScores.rmse)}</span><span>R² {formatMetric(baselineScores.r2,'r2')}</span></>
          : <span className="caption" title={baseline?.error}>Ориентир недоступен</span>}
      </div>}
      {active && <ComparisonDetails key={active.key} active={active} selection={selection} jobId={id} {...fitProps}/>}
    </section>
    <ComparisonCharts key={view} rows={rows} baseline={baseline} metric={metric} selection={selection} onMetric={setMetric} view={view}/>
    <section className="section surface" aria-labelledby="learning-heading">
      <h2 id="learning-heading">Кривые MAE</h2>
      {rows.map(({key,winner:row,label,tone})=>{
        const subtitle = row && [...new Set([row.method_label,displayModelName(row.name)])]
          .filter(text=>text && text!==label).join(' · ');
        return <LearningChart key={view+':'+key} jobId={id} row={row} label={label} tone={tone} subtitle={subtitle}/>;
      })}
    </section>
  </>;
}

function PhotoResult({file,result,onStatistics,onComparison}) {
  const [url,setUrl] = useState('');
  const [mode,setMode] = useState('');
  const [opacity,setOpacity] = useState(65);
  const [preview,setPreview] = useState(null);
  const [status,setStatus] = useState('');
  const cache = useRef(new Map());

  useEffect(()=>{
    const source=URL.createObjectURL(file);
    setUrl(source);
    return ()=>URL.revokeObjectURL(source);
  },[file]);

  useEffect(()=>{
    setPreview(null);
    setStatus('');
    if (!mode) return;
    const saved=cache.current.get(mode);
    if (saved) {setPreview(saved);return;}
    const controller=new AbortController();
    setStatus('Вычисляю карту глубины…');
    post('/api/depth-preview',photoForm(file,{method:mode}),controller.signal)
      .then(data=>{cache.current.set(mode,data);setPreview(data);setStatus('');})
      .catch(error=>{if(error.name!=='AbortError') setStatus(error.message);});
    return ()=>controller.abort();
  },[file,mode]);

  return <section className="section surface" aria-labelledby="photo-heading">
    <div className="section-heading"><h2 id="photo-heading">Результат анализа</h2></div>
    <div className="photo-layout">
      <figure className="photo-figure">
        {url && <img src={url} alt="Загруженное изображение"/>}
        {preview && <img className="depth-overlay" src={`data:image/png;base64,${preview.png}`}
          style={{opacity: opacity/100}} alt={preview.depth.label}/>}
      </figure>
      <div className="photo-details">
        {result.prediction ? <>
          <ul className="scores">{Object.entries(traits).map(([trait,name])=>{
            const value=result.prediction[trait];
            return <li key={trait}><b>{trait}</b><span>{name}</span><strong>{fmt(value,1)}</strong>
              <span className="score-track"><i style={{width:`${Math.max(0,Math.min(100,value))}%`}}/></span>
            </li>;
          })}</ul>
          <p className="caption">{displayModelName(result.model.name)} · {displayModelName(result.message)}</p>
        </> : <p className="caption">Признаки RGBD готовы. Для прогноза выберите обученную модель перед анализом.</p>}
        <div className="depth-controls">
          <label>Просмотр <select aria-label="Просмотр" value={mode} onChange={e=>setMode(e.target.value)}>
            <option value="">Исходное RGB</option>
            {Object.entries(depthNames).map(([key,label])=><option key={key} value={key}>{label}</option>)}
          </select></label>
          {mode && <label>Непрозрачность карты <input type="range" value={opacity}
            onChange={e=>setOpacity(Number(e.target.value))} min="0" max="100"/></label>}
        </div>
        {status && <p className="caption" role="status">{status}</p>}
        {preview && <p className="caption">Относительная глубина · 0 — далеко, 1 — близко</p>}
      </div>
    </div>
    <div className="action-row result-links">
      {onStatistics && <button type="button" className="btn" onClick={onStatistics}>Посмотреть статистику</button>}
      {onComparison && <button type="button" className="btn" onClick={onComparison}>К сравнению подходов</button>}
    </div>
  </section>;
}

export function Analysis({dataset,datasetName,job,jobPending,jobError,startJob,setStatistics,
                          view,setView,selection,setSelection,navigate,models,refreshModels,modelBusy,setModelBusy}) {
  const [files,setFiles] = useState([]);
  const [offsets,setOffsets] = useState([]);
  const file = files[0];
  const [submitting,setSubmitting] = useState(false);
  const busy = submitting || jobPending;
  const [ready,setReady] = useState(false);
  const [dragging,setDragging] = useState(false);
  const [modelId,setModelId] = useState('');
  const [status,setStatus] = useState('');
  const [error,setError] = useState('');
  const [shown,setShown] = useState('zip');
  const [photo,setPhoto] = useState(null);
  const input = useRef(null);
  const zip = Boolean(file?.name.toLowerCase().endsWith('.zip'));
  const revision = useRef(0);
  const model = models.find(row=>row.model_version===modelId);
  const needsDates = model?.temporal && (files.length>1 || model.requires_single_date);

  useEffect(()=>{
    if (job?.status==='completed') setReady(true);
  },[job?.id,job?.status]);

  useEffect(()=>{
    if (!ready) return;
    const timer=setTimeout(()=>setReady(false),1250);
    return ()=>clearTimeout(timer);
  },[ready]);

  function choose(next) {
    const selected = Array.from(next);
    if (!selected.length || busy) return;
    if (selected.length>100 || (selected.length>1 && selected.some(item=>item.name.toLowerCase().endsWith('.zip')))) {
      setError('Выберите один ZIP или до 100 фотографий одного участника.');
      return;
    }
    setFiles(selected);
    setOffsets(selected.map(()=> ''));
    setError('');
    setReady(false);
  }

  async function submit(event) {
    event.preventDefault();
    if (!file || busy || modelBusy) return;
    setSubmitting(true);
    setReady(false);
    setError('');
    setStatus(zip ? 'Проверка архива…' : 'Анализ изображения…');
    try {
      if (zip) {
        const {job_id}=await post('/api/datasets',photoForm(file));
        startJob(job_id,file.name);
        setShown('zip');
      } else if (files.length>1) {
        if (!modelId) throw new Error('Для нескольких фотографий выберите обученную модель.');
        const form = new FormData();
        form.append('model_id',modelId);
        files.forEach((item,index)=>{form.append('files',item);if (needsDates) form.append('diff_dates',offsets[index]);});
        const result=await post('/api/predict-history',form);
        setPhoto({result,file,id:++revision.current});
        setShown('photo');
      } else {
        const result=await post('/api/predict-image',photoForm(file,{model_id:modelId,...(needsDates ? {diff_date:offsets[0]} : {})}));
        setPhoto({result,file,id:++revision.current});
        setStatistics({rows:[result.features],features:result.feature_columns,label:file.name});
        setShown('photo');
      }
      setStatus('');
      if (!zip) setReady(true);
    } catch (cause) {
      setError(cause.message);
      setStatus('');
    } finally { setSubmitting(false); }
  }

  const message = error || (shown==='zip' ? jobError || (job?.status==='failed' ? displayModelName(job.message) : '') : '');
  return <>
    <div className="analysis-home">
      <div className="hero-lines" aria-hidden="true"><i/><i/><i/></div>
      <div className="page-intro hero">
        <h1>Анализ аватарок <span>по цвету и глубине</span></h1>
        <p>Загрузите фотографию или датасет, чтобы изучить цветовые признаки и сравнить модели прогноза Big Five.</p>
      </div>
      <form onSubmit={submit} className="section surface upload" aria-label="Анализ изображения или ZIP">
        <input ref={input} hidden type="file" multiple accept="image/*,.zip,application/zip" disabled={busy}
          onChange={e=>{choose(e.currentTarget.files);e.currentTarget.value='';}}/>
        <button type="button" className={`drop-area ${dragging ? 'dragging' : ''}`}
          disabled={busy} onClick={()=>input.current.click()}
          onDragOver={event=>{event.preventDefault();if (!busy) setDragging(true);}}
          onDragLeave={()=>setDragging(false)}
          onDrop={event=>{event.preventDefault();setDragging(false);choose(event.dataTransfer.files);}}>
          <span className="file-icon" aria-hidden="true">+</span>
          <strong>{files.length>1 ? `${files.length} фотографий` : file?.name || datasetName || 'Выберите изображение или ZIP'}</strong>
          <span className="drop-hint">{file ? 'Нажмите или перетащите другой файл, чтобы заменить' : 'Нажмите или перетащите файл сюда'}</span>
          {!file && <small>PNG, JPG, WEBP · ZIP с изображениями и CSV</small>}
        </button>
        <div className="action-row upload-actions">
          {file && !zip && models.length>0 && <label className="inline-field">Модель для прогноза
            <select aria-label="Модель для прогноза" value={modelId} disabled={busy} onChange={e=>setModelId(e.target.value)}>
              <option value="">Только статистика RGBD</option>
              {models.map(model=><option key={model.model_version} value={model.model_version}>
                {displayModelName(model.name)} · {model.method_label}
              </option>)}
            </select></label>}
          {needsDates && !zip && files.length>0 && <fieldset className="history-offsets" disabled={busy}>
            <legend>diff_date для каждого фото, в секундах</legend>
            <p className="caption">Укажите абсолютную разницу между временем публикации фото и прохождением теста.</p>
            {files.map((item,index)=><label className="inline-field" key={index}>
              <span>{item.name}</span><input type="number" min="0" step="any" required
                value={offsets[index]} onChange={e=>setOffsets(old=>old.map((seconds,i)=>i===index ? e.target.value : seconds))}/>
            </label>)}
          </fieldset>}
          {files.length>1 && !modelId && <p className="caption">Выберите обученную модель для нескольких фотографий.</p>}
          <button className="btn primary" type="submit" disabled={!file || busy || modelBusy || (files.length>1 && !modelId)}>
            {busy ? 'Обработка…' : 'Анализировать'} <span aria-hidden="true">→</span>
          </button>
        </div>
        {(busy || ready) && <ProcessingCat ready={!busy && ready}
          stage={jobPending ? displayModelName(job?.message) || 'Восстановление анализа…' : status}
          progress={jobPending && Number.isFinite(job?.progress) ? job.progress : null}/>}
        {message && <p className="error" role="alert">{message}</p>}
      </form>
    </div>
    {shown==='zip' && dataset?.report &&
      <Comparison key={dataset.id} {...{dataset,view,setView,selection,setSelection,refreshModels,modelBusy,setModelBusy}}/>}
    {shown==='photo' && photo && <PhotoResult key={photo.id} {...photo}
      onStatistics={photo.result.features ? ()=>navigate('statistics') : null}
      onComparison={dataset?.report ? ()=>{setStatistics(null);setShown('zip');} : null}/>}
  </>;
}
