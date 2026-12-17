import {useEffect, useId, useRef, useState} from 'react';
import {createPortal} from 'react-dom';
import {displayModelName, fmt, formatMetric, headNames, isNeuralApproach, metricNames, metricsFor, networkTone, scoresFor, splitNames, traits} from './report.js';
import {post, request, waitFor} from './api.js';

function MetricsTable({metrics}) {
  return <div className="table-scroll"><table className="data-table">
    <thead><tr><th scope="col">Шкала</th>{Object.entries(metricNames).map(([key,label]) =>
      <th key={key} scope="col">{label}</th>)}</tr></thead>
    <tbody>{metrics.map(row => <tr key={row.trait}>
      <th scope="row">{row.trait} · {traits[row.trait]}</th>
      {Object.keys(metricNames).map(key => <td key={key}>{formatMetric(row[key],key)}</td>)}
    </tr>)}</tbody>
  </table></div>;
}

export function Segments({label,options,value,onChange}) {
  return <div className="segments" role="group" aria-label={label}>
    {Object.entries(options).map(([key,title])=><button key={key} type="button"
      aria-pressed={key===value} onClick={()=>onChange(key)}>{title}</button>)}
  </div>;
}

export function SplitSelector({value,onChange}) {
  return <Segments label="Выборка" options={splitNames} value={value} onChange={onChange}/>;
}

function SeriesLegend({series,label,hidden,onToggle}) {
  return <div className="legend" role="group" aria-label={label}>
    {series.map(({label,tone})=>onToggle
      ? <button key={label} type="button" className={`legend-toggle tone-${tone}`}
          aria-pressed={!hidden.includes(label)}
          onClick={()=>onToggle(label)}><i aria-hidden="true"/>{label}</button>
      : <span key={label} className={`tone-${tone}`}><i aria-hidden="true"/>{label}</span>)}
  </div>;
}

function toggleSeries(setHidden,label) {
  setHidden(current=>current.includes(label) ? current.filter(item=>item!==label) : [...current,label]);
}

function exactMetric(value) {
  return Number.isFinite(value) ? String(value).replace('.',',').replace(/^-/,'−') : '—';
}

function MetricPlot({groups,metric,domain,compact,wide,scrolling,onInspect}) {
  const [low,high] = domain;
  const pos = value => 100*(value-low)/(high-low);
  const zero = pos(0);
  const css = ['metric-plot',compact && 'clustered',wide && 'wide-labels',scrolling && 'plot-scroll'].filter(Boolean).join(' ');
  return <div className={css} role="group" aria-label={metricNames[metric]}>
    <div className="plot-rows">{groups.map(group=><div className="plot-row" key={group.label}>
      <span className="plot-label" title={group.fullLabel || group.label}>{group.label}</span>
      <div className="plot-tracks">
        {group.points.map(({value,label,tone})=>{
          const title = `${group.fullLabel ? `${group.fullLabel} · ` : ''}${label} · ${metricNames[metric]} ${exactMetric(value)}`;
          const open = event=>onInspect(title,event.currentTarget);
          return <div key={label} className={`track tone-${tone}`} aria-label={title}
            tabIndex={0} onMouseEnter={open} onMouseLeave={()=>onInspect(null)}
            onFocus={open} onBlur={()=>onInspect(null)}>
            <i className="plot-zero" style={{left:`${zero}%`}}/>
            {Number.isFinite(value) && value!==0 && <i className="plot-bar" style={{
              width:`${Math.abs(pos(value)-zero)}%`,left:`${Math.min(pos(value),zero)}%`,
            }}/>}
            {!compact && <span className="plot-number">{formatMetric(value,metric)}</span>}
          </div>;
        })}
      </div>
    </div>)}</div>
    <div className="plot-axis"><div className="plot-ticks">
      <span>{fmt(low)}</span>{low<0 && high>0 && <span style={{left:`${zero}%`}}>0</span>}<span>{fmt(high)}</span>
    </div></div>
  </div>;
}

export function ComparisonCharts({rows,baseline,metric,selection,onMetric,view}) {
  const [hidden,setHidden] = useState([]);
  const [tooltip,setTooltip] = useState(null);
  const mathematics = view==='color_parameterization';
  const neural = isNeuralApproach(view);
  const series = [...rows.map(({label,winner,tone})=>({label,row:winner,tone})),
    {label:'DummyRegressor',row:baseline,tone:4}];
  const values = series.map(({label,row,tone})=>({
    label,tone, value:scoresFor(row,selection)[metric],
    byTrait:metricsFor(row,selection) || [],
  }));
  const visible = values.filter(item=>!hidden.includes(item.label));
  const overall = visible.map(point=>({label:point.tone===4 ? 'Dummy' : point.label,points:[point]}));
  const ocean = Object.entries(traits).map(([label,fullLabel])=>({
    label,fullLabel,points:visible.map(({label:name,tone,byTrait})=>({
      label:name,tone,value:byTrait.find(point=>point.trait===label)?.[metric],
    })),
  }));
  function domain(numbers) {
    const finite = numbers.filter(Number.isFinite);
    const low = Math.min(0,...finite), high = Math.max(0,...finite);
    return [low,high===low ? 1 : high];
  }
  function inspect(label,node) {
    if (!label) {setTooltip(null);return;}
    const rect = node.getBoundingClientRect();
    const above = rect.top>=92;
    const left = Math.max(12,Math.min(rect.left,window.innerWidth-300));
    setTooltip({label,above,left,top:above ? rect.top-6 : rect.bottom+6});
  }
  useEffect(()=>{
    if (!tooltip) return;
    const dismiss=()=>setTooltip(null);
    const escape=event=>{if (event.key==='Escape') dismiss();};
    window.addEventListener('scroll',dismiss,true);
    window.addEventListener('resize',dismiss);
    window.addEventListener('keydown',escape);
    return ()=>{
      window.removeEventListener('scroll',dismiss,true);
      window.removeEventListener('resize',dismiss);
      window.removeEventListener('keydown',escape);
    };
  },[tooltip]);

  if (!rows.length && !baseline) return null;
  return <section className="section surface comparison-charts" aria-labelledby="metric-title">
    <div className="section-heading">
      <h2 id="metric-title">Сравнение метрик</h2>
      <label className="inline-field">Метрика <select aria-label="Метрика" value={metric} onChange={e=>onMetric(e.target.value)}>
        {Object.entries(metricNames).map(([key,label])=><option key={key} value={key}>{label}</option>)}
      </select></label>
    </div>
    {visible.length>0 ? <div className="chart-grid">
      <div><h3>Среднее по шкалам</h3><MetricPlot groups={overall} metric={metric} wide={!neural && view!=='overview'}
        scrolling={mathematics} domain={domain(values.map(item=>item.value))} onInspect={inspect}/></div>
      <div><h3>По шкалам OCEAN</h3><MetricPlot groups={ocean} metric={metric} compact
        scrolling={mathematics} domain={domain(values.flatMap(item=>item.byTrait.map(point=>point[metric])))} onInspect={inspect}/></div>
    </div> : <p className="caption">Выберите серии в легенде.</p>}
    <SeriesLegend series={series} label="Цвета подходов" hidden={hidden}
      onToggle={mathematics ? label=>toggleSeries(setHidden,label) : undefined}/>
    {tooltip && createPortal(<div role="tooltip" className={`metric-tooltip ${tooltip.above ? 'above' : ''}`}
      style={{left:tooltip.left,top:tooltip.top}}>{tooltip.label}</div>,document.body)}
  </section>;
}

const lossModes = {train:'Train',validation:'Validation'};
const lossKinds = Object.keys(lossModes);
const axes = {epochs:'Эпохи',iterations:'Итерации',trees:'Деревья или оценщики',participants:'Участники в Train'};

function MAEPlot({label,tone,curve}) {
  const {axis,calibration} = curve;
  const selectionClip = useId();
  const container = useRef(null);
  const [width,setWidth] = useState(750);
  const [inspected,setInspected] = useState(null);
  const [trait,setTrait] = useState('mean');
  const [hiddenKinds,setHiddenKinds] = useState([]);
  const kinds = lossKinds.filter(kind=>!hiddenKinds.includes(kind));
  const splitLabel = kind => calibration && kind==='train' ? 'Калибровка Train' : lossModes[kind];
  const points = curve.points.map(point=>({
    step:point.step,
    ...Object.fromEntries(lossKinds.map(kind=>[kind,trait==='mean' ? point[kind+'_mae'] : point[kind+'_mae_by_trait']?.[trait]])),
  }));
  useEffect(()=>{
    const observer = new ResizeObserver(([entry])=>{
      if (entry.contentRect.width>0) setWidth(Math.max(270,Math.min(850,Math.floor(entry.contentRect.width))));
    });
    observer.observe(container.current);
    return ()=>observer.disconnect();
  },[]);

  const steps = [...new Set(points.map(point=>point.step))].sort((a,b)=>a-b);
  const first = steps[0];
  const last = steps.at(-1);
  const values = points.flatMap(point=>kinds.map(kind=>point[kind])).filter(Number.isFinite);
  const min = values.length ? Math.min(...values) : 0, max = values.length ? Math.max(...values) : 1;
  const y0 = min===max ? 0 : min, span = max-y0 || 1;
  const right = width-20;
  const x = step => first===last ? (49+right)/2 : 49+(step-first)*(right-49)/(last-first);
  const y = loss => 179-(loss-y0)*142/span;
  const ticks = [...new Set([0,.25,.5,.75,1].map(fraction=>steps[Math.round(fraction*(steps.length-1))]))];
  const visibleStep = steps[inspected];
  const inspectedPoint = points.find(point=>point.step===visibleStep);
  const selectedStep = axis==='epochs' ? curve.best_epoch : axis==='iterations' ? curve.best_iteration : undefined;
  const selectedPoint = kinds.includes('validation') && Number.isFinite(selectedStep)
    ? points.find(point=>point.step===selectedStep) : undefined;

  function inspectPointer(event) {
    const geometry = event.currentTarget.getScreenCTM();
    if (!geometry) return;
    const cursor = new DOMPoint(event.clientX,event.clientY).matrixTransform(geometry.inverse());
    if (cursor.y<28 || cursor.y>185 || cursor.x<49 || cursor.x>right) {
      setInspected(null);
    } else {
      const step = first+(cursor.x-49)/(right-49)*(last-first);
      setInspected(steps.reduce((nearest,current,index)=>
        Math.abs(current-step)<Math.abs(steps[nearest]-step) ? index : nearest,0));
    }
  }

  function inspectKey(event) {
    if (event.key==='Escape') {
      setInspected(null);
    } else if (event.key==='ArrowLeft' || event.key==='ArrowRight') {
      event.preventDefault();
      setInspected(Math.min(steps.length-1,Math.max(0,(inspected ?? 0)+(event.key==='ArrowRight' ? 1 : -1))));
    }
  }

  return <div className="loss-chart" ref={container}>
    <div className="section-heading">
      <h4>{label}</h4>
      <label className="inline-field">Шкала
        <select value={trait} onChange={e=>setTrait(e.target.value)}>
          <option value="mean">Среднее OCEAN</option>
          {Object.entries(traits).map(([key,label])=><option key={key} value={key}>{label}</option>)}
        </select>
      </label>
    </div>
    <div className="legend" role="group" aria-label="Кривые MAE">
      {lossKinds.map(kind=><button key={kind} className="legend-toggle loss-style" type="button"
        aria-pressed={!hiddenKinds.includes(kind)} onClick={()=>toggleSeries(setHiddenKinds,kind)}>
        <i className={kind==='validation' ? 'dashed' : undefined} aria-hidden="true"/>{lossModes[kind]}
      </button>)}
    </div>
    <div className="loss-plot">
      <svg viewBox={`0 0 ${width} 221`} role="img" aria-label="MAE на Train и Validation"
        tabIndex={0} onPointerMove={inspectPointer} onPointerLeave={()=>setInspected(null)}
        onFocus={()=>setInspected(0)} onBlur={()=>setInspected(null)} onKeyDown={inspectKey}>
        <text x="3" y="16">MAE</text>
        {[0,.25,.5,.75,1].map(fraction=>{
          const value = y0+span*fraction, py = y(value);
          return <g key={fraction}><line className="chart-gridline" x1="49" y1={py} x2={right} y2={py}/>
            <text x="43" y={py+4} textAnchor="end">{fmt(value)}</text></g>;
        })}
        {ticks.map(epoch=><text key={epoch} x={x(epoch)} y="198" textAnchor="middle">{epoch}</text>)}
        <text x={right} y="217" textAnchor="end">{axes[axis]}</text>
        {visibleStep!==undefined && <line className="loss-cursor" x1={x(visibleStep)} x2={x(visibleStep)} y1="32" y2="179"/>}
        <g className={`tone-${tone}`} data-series={label}>
          {kinds.map(kind=>{
            const values = points.filter(point=>Number.isFinite(point[kind]));
            if (!values.length) return null;
            return <g key={kind}><polyline className={kind==='validation' ? 'dashed' : undefined}
              points={values.map(point=>`${x(point.step)},${y(point[kind])}`).join(' ')}/>
              {values.length===1 && <circle cx={x(values[0].step)} cy={y(values[0][kind])} r="3"/>}</g>;
          })}
        </g>
        {selectedPoint && <>
          <line className="loss-chosen-line" x1={x(selectedStep)} x2={x(selectedStep)}
            y1={y(y0+span)} y2={y(y0)}/>
          {Number.isFinite(selectedPoint.validation) && <>
            <defs><clipPath id={selectionClip}>
              <rect x="49" y={y(y0+span)} width={right-49} height={y(y0)-y(y0+span)}/>
            </clipPath></defs>
            <circle className="loss-chosen-point" cx={x(selectedStep)} cy={y(selectedPoint.validation)} r="4"
              clipPath={`url(#${selectionClip})`}
              onPointerMove={event=>{event.stopPropagation();setInspected(steps.indexOf(selectedStep));}}/>
          </>}
        </>}
      </svg>
      {inspectedPoint && kinds.length>0 && <div className="loss-tooltip" role="tooltip">
        <strong>{selectedPoint?.step===visibleStep
          ? (axis==='epochs' ? 'Лучшая эпоха' : 'Лучшая итерация') : axes[axis]} · {visibleStep}</strong>
        <span>{label} · {kinds.map(kind=>`${splitLabel(kind)} ${fmt(inspectedPoint[kind])}`).join(' · ')}</span>
      </div>}
    </div>
  </div>;
}

// Share pending and completed results between tabs, details and the laboratory.
const curveJobs = new Map();
let curveQueue = Promise.resolve();

async function requestCurve(path) {
  for (let attempt=0; ; attempt++) {
    const response = await fetch(path,{method:'POST'});
    const data = await response.json().catch(()=>({}));
    if (response.ok) return data;
    if (response.status!==409 || attempt===30) {
      throw new Error(data.error || 'Не удалось построить кривую MAE.');
    }
    await new Promise(resolve=>setTimeout(resolve,2000));
  }
}

function curveRequest(jobId,rowId) {
  if (!curveJobs.has(jobId)) {
    curveJobs.set(jobId,new Map());
    if (curveJobs.size>5) curveJobs.delete(curveJobs.keys().next().value);
  }
  const rows = curveJobs.get(jobId);
  if (!rows.has(rowId)) {
    const entry = {};
    entry.promise = curveQueue.then(()=>requestCurve(`/api/jobs/${jobId}/curves/${rowId}`))
      .then(curve=>{entry.value=curve;return curve;})
      .catch(error=>{rows.delete(rowId);throw error;});
    curveQueue = entry.promise.catch(()=>{});
    rows.set(rowId,entry);
  }
  return rows.get(rowId);
}

export function LearningChart({row,label,jobId,tone,subtitle}) {
  const rowId = row?.id;
  const pending = Boolean(jobId && rowId && row.curve_on_request);
  const [result,setResult] = useState(null);
  useEffect(()=>{
    if (!pending) return;
    let live = true;
    curveRequest(jobId,rowId).promise.then(
      curve=>{if(live)setResult({curve});},
      error=>{if(live)setResult({error:error.message});}
    );
    return ()=>{live=false;};
  },[jobId,rowId,pending]);
  const loaded = result?.curve || curveJobs.get(jobId)?.get(rowId)?.value;
  const curves = (loaded ? [loaded] : row?.curves || []).filter(curve=>curve.points.length);
  const title = displayModelName([label,subtitle].filter(Boolean).join(' · ') || row?.name || row?.settings?.model);
  if (!curves.length) {
    if (result?.error) return <p className="error" role="alert">{result.error}</p>;
    if (pending) return <p className="caption" role="status">Расчёт кривой MAE…</p>;
    return <p className="caption">Кривая MAE недоступна.</p>;
  }
  return <>{curves.map(curve=><MAEPlot key={curve.axis} label={title} tone={tone} curve={curve}/>)}</>;
}

function Configuration({row}) {
  const settings = row.settings || {};
  const network = row.network;
  const initialization = row.initialization;
  const {time_gaps, use_diff_date, ...parameters} = settings.parameters || {};
  const usesDiffDate = settings.history_time?.field==='diff_date' && settings.history_time?.unit==='seconds';
  const fields = {
    ...row.parameters, ...parameters,
    'Временное поле': usesDiffDate ? 'diff_date, секунды' : undefined,
    'Порядок фото': usesDiffDate ? 'По убыванию diff_date, при совпадении по имени' : undefined,
    'Абсолютная разность diff_date': use_diff_date===undefined ? undefined : use_diff_date ? 'log1p в секундах' : 'Выключена',
    'Предобработка изображения': settings.image_preprocessing ? 'Letterbox с маской' : undefined,
    'Разности diff_date': usesDiffDate ? (time_gaps ? 'log1p в секундах' : 'Выключены') : undefined,
    'Источник глубины': row.extraction?.depth_info?.label || settings.depth?.label,
    'Вход': network?.input_shape?.join('×'),
    'Последовательность': network?.sequence_shape?.join('×'),
    'Размер вектора': network?.feature_vector,
    [network?.frozen_parameter_count === undefined ? 'Параметры сети' : 'Обучаемые параметры']: network?.parameter_count,
    'Замороженные параметры': network?.frozen_parameter_count,
    'Голова': settings.boosting?.estimator || headNames[settings.parameters?.head],
    'Калибровочные участники': row.calibration_rows || undefined,
    ...settings.boosting?.parameters,
    'Представление': row.method_label,
    'Инициализация': initialization?.mode==='warm_start' ? 'Warm Start от DINOv2 + Transformer Encoder-Decoder'
      : displayModelName(initialization?.reason),
    'Лучшая эпоха исходной модели': initialization?.source_best_epoch,
    'Validation MAE на эпохе 0': Number.isFinite(initialization?.initial_validation_mae) ? fmt(initialization.initial_validation_mae) : undefined,
    'Лучшая Validation MAE': Number.isFinite(initialization?.best_validation_mae) ? fmt(initialization.best_validation_mae) : undefined,
    'Лучшая Validation MAE после обновления весов': Number.isFinite(initialization?.best_fine_tuned_validation_mae)
      ? fmt(initialization.best_fine_tuned_validation_mae) : undefined,
    'Выбранная эпоха': initialization?.selected_epoch,
    'Снижение MAE после Warm Start': Number.isFinite(initialization?.mae_improvement) ? fmt(initialization.mae_improvement) : undefined,
    'Результат дообучения': initialization?.fine_tuning_improved === false ? 'Выбрана эпоха 0. Дообучение не улучшило Validation MAE.'
      : initialization?.fine_tuning_improved === true ? 'Validation MAE снизилась при дообучении.' : undefined,
    'Обучение исходной модели, с': Number.isFinite(initialization?.source_training_seconds)
      ? fmt(initialization.source_training_seconds,2) : undefined,
    'Дообучение, с': Number.isFinite(initialization?.fine_tuning_seconds)
      ? fmt(initialization.fine_tuning_seconds,2) : undefined,
    'Обучение и дообучение вместе, с': Number.isFinite(initialization?.combined_training_seconds)
      ? fmt(initialization.combined_training_seconds,2) : undefined,
    'Статистики участника': settings.preprocessing?.participant_statistics?.length ? settings.preprocessing.participant_statistics : undefined,
    'Признаки': settings.preprocessing?.effective_features || row.extraction?.features,
  };
  return <details className="configuration">
    <summary>Настройки и признаки</summary>
    {row.extraction?.description && <p>{row.extraction.description}</p>}
    {row.extraction?.formula && <p>{row.extraction.formula}</p>}
    <dl className="config-list">{Object.entries(fields).filter(([,value])=>value!==undefined).map(([key,value])=>
      <div key={key}><dt>{key}</dt><dd>{Array.isArray(value) ? value.join(', ') : String(value)}</dd></div>)}</dl>
    {settings.preprocessing && <p className="caption">
      Предобработка · {Object.entries(settings.preprocessing).filter(([,value])=>typeof value==='string').map(([key,value])=>`${key} ${value}`).join(' · ')}
    </p>}
    {!!settings.layers?.length && <p className="caption">{settings.layers.map(({type,...args})=>{
      const values=Object.entries(args).map(([key,value])=>`${key}=${value}`).join(', ');
      return values ? `${type}(${values})` : type;
    }).join(' → ')} → Linear(5)</p>}
  </details>;
}

export function ExperimentDetails({row, name, selection, jobId, rowId, children}) {
  return <div className="experiment-detail">
    <h3>{displayModelName(name || row.name || row.settings?.label || row.settings?.model)}</h3>
    {row.error && <p role="alert" className="error">{displayModelName(row.error)}</p>}
    {metricsFor(row,selection) && <MetricsTable metrics={metricsFor(row,selection)}/> }
    {!row.error && <>
      <Configuration row={row}/>
      <LearningChart key={rowId || row.id} jobId={jobId} row={{...row,id:rowId || row.id}}
        tone={networkTone(row)}/>
    </>}
    {children}
  </div>;
}

export function FitModel({jobId,rowId,refreshModels,modelBusy,setModelBusy}) {
  const [message,setMessage] = useState('');
  const [error,setError] = useState(false);
  const [done,setDone] = useState(false);
  async function fit() {
    setModelBusy(true);
    setError(false);
    setMessage('Подготовка модели…');
    const path=`/api/jobs/${jobId}`;
    try {
      const {ready}=await post(`${path}/models/${rowId}`);
      if (!ready) {
        const {model_fit}=await waitFor(()=>request(path),job=>job.model_fit?.status==='running',
          job=>setMessage(job.model_fit?.message || 'Подготовка модели…'));
        if (model_fit?.status!=='completed') throw new Error(model_fit?.message || 'Обучение не завершилось.');
      }
      await refreshModels();
      setDone(true);
      setMessage('Модель доступна для прогноза фотографии.');
    } catch (cause) {
      setError(true);
      setMessage(cause.message);
    } finally { setModelBusy(false); }
  }
  return <div className="action-row">
    <button className="btn" type="button" onClick={fit} disabled={modelBusy || done}>Использовать для прогноза</button>
    {message && <span role="status" className={error ? 'error' : 'caption'}>{message}</span>}
  </div>;
}
