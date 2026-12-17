import {useEffect, useMemo, useState} from 'react';
import {post, request} from './api.js';
import {ExperimentDetails, FitModel, SplitSelector} from './Charts.jsx';
import {depthNames, fmt, formatMetric, headNames, displayModelName, metricNames, scoresFor} from './report.js';

const modelDescriptions = {
  Ridge:'Линейная регрессия с L2-регуляризацией', Lasso:'Линейная регрессия с L1-регуляризацией',
  ElasticNet:'Линейная регрессия с L1- и L2-регуляризацией', LinearRegression:'Линейная регрессия',
  DecisionTreeRegressor:'Дерево решений', RandomForestRegressor:'Ансамбль случайных деревьев',
  ExtraTreesRegressor:'Ансамбль сверхслучайных деревьев', KNeighborsRegressor:'Регрессия по ближайшим соседям',
  BaggingRegressor:'Ансамбль на подвыборках', AdaBoostRegressor:'Адаптивный бустинг',
  GradientBoostingRegressor:'Градиентный бустинг', HistGradientBoostingRegressor:'Гистограммный бустинг',
  XGBRegressor:'XGBoost', LGBMRegressor:'LightGBM', CatBoostRegressor:'CatBoost',
  SVR:'Регрессия опорных векторов', MLP:'Полносвязная сеть с конструктором слоёв',
  CNN:'Свёрточная сеть с конструктором слоёв и настройкой головы', LSTM:'Последовательность RGBD-фотографий участника',
  'CNN + Transformer Encoder':'Общий CNN-энкодер и Transformer для последовательности RGBD-фотографий',
  'DINOv2 + Transformer Encoder':'Patch-токены, RGB и глубина с агрегацией истории',
  'DINOv2 + Transformer Encoder-Decoder':'Patch-токены, RGB и глубина с пятью запросами OCEAN',
  'Fine-tuned DINOv2 + Transformer Encoder-Decoder':'Частичное дообучение DINOv2 и пять запросов OCEAN',
  'Multi-Feature Transformer':'Совместное внимание к токенам DINOv2, RGB и глубины',
  'Compact Multi-Feature Transformer':'Многоветочное внимание с меньшей размерностью и усиленной регуляризацией',
};

const optionLabels = {...depthNames,...headNames, adamw:'AdamW', adam:'Adam', sgd:'SGD', momentum:'SGD с momentum'};
const participantStatistics = {std:'Ст. отклонение',min:'Минимум',max:'Максимум'};

const preprocessingFields = [
  ['scaling','Масштабирование',{standard:'StandardScaler',none:'Без масштабирования',minmax:'MinMaxScaler',robust:'RobustScaler'}],
  ['missing','Пропуски',{median:'Медиана',mean:'Среднее',constant:'Константа',none:'Без заполнения'}],
  ['outliers','Выбросы',{none:'Без обработки',quantile:'Квантили 1–99%',iqr:'Тьюки · 1,5 IQR'}],
  ['feature_set','Набор признаков',{A:'A · числовые',B:'B · числовые и основные категории',C:'C · все',manual:'Выбрать вручную'}],
];

function initialDraft(model, representations, saved) {
  const parameters=Object.fromEntries(Object.entries(model.parameters).map(([name,[value]])=>[name,value]));
  const representation=representations.find(spec=>spec.id===saved?.representation) || representations[0];
  const prep={scaling:'standard',missing:'median',constant:0,outliers:'none',feature_set:'C',participant_statistics:[],
    encoding:model.name==='CatBoostRegressor' ? 'native' : 'onehot'};
  Object.assign(parameters,saved?.parameters);
  if (model.name==='LSTM') parameters.encoder_pool=Number(parameters.encoder_pool);
  const layers = model.layer_fields ? (saved?.layers || model.default_layers) : null;
  return {parameters,layers,representation:representation.id,prep:{...prep,...saved?.preprocessing},
    features:saved?.preprocessing?.features || representation.features};
}

function NumericInput({name,value,set,kind='number',min,max,exclusive}) {
  const integer=kind==='integer';
  return <input name={name} type="number" value={value} min={min} max={max} required step={integer?'1':'any'}
    ref={input=>input?.setCustomValidity(
      integer && typeof value==='string' && value!=='' ? 'Это целое число невозможно точно передать из браузера.' :
      exclusive==='exclusive_min' && value===min ? `Введите значение больше ${min}.` :
      exclusive==='exclusive_max' && value===max ? `Введите значение меньше ${max}.` : '')}
    onChange={e=>{
      const {value:raw,valueAsNumber:number}=e.target;
      set(raw===''?'':integer && !Number.isSafeInteger(number) && Number.isInteger(number)?raw:number);
    }}/>;
}

function Field({name,value,set,field}) {
  const [,kind,min,max,hint,exclusive]=field;
  if (kind==='boolean') return <label className="check-field" title={hint}>
    <input name={`param.${name}`} type="checkbox" checked={value} onChange={e=>set(e.target.checked)}/>
    {['time_gaps','use_diff_date','position_encoding','visual','rgb','depth_cnn','depth_stats'].includes(name)
      ? hint : name==='early_stopping' ? 'Early Stopping' : name}
  </label>;
  return <label className="field" title={hint}><span>{name}</span>
    {kind==='enum'
      ? <select name={`param.${name}`} value={value} onChange={e=>set(e.target.value)}>
          {min.map(option=><option key={option} value={option}>{optionLabels[option] || option}</option>)}
        </select>
      : <NumericInput name={`param.${name}`} {...{kind,value,set,min,max,exclusive}}/>}
  </label>;
}

function LayerEditor({model,layers,update,reset,shape}) {
  const [type,setType]=useState(Object.keys(model.layer_fields)[0]);
  const move=(index,offset)=>{
    const result=layers.slice(), to=index+offset;
    [result[index],result[to]]=[result[to],result[index]];
    update(result);
  };
  function append() {
    update([...layers,{type,...Object.fromEntries(Object.entries(model.layer_fields[type]).map(([name,[value]])=>[name,value]))}]);
  }
  return <div className="layer-editor">
    <h4>Конструктор архитектуры</h4>
    <div className="action-row">
      <label className="inline-field">Слой <select aria-label="Слой" value={type} onChange={e=>setType(e.target.value)}>
        {Object.keys(model.layer_fields).map(key=><option key={key}>{key}</option>)}
      </select></label>
      <button className="btn small" type="button" onClick={append}>Добавить</button>
      <button className="btn small" type="button" onClick={()=>update([])} disabled={!layers.length}>Очистить</button>
      <button className="btn small" type="button" onClick={reset}>Восстановить слои</button>
    </div>
    <ol className="layers">{layers.map((layer,index)=><li key={index}>
      <div><strong>{layer.type}</strong>{shape?.shapes?.[index] && <small>{shape.shapes[index].join('×')}</small>}</div>
      <div className="layer-fields">{Object.entries(model.layer_fields[layer.type]).map(([name,[value,min,max]])=>
        <label key={name} className="field">{name}
          <NumericInput value={layer[name]} min={min} max={max} kind={Number.isInteger(value)?'integer':'number'}
            set={next=>update(layers.map((item,i)=>i===index?{...item,[name]:next}:item))}/>
        </label>)}</div>
      <div className="layer-actions">
        <button className="btn icon-btn" type="button" onClick={()=>move(index,-1)} disabled={index===0} aria-label="Поднять слой">↑</button>
        <button className="btn icon-btn" type="button" onClick={()=>move(index,1)} disabled={index===layers.length-1} aria-label="Опустить слой">↓</button>
        <button className="btn icon-btn" type="button" onClick={()=>update(layers.filter((_,i)=>i!==index))} aria-label="Удалить слой">×</button>
      </div>
    </li>)}</ol>
  </div>;
}

function ModelEditor({model,representations,draft,setDraft,jobId,submit,locked}) {
  const [shape,setShape]=useState(null);
  const [feedback,setFeedback]=useState('');
  const [sending,setSending]=useState(false);
  const image=model.kind==='image';
  const spec=representations.find(row=>row.id===draft.representation);
  const extraFeatures=spec.mean_features.flatMap(name=>draft.prep.participant_statistics.map(stat=>name+'_'+stat));
  const config=useMemo(()=>{
    const value={model:model.name,parameters:draft.parameters};
    if (model.history_time) value.history_time=model.history_time;
    if (!image) {
      value.representation=spec.id;
      value.preprocessing={...draft.prep,...(draft.prep.feature_set==='manual'?{features:draft.features}:{})};
      if (draft.prep.feature_set!=='manual') delete value.preprocessing.features;
    }
    if (draft.layers) value.layers=draft.layers;
    return value;
  },[draft,image,model,spec]);

  useEffect(()=>{
    if (!image) return;
    const controller=new AbortController();
    const timer=setTimeout(()=>{
      post('/api/manual/architecture',{dataset_id:jobId,config},controller.signal)
        .then(data=>setShape(data))
        .catch(error=>{if(error.name!=='AbortError')setShape({error:error.message});});
    },240);
    return ()=>{clearTimeout(timer);controller.abort();};
  },[config,image,jobId]);

  function changeParam(name,value) {
    setDraft({...draft,parameters:{...draft.parameters,[name]:value}});
  }

  function changePrep(name,value) { setDraft({...draft,prep:{...draft.prep,[name]:value}}); }

  async function run(event) {
    event.preventDefault();
    setSending(true);
    setFeedback('');
    try { await submit(config); }
    catch (error) { setFeedback(error.message); }
    finally {setSending(false);}
  }

  const augmentation=new Set(['flip','rotation','shift','zoom','noise','brightness','contrast','saturation',
    'brightness_enabled','contrast_enabled','saturation_enabled']);
  const fieldList=Object.entries(model.parameters).filter(([name])=>{
    if (name==='degree') return draft.parameters.kernel==='poly';
    if (name==='one_hot_max_size') return draft.prep.encoding==='native';
    return true;
  });
  const renderField=([name,field])=><Field key={name} name={name} field={field}
    value={draft.parameters[name]} set={value=>changeParam(name,value)}/>;

  return <form className="model-editor" onSubmit={run}>
    <div className="field-grid">{fieldList.filter(([name])=>!augmentation.has(name)).map(renderField)}</div>
    {fieldList.some(([name])=>augmentation.has(name)) &&
      <details className="editor-group"><summary>Аугментации</summary>
        <div className="field-grid">{fieldList.filter(([name])=>augmentation.has(name)).map(renderField)}</div>
      </details>}
    {draft.layers && <LayerEditor {...{model,layers:draft.layers,shape}}
      update={layers=>setDraft({...draft,layers})}
      reset={()=>setDraft({...draft,layers:model.default_layers})}/>}
    {shape && <p className={shape.error?'error':'caption'} role="status">{shape.error ||
      `Вход ${shape.input_shape.join('×')} · ${shape.sequence_shape ? `последовательность ${shape.sequence_shape.join('×')} · ` : ''}${fmt(shape.parameter_count,0)} ${shape.frozen_parameter_count === undefined ? 'параметров' :
          `обучаемых · ${fmt(shape.frozen_parameter_count,0)} замороженных`}`}</p>}
    {!image && <details className="editor-group" open>
      <summary>Предобработка</summary>
      <div className="field-grid">
        <label className="field">Представление <select name="representation" value={draft.representation} onChange={e=>{
          const next=representations.find(row=>row.id===e.target.value);
          setDraft({...draft,representation:next.id,features:next.features});
        }}>{representations.map(row=><option key={row.id} value={row.id}>{row.label}</option>)}</select></label>
        {preprocessingFields.map(([name,label,options])=><label className="field" key={name}>{label}
          <select value={draft.prep[name]} onChange={e=>changePrep(name,e.target.value)}>
            {Object.entries(options).map(([key,text])=><option key={key} value={key}>{text}</option>)}
          </select></label>)}
        {draft.prep.missing==='constant' && <label className="field">Константа
          <NumericInput value={draft.prep.constant} set={value=>changePrep('constant',value)}/></label>}
        <label className="field">Категории <select value={draft.prep.encoding} onChange={e=>changePrep('encoding',e.target.value)}>
          {model.name==='CatBoostRegressor' && <option value="native">Нативная обработка CatBoost</option>}
          <option value="onehot">One-Hot</option>
          {model.name!=='CatBoostRegressor' && <option value="ordinal">OrdinalEncoder</option>}
          <option value="drop">Исключить</option>
        </select></label>
      </div>
      <fieldset className="feature-list">
        <legend>Дополнительные статистики фотографий</legend>
        {Object.entries(participantStatistics).map(([key,label])=><label className="check-field" key={key}>
          <input type="checkbox" checked={draft.prep.participant_statistics.includes(key)} onChange={e=>{
            const stats=draft.prep.participant_statistics;
            setDraft({...draft,prep:{...draft.prep,participant_statistics:e.target.checked ? [...stats,key] : stats.filter(stat=>stat!==key)},
              features:e.target.checked ? draft.features : draft.features.filter(name=>!spec.mean_features.some(base=>name===base+'_'+key))});
          }}/>{label}
        </label>)}
      </fieldset>
      {draft.prep.feature_set==='manual' && <div className="feature-list">
        {[...spec.features,...extraFeatures].map(name=><label className="check-field" key={name}>
          <input type="checkbox" checked={draft.features.includes(name)} onChange={e=>setDraft({...draft,
            features:e.target.checked?[...draft.features,name]:draft.features.filter(item=>item!==name)})}/>{name}
        </label>)}
      </div>}
    </details>}
    <div className="action-row">
      <button className="btn primary" type="submit" disabled={locked || sending}>Запустить эксперимент</button>
      <button className="btn" type="button" onClick={()=>{setFeedback('');setDraft(initialDraft(model,representations));}}>Сбросить параметры</button>
    </div>
    {feedback && <p className="error" role="alert">{feedback}</p>}
  </form>;
}

function runName(item) {
  if (item.config.model==='CNN' && item.config.parameters?.head?.endsWith('catboost')) return 'CNN + CatBoost';
  return displayModelName(item.config.model);
}

export function Laboratory({dataset,selection,setSelection,refreshModels,modelBusy,setModelBusy}) {
  const [catalog,setCatalog]=useState(null);
  const [active,setActive]=useState(null);
  const [drafts,setDrafts]=useState({});
  const [runs,setRuns]=useState([]);
  const [selected,setSelected]=useState(null);
  const [testing,setTesting]=useState(false);
  const [version,refresh]=useState(0);
  const [ascending,setAscending]=useState(true);
  const [message,setMessage]=useState('');
  const [error,setError]=useState('');
  const [historyError,setHistoryError]=useState('');
  const jobId=dataset.id;

  useEffect(()=>{
    const controller=new AbortController();
    request('/api/manual/catalog',{signal:controller.signal})
      .then(setCatalog).catch(error=>{if(error.name!=='AbortError')setError(error.message);});
    return ()=>controller.abort();
  },[]);
  useEffect(()=>{
    const controller=new AbortController();
    const {signal}=controller;
    let timer;
    async function poll() {
      try {
        const items=await request(`/api/manual?dataset_id=${encodeURIComponent(jobId)}`,{signal});
        if (signal.aborted) return;
        setRuns(items);
        setHistoryError('');
        if (items.some(item=>item.status==='running')) timer=setTimeout(poll,700);
      } catch (cause) {
        if (signal.aborted) return;
        setHistoryError(cause.message);
        timer=setTimeout(poll,2000);
      }
    }
    poll();
    return ()=>{controller.abort();clearTimeout(timer);};
  },[jobId,version]);

  function storeDraft(name,value) {setDrafts(items=>({...items,[name]:value}));}

  function open(model,saved) {
    if (!model.available) return;
    if (saved || !drafts[model.name]) storeDraft(model.name,initialDraft(model,catalog.representations,saved));
    setActive(current=>!saved && current===model.name ? null : model.name);
  }

  async function submit(config) {
    const {id}=await post('/api/manual',{dataset_id:jobId,config});
    setRuns(items=>[...items,{id,config,status:'running',message:'Запуск…'}]);
    setMessage('');
    refresh(value=>value+1);
  }

  async function openTest(run) {
    setTesting(true);
    setError('');
    try {
      const metrics = await post(`/api/manual/${run.id}/test`, {dataset_id:jobId});
      setRuns(items=>items.map(item=>item.id===run.id
        ? {...item,result:{...item.result,metrics:{...item.result.metrics,test:metrics}}} : item));
      setSelection('test');
    } catch (cause) {
      setError(cause.message);
    } finally {
      setTesting(false);
    }
  }

  const sorted=runs.slice().sort((a,b)=>{
    const left=scoresFor(a.result,'validation').mae, right=scoresFor(b.result,'validation').mae;
    if(!Number.isFinite(left)) return Number.isFinite(right)?1:0;
    return Number.isFinite(right)?(ascending?left-right:right-left):-1;
  });
  const item=runs.find(row=>row.id===selected);
  const locked=modelBusy || testing || runs.some(row=>row.status==='running');

  return <>
    <div className="page-intro"><h1>Лаборатория</h1></div>
    {(error || historyError) && <p className="error" role="alert">{error || historyError}</p>}
    {!catalog ? !error && <p className="caption" role="status">Загрузка моделей…</p> :
      <section className="model-list" aria-label="Настраиваемые модели">
        {catalog.models.map(model=>{
          const shown=active===model.name;
          const reason=model.history_time ? dataset.report.cohort_warning || model.reason : model.reason;
          return <div className="model-row" key={model.name} data-model-name={model.name}>
            <button type="button" className="model-toggle" aria-expanded={shown} onClick={()=>open(model)}
              disabled={!model.available || Boolean(reason)} title={reason || undefined}>
              <strong>{displayModelName(model.name)}</strong><small>{reason || modelDescriptions[model.name]}</small>
              <span aria-hidden="true">{shown?'−':'+'}</span>
            </button>
            {shown && <ModelEditor key={model.name} {...{model,jobId,submit,locked}}
              representations={catalog.representations} draft={drafts[model.name]} setDraft={value=>storeDraft(model.name,value)}/>}
          </div>;
        })}
      </section>}
    <section className="surface section" aria-labelledby="manual-heading">
      <div className="section-heading"><h2 id="manual-heading">Ручные эксперименты</h2>
        <SplitSelector value={selection} onChange={setSelection}/></div>
      {!!message && <p className="caption" role="status">{message}</p>}
      {sorted.length ? <div className="table-scroll"><table className="data-table manual-table">
        <thead><tr><th scope="col">Модель</th>
          <th scope="col" aria-sort={selection==='validation' ? (ascending ? 'ascending' : 'descending') : undefined}>
            {selection==='validation'
              ? <button type="button" className="bare" onClick={()=>setAscending(value=>!value)}>MAE {ascending?'↑':'↓'}</button>
              : 'MAE'}
          </th>
          <th scope="col">RMSE</th><th scope="col">R²</th><th scope="col">Статус</th><th scope="col">Действия</th>
        </tr></thead>
        <tbody>{sorted.map(run=>{
          const scores=scoresFor(run.result,selection);
          return <tr key={run.id}><th scope="row">{runName(run)}</th>
            {Object.keys(metricNames).map(metric=><td key={metric}>{formatMetric(scores[metric],metric)}</td>)}
            <td>{run.status==='running' ? run.message : run.status==='failed' ? 'Ошибка' : 'Завершён'}</td>
            <td><div className="row-buttons">
              <button className="btn small" type="button" disabled={run.status==='running'} aria-expanded={selected===run.id}
                onClick={()=>setSelected(selected===run.id?null:run.id)}>{selected===run.id?'Скрыть':'Подробнее'}</button>
              {catalog && <button className="btn small" type="button" disabled={run.status==='running'} onClick={()=>{
                const model=catalog.models.find(entry=>entry.name===run.config.model);
                if (!model) return;
                if (model.history_time && !Object.entries(model.history_time)
                  .every(([key,value])=>run.config.history_time?.[key]===value)) {
                  setMessage('Этот запуск использовал другую временную схему. Создайте новый эксперимент с diff_date в секундах.');
                  return;
                }
                open(model,run.config);
                setMessage('Настройки восстановлены в форме модели.');
                document.querySelector(`[data-model-name="${model.name}"]`)?.scrollIntoView({block:'start'});
              }}>Повторить</button>}
            </div></td>
          </tr>;
        })}</tbody>
      </table></div> : <p className="caption">Запустите модель, чтобы добавить результат.</p>}
      {item && <ExperimentDetails key={item.id} name={runName(item)}
        row={item.result || {error:item.message,settings:item.config}} selection={selection} jobId={jobId} rowId={item.id}>
        {item.status==='completed' && <>
          {selection==='test' && !item.result.metrics.test && <div className="action-row">
            <button className="btn" type="button" disabled={locked} onClick={()=>openTest(item)}>Открыть оценку Test</button>
          </div>}
          <FitModel rowId={item.id} {...{jobId,refreshModels,modelBusy,setModelBusy}}/>
        </>}
      </ExperimentDetails>}
    </section>
  </>;
}
