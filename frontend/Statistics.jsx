import {useEffect, useMemo, useRef, useState} from 'react';
import {fmt,traits} from './report.js';

function toFiniteNumber(value) {
  if (value === null || value === undefined) return NaN;
  if (typeof value === 'string' && value.trim() === '') return NaN;

  const normalized = typeof value === 'string'
    ? value.replace(',', '.').replace('%', '').trim()
    : value;

  const number = Number(normalized);
  return Number.isFinite(number) ? number : NaN;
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

function quantileSorted(sorted, q) {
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
  const sorted = [...values].sort((a, b) => a - b);
  return {
    count: values.length,
    mean: mean(values),
    std: std(values),
    min: values.length ? Math.min(...values) : NaN,
    q1: quantileSorted(sorted, 0.25),
    median: quantileSorted(sorted, 0.5),
    q3: quantileSorted(sorted, 0.75),
    max: values.length ? Math.max(...values) : NaN,
  };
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
  const values = Object.fromEntries([...new Set([...rowColumns, ...colColumns])].map(column =>
    [column, rows.map(row => toFiniteNumber(row[column]))]));

  return rowColumns.map((rowCol) => ({
    name: rowCol,
    values: colColumns.map((colCol) => corr(values[rowCol], values[colCol])),
  }));
}


const fields = [['count','Количество'],['mean','Среднее'],['std','Ст. отклонение'],['min','Минимум'],
  ['q1','25%'],['median','Медиана'],['q3','75%'],['max','Максимум']];

function Descriptive({rows,columns}) {
  return <div className="table-scroll"><table className="data-table">
    <thead><tr><th scope="col">Признак</th>{fields.map(([key,label])=><th scope="col" key={key}>{label}</th>)}</tr></thead>
    <tbody>{columns.map(name=>{
      const stats=describe(getNumbers(rows,name));
      return <tr key={name}><th scope="row">{name}</th>{fields.map(([key])=><td key={key}>{fmt(stats[key],2)}</td>)}</tr>;
    })}</tbody>
  </table></div>;
}

function Dominant({rows}) {
  const counts={R:0,G:0,B:0};
  for(const row of rows) {
    const name=String(row.dominant_channel || '').toUpperCase();
    if (name in counts) counts[name]++;
  }
  return <div className="dominant">
    {Object.entries(counts).map(([key,count])=><span key={key}><strong>{key}</strong> {fmt(100*count/rows.length,1)}% <small>({count})</small></span>)}
  </div>;
}

function axisX(value,min,max) {return 36+(value-min)*250/(max-min || 1);}

function Distribution({rows,columns}) {
  const [column,setColumn]=useState(columns[0]);
  const values=getNumbers(rows,column);
  const d=describe(values);
  if (!values.length) return <p className="caption">Для этого признака нет числовых значений.</p>;
  const bins=new Array(10).fill(0);
  const span=d.max-d.min;
  values.forEach(value=>bins[span===0 ? 0 : Math.min(9,Math.floor(10*(value-d.min)/span))]++);
  const x=value=>span===0 ? 161 : axisX(value,d.min,d.max);
  const maxBin=Math.max(...bins,1);
  const iqr=d.q3-d.q1, lower=d.q1-1.5*iqr, upper=d.q3+1.5*iqr;
  const inliers=values.filter(value=>value>=lower&&value<=upper);
  const outliers=values.filter(value=>value<lower||value>upper);
  const whiskers=inliers.length?[Math.min(...inliers),Math.max(...inliers)]:[d.min,d.max];
  return <>
    <label className="inline-field">Признак <select value={column} onChange={e=>setColumn(e.target.value)}>
      {columns.map(name=><option key={name}>{name}</option>)}</select></label>
    <div className="chart-grid stat-charts">
      <div><h3>Гистограмма</h3>
        <svg viewBox="0 0 320 156" role="img" aria-label={`Распределение ${column}`}>
          <line x1="36" x2="286" y1="128" y2="128" className="chart-gridline"/>
          {bins.map((count,index)=><rect key={index} className="stat-bar" x={37+25*index} y={128-102*count/maxBin}
            width="22" height={102*count/maxBin}><title>{count} наблюдений</title></rect>)}
          <text x="36" y="148">{fmt(d.min,2)}</text><text x="286" y="148" textAnchor="end">{fmt(d.max,2)}</text>
          <text x="35" y="28" textAnchor="end">{maxBin}</text>
        </svg>
      </div>
      <div><h3>Boxplot и выбросы Тьюки</h3>
        <svg viewBox="0 0 320 156" role="img" aria-label={`Квартили ${column}`}>
          <line x1="36" x2="286" y1="75" y2="75" className="chart-gridline"/>
          <line x1={x(whiskers[0])} x2={x(whiskers[1])} y1="75" y2="75" className="box-line"/>
          {whiskers.map((n,i)=><line key={i} x1={x(n)} x2={x(n)} y1="67" y2="83" className="box-line"/>)}
          <rect x={x(d.q1)} y="64" width={Math.max(3,x(d.q3)-x(d.q1))} height="22" className="stat-bar"/>
          <line x1={x(d.median)} x2={x(d.median)} y1="64" y2="86" className="box-line"/>
          {outliers.slice(0,80).map((value,i)=><circle key={i} cx={x(value)} cy="75" r="3" className="stat-dot"/>)}
          <text x="36" y="109">{fmt(d.min,2)}</text><text x="286" y="109" textAnchor="end">{fmt(d.max,2)}</text>
          <text x="36" y="133">Выбросов · {outliers.length}</text>
        </svg>
      </div>
    </div>
  </>;
}

function Scatter({rows,columns,targets}) {
  const [x,setX]=useState(columns[0]),[y,setY]=useState(targets[0]);
  const pairs=rows.map(row=>[toFiniteNumber(row[x]),toFiniteNumber(row[y])])
    .filter(pair=>pair.every(Number.isFinite));
  const vx=getNumbers(rows,x),vy=getNumbers(rows,y);
  const x0=Math.min(...vx),x1=Math.max(...vx),y0=Math.min(...vy),y1=Math.max(...vy);
  return <>
    <div className="action-row">
      <label className="inline-field">Ось X <select value={x} onChange={e=>setX(e.target.value)}>
        {columns.map(name=><option key={name}>{name}</option>)}</select></label>
      <label className="inline-field">Ось Y <select value={y} onChange={e=>setY(e.target.value)}>
        {targets.map(name=><option key={name}>{name}</option>)}</select></label>
    </div>
    {pairs.length>0 && <svg viewBox="0 0 320 190" className="scatter" role="img" aria-label={`${x} и ${y}`}>
      <line x1="36" x2="286" y1="158" y2="158" className="chart-gridline"/>
      <line x1="36" x2="36" y1="25" y2="158" className="chart-gridline"/>
      {pairs.slice(0,1200).map(([a,b],i)=><circle key={i} className="stat-dot" cx={axisX(a,x0,x1)}
        cy={158-(b-y0)*133/(y1-y0||1)} r="2.5"/>)}
      <text x="36" y="180">{fmt(x0,2)}</text><text x="286" y="180" textAnchor="end">{fmt(x1,2)}</text>
      <text x="35" y="25" textAnchor="end">{fmt(y1,2)}</text>
    </svg>}
  </>;
}

function heatColor(value) {
  if (!Number.isFinite(value)) return 'transparent';
  const rgb=value>=0?'211,32,65':'125,119,127';
  return `rgba(${rgb},${.10+Math.min(1,Math.abs(value))*.52})`;
}
const exact = value => Number.isFinite(value) ? String(value) : 'не определено';

function Heatmap({columns,matrix,method}) {
  const view=useRef(null), group=useRef(null), controls=useRef(null);
  const labelWidth=190, headerHeight=181, cellWidth=108, cellHeight=42;
  const width=labelWidth+columns.length*cellWidth, height=headerHeight+matrix.length*cellHeight;

  useEffect(()=>{
    const element=view.current, contents=group.current;
    let x=0,y=0,scale=1,minScale=.5,previous=null;
    const points=new Map();
    const draw=()=>contents.setAttribute('transform',`translate(${x} ${y}) scale(${scale})`);
    function reset() {
      if (!element.clientWidth || !element.clientHeight) return;
      scale=Math.min((element.clientWidth-24)/width,(element.clientHeight-24)/height,1);
      minScale=Math.min(.5,scale);
      x=(element.clientWidth-width*scale)/2;
      y=(element.clientHeight-height*scale)/2;
      draw();
    }
    function zoom(factor,cx,cy) {
      const next=Math.max(minScale,Math.min(3,scale*factor));
      x=cx-(cx-x)*next/scale;
      y=cy-(cy-y)*next/scale;
      scale=next;
      draw();
    }
    const relative=event=>{
      const rect=element.getBoundingClientRect();
      return {x:event.clientX-rect.left,y:event.clientY-rect.top};
    };
    function gesture() {
      const [a,b]=points.values();
      return b ? {x:(a.x+b.x)/2,y:(a.y+b.y)/2,d:Math.hypot(a.x-b.x,a.y-b.y)} : {...a,d:0};
    }
    function wheel(event) {
      event.preventDefault();
      const center=relative(event);
      zoom(Math.exp(-event.deltaY*.0015),center.x,center.y);
    }
    function start(event) {
      if (event.pointerType==='mouse' && event.button!==0) return;
      element.setPointerCapture(event.pointerId);
      points.set(event.pointerId,relative(event));
      previous=gesture();
      element.classList.add('dragging');
    }
    function move(event) {
      if (!points.has(event.pointerId)) return;
      points.set(event.pointerId,relative(event));
      const next=gesture();
      x+=next.x-previous.x;
      y+=next.y-previous.y;
      if(next.d && previous.d) zoom(next.d/previous.d,next.x,next.y);
      else draw();
      previous=next;
    }
    function end(event) {
      points.delete(event.pointerId);
      previous=points.size ? gesture() : null;
      if(!points.size) element.classList.remove('dragging');
    }
    const events={wheel,pointerdown:start,pointermove:move,pointerup:end,pointercancel:end,lostpointercapture:end};
    Object.entries(events).forEach(([event,handler])=>element.addEventListener(event,handler,event==='wheel' ? {passive:false} : undefined));
    controls.current={reset,zoom:factor=>zoom(factor,element.clientWidth/2,element.clientHeight/2)};
    const observer=new ResizeObserver(reset);
    observer.observe(element);
    reset();
    return ()=>{
      observer.disconnect();
      Object.entries(events).forEach(([event,handler])=>element.removeEventListener(event,handler));
      controls.current=null;
    };
  },[width,height]);

  return <>
    <div className="action-row map-actions">
      <button type="button" className="btn icon-btn" aria-label="Увеличить матрицу" onClick={()=>controls.current?.zoom(1.3)}>+</button>
      <button type="button" className="btn icon-btn" aria-label="Уменьшить матрицу" onClick={()=>controls.current?.zoom(1/1.3)}>−</button>
      <button type="button" className="btn small" onClick={()=>controls.current?.reset()}>Сбросить вид</button>
      <span className="gradient-key">−1 <i/> +1</span>
    </div>
    <div className="correlation-map" ref={view}>
      <svg role="img" aria-label={`Интерактивная матрица ${method}`}><g ref={group}>
        {columns.map((name,i)=><text className="map-label" key={name}
          transform={`translate(${labelWidth+(i+.5)*cellWidth},${headerHeight-8}) rotate(-55)`}>{name}</text>)}
        {matrix.map(({name,values},i)=><g key={name}>
          <text className="map-label map-row" x={labelWidth-10} y={headerHeight+(i+.5)*cellHeight}>{name}</text>
          {values.map((value,j)=>{
            const x=labelWidth+j*cellWidth,y=headerHeight+i*cellHeight;
            return <g className="map-cell" key={j}><title>{name} × {columns[j]} · {exact(value)}</title>
              <rect {...{x,y}} width={cellWidth} height={cellHeight} fill={heatColor(value)}/>
              <text x={x+cellWidth/2} y={y+cellHeight/2}>{fmt(value,2)}</text>
            </g>;
          })}
        </g>)}
      </g></svg>
    </div>
  </>;
}

function Correlations({rows,numeric,targets=[]}) {
  const [method,setMethod]=useState('pearson');
  const columns=targets.length?targets:numeric;
  const matrix=useMemo(()=>correlationTable(rows,numeric,columns,method),[rows,numeric,columns,method]);
  return <>
    <label className="inline-field">Коэффициент <select aria-label="Коэффициент" value={method} onChange={e=>setMethod(e.target.value)}>
      <option value="pearson">Pearson</option><option value="spearman">Spearman</option>
    </select></label>
    {targets.length ? <div className="table-scroll"><table className="data-table heat-table">
      <thead><tr><th scope="col">Признак</th>{columns.map(name=><th key={name} scope="col">{name.replace('_test','')}</th>)}</tr></thead>
      <tbody>{matrix.map(({name,values})=><tr key={name}><th scope="row">{name}</th>
        {values.map((value,index)=><td key={index} style={{background:heatColor(value)}}
          title={`${name} × ${columns[index]} · ${exact(value)}`}>{fmt(value,2)}</td>)}</tr>)}</tbody>
    </table></div> : <Heatmap columns={columns} matrix={matrix} method={method}/>}
  </>;
}

function StatSection({title,children,open=false}) {
  const [expanded,setExpanded]=useState(open);
  return <details className="surface stat-section" open={expanded} onToggle={e=>setExpanded(e.currentTarget.open)}>
    <summary>{title}</summary>{expanded && <div className="stat-section-body">{children}</div>}
  </details>;
}

export function Statistics({data}) {
  const {rows,features,summary,issues,csv,label,participants,study}=data;
  const featureSpace = features.includes('depth_mean') ? 'RGBD' : 'RGB';
  const numeric=useMemo(()=>features.filter(name=>name!=='dominant_channel'),[features]);
  const targets=useMemo(()=>Object.keys(traits).map(key=>`${key}_test`)
    .filter(name=>rows.some(row=>Number.isFinite(toFiniteNumber(row[name])))),[rows]);
  return <>
    <div className="page-intro section-heading"><div><h1>Статистика</h1>
      <p>{label} · {fmt(rows.length,0)} изображений · {features.length} признаков {featureSpace}</p></div>
      {csv && <a className="btn" href={csv}>Скачать {featureSpace}-таблицу CSV ↓</a>}
    </div>
    {summary && <StatSection title="Сопоставление датасета" open>
      <p>{summary.images_total} файлов · {summary.matched} сопоставлено · {summary.excluded_images} исключено · {summary.excluded_csv_rows} строк CSV пропущено</p>
      {summary.has_diff_date ? <p className="caption">diff_date указан в CSV · {summary.valid_diff_date} фото с корректными значениями, в секундах</p>
        : <p className="caption">В CSV отсутствует diff_date.</p>}
      {study && <p className="caption">
        {study.participants_used} участников · {study.rows_used} фото в исследовании · Train {study.split.train} · Validation {study.split.validation} · Test {study.split.test}
      </p>}
      {summary.csv_error && <p className="error">{summary.csv_error}</p>}
      {issues?.length>0 && <div className="table-scroll"><table className="data-table">
        <thead><tr><th scope="col">Объект</th><th scope="col">Причина</th></tr></thead>
        <tbody>{issues.map(({item,reason},i)=><tr key={i}><th scope="row">{item}</th><td>{reason}</td></tr>)}</tbody>
      </table></div>}
    </StatSection>}
    {participants?.length>0 && <StatSection title="Истории участников">
      <div className="table-scroll"><table className="data-table">
        <thead><tr><th scope="col">Участник</th><th scope="col">Фото</th><th scope="col">С корректным diff_date</th><th scope="col">Учитывается</th></tr></thead>
        <tbody>{participants.map(row=><tr key={row.participant_id}><th scope="row">{row.participant_id}</th>
          <td>{row.photos}</td><td>{row.timed ?? '—'}</td>
          <td>{row.eligible ? 'Да' : row.conflicting_scores ? 'Разные оценки OCEAN' : 'Нет корректного diff_date'}</td>
        </tr>)}</tbody>
      </table></div>
    </StatSection>}
    {rows.length>0 && <StatSection title={"Описательная статистика "+featureSpace} open>
      <Dominant rows={rows}/><Descriptive rows={rows} columns={numeric}/>
    </StatSection>}
    {rows.length>1 && <>
      <StatSection title={"Распределения "+featureSpace}><Distribution rows={rows} columns={numeric}/></StatSection>
      <StatSection title={"Корреляции признаков "+featureSpace}><Correlations rows={rows} numeric={numeric}/></StatSection>
      {!!targets.length && <>
        <StatSection title="Оценки Big Five">
          <Descriptive rows={rows} columns={targets}/><Distribution rows={rows} columns={targets}/>
        </StatSection>
        <StatSection title={"Связь "+featureSpace+" с Big Five"}><Correlations {...{rows,numeric,targets}}/></StatSection>
      </>}
      <StatSection title="Точечные диаграммы"><Scatter rows={rows} columns={numeric} targets={targets.length?targets:numeric.slice(0,3)}/></StatSection>
    </>}
  </>;
}
