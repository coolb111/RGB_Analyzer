function initCorrelationMaps() {
  document.querySelectorAll('.correlation-map').forEach((view) => {
    if (view.dataset.initialized || !view.clientWidth) return;
    view.dataset.initialized = 'true';
    const group = view.querySelector('svg g'), shell = view.parentElement;
    const width = Number(view.dataset.width), height = Number(view.dataset.height);
    let x = 0, y = 0, scale = 1, minScale = .5;
    const pointers = new Map(); let previous = null;
    const draw = () => group.setAttribute('transform', `translate(${x} ${y}) scale(${scale})`);
    function reset() { const fit = Math.min((view.clientWidth-24)/width, (view.clientHeight-24)/height, 1); minScale = Math.min(.5, fit); scale = fit; x=(view.clientWidth-width*scale)/2; y=(view.clientHeight-height*scale)/2; draw(); }
    function zoom(factor, cx, cy) { const next=Math.max(minScale,Math.min(3,scale*factor)); x=cx-(cx-x)*next/scale; y=cy-(cy-y)*next/scale; scale=next; draw(); }
    view.addEventListener('wheel', event => { event.preventDefault(); const rect=view.getBoundingClientRect(); zoom(Math.exp(-event.deltaY*.0015),event.clientX-rect.left,event.clientY-rect.top); },{passive:false});
    const relative = e => {const rect=view.getBoundingClientRect();return {x:e.clientX-rect.left,y:e.clientY-rect.top};};
    const gesture = () => { const p=[...pointers.values()]; return p.length>1 ? {x:(p[0].x+p[1].x)/2,y:(p[0].y+p[1].y)/2,d:Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y)} : {...p[0],d:0}; };
    view.addEventListener('pointerdown', e=>{if(e.pointerType==='mouse'&&e.button!==0)return;view.setPointerCapture(e.pointerId);pointers.set(e.pointerId,relative(e));previous=gesture();view.classList.add('dragging');});
    view.addEventListener('pointermove', e=>{if(!pointers.has(e.pointerId))return;pointers.set(e.pointerId,relative(e));const next=gesture();if(previous){x+=next.x-previous.x;y+=next.y-previous.y;if(next.d&&previous.d)zoom(next.d/previous.d,next.x,next.y);else draw();}previous=next;});
    function end(e){pointers.delete(e.pointerId);previous=pointers.size?gesture():null;if(!pointers.size)view.classList.remove('dragging');}
    view.addEventListener('pointerup',end);view.addEventListener('pointercancel',end);view.addEventListener('lostpointercapture',end);
    shell.querySelectorAll('[data-map-action]').forEach(button=>button.addEventListener('click',()=>{const action=button.dataset.mapAction;if(action==='reset')reset();else zoom(action==='in'?1.3:1/1.3,view.clientWidth/2,view.clientHeight/2);}));
    reset();
    let lastWidth = view.clientWidth;
    const observer = new ResizeObserver(() => {
      if (view.clientWidth && Math.abs(view.clientWidth - lastWidth) > 1) {
        lastWidth = view.clientWidth;
        reset();
      }
    });
    observer.observe(view);
    view.matrixObserver = observer;
  });
}
