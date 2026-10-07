// One dot per window. Horizontal brushing selects an inclusive gap range.
function render({ model, el }) {
  const NS = 'http://www.w3.org/2000/svg';
  const root = document.createElement('div');
  root.style.cssText = 'font:12px Arial,sans-serif;max-width:740px;width:100%;color:#17212b';
  const heading = document.createElement('strong');
  const hint = document.createElement('div');
  hint.textContent = 'Drag horizontally to select a gap range. Click a dot for that value. Clear selection to show all windows.';
  hint.style.cssText = 'margin:6px 0;color:#596574';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 720 170');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Defending-team gap strip plot; drag horizontally to filter moments');
  svg.style.cssText = 'width:100%;display:block;touch-action:none;cursor:crosshair;user-select:none';
  svg.tabIndex = 0;
  const footer = document.createElement('div');
  const status = document.createElement('span');
  status.setAttribute('aria-live', 'polite');
  const clear = document.createElement('button');
  clear.textContent = 'Clear selection';
  clear.style.cssText = 'margin-left:12px;padding:4px 8px';
  footer.append(status, clear);
  root.append(heading, hint, svg, footer);
  el.append(root);
  const left = 50, right = 690, baseline = 78;
  let domain = [0, 1], drag = null;
  function points() { return model.get('points').filter(p => Number.isFinite(p.value)); }
  function x(value) { return left + (value - domain[0]) / (domain[1] - domain[0]) * (right - left); }
  function value(px) { return domain[0] + (px - left) / (right - left) * (domain[1] - domain[0]); }
  function coordinate(event) {
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return Math.max(left, Math.min(right, p.x));
  }
  function node(tag, attrs, text) {
    const element = document.createElementNS(NS, tag);
    for (const [key, v] of Object.entries(attrs)) element.setAttribute(key, String(v));
    if (text !== undefined) element.textContent = text;
    svg.append(element);
    return element;
  }
  function setSelection(bounds) {
    model.set('selection', bounds);
    model.save_changes();
    draw();
  }
  function jitter(key) {
    let hash = 2166136261;
    for (const char of key) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
    return ((hash >>> 0) % 1001 / 1000 - .5) * 42;
  }
  function draw() {
    svg.replaceChildren();
    heading.textContent = model.get('title');
    const data = points(), disabled = model.get('disabled');
    const selection = drag ? [value(Math.min(drag.start, drag.end)), value(Math.max(drag.start, drag.end))] : model.get('selection');
    clear.disabled = disabled || !model.get('selection').length;
    if (!data.length || disabled) {
      node('text', { x: 360, y: 75, 'text-anchor': 'middle', fill: '#596574' }, model.get('message') || 'No measured gaps for these filters.');
      status.textContent = 'No selectable windows';
      return;
    }
    const maximum = Math.max(...data.map(p => p.value));
    domain = [0, Math.max(1, maximum * 1.04)];
    const rule = model.get('threshold');
    function selected(v) {
      if (selection.length === 2) return v >= selection[0] && v <= selection[1];
      if (!rule.enabled) return true;
      return ({ '>': v > rule.value, '>=': v >= rule.value, '<': v < rule.value, '<=': v <= rule.value })[rule.operator];
    }
    if (selection.length === 2) {
      node('rect', {x: Math.max(left, x(selection[0])), y: 36,
        width: Math.max(0, Math.min(right, x(selection[1])) - Math.max(left, x(selection[0]))),
        height: 84, fill: '#dbeafe', stroke: '#2563eb', 'stroke-width': 1});
    }
    node('line', {x1:left, x2:right, y1:baseline, y2:baseline, stroke:'#e2e8f0'});
    for (const p of data) {
      const dot = node('circle', {cx:x(p.value), cy:baseline+jitter(p.key), r:3.4,
        fill:selected(p.value)?'#2563eb':'#cbd5e1', opacity:selected(p.value)?.75:.35, 'data-window':p.key});
      const title=document.createElementNS(NS,'title');
      title.textContent=`${p.value.toFixed(2)} m · ${p.label}`;
      dot.append(title);
    }
    if (rule.enabled && !selection.length && rule.value <= domain[1]) {
      node('line', {x1:x(rule.value), x2:x(rule.value), y1:32, y2:123, stroke:'#dc2626', 'stroke-dasharray':'4 3'});
    }
    node('line', {x1:left,x2:right,y1:123,y2:123,stroke:'#94a3b8'});
    for (let i=0;i<=5;i++) {
      const v=domain[1]*i/5, px=x(v);
      node('line',{x1:px,x2:px,y1:123,y2:128,stroke:'#94a3b8'});
      node('text',{x:px,y:142,'text-anchor':'middle',fill:'#596574'},v.toFixed(1));
    }
    node('text',{x:370,y:163,'text-anchor':'middle'},model.get('axis_label'));
    const n=data.filter(p=>selected(p.value)).length;
    status.textContent = `${n} / ${data.length} measured windows` +
      (selection.length ? ` · selected ${selection[0].toFixed(2)}–${selection[1].toFixed(2)} m` : '');
  }
  function down(event) {
    if (event.button !== 0 || model.get('disabled') || !points().length) return;
    event.preventDefault();
    const px=coordinate(event); drag={start:px,end:px};
    try { svg.setPointerCapture(event.pointerId); } catch (_) { /* Synthetic test events have no active pointer. */ }
    draw();
  }
  function move(event) { if(drag){drag.end=coordinate(event);draw();} }
  function up(event) {
    if(!drag)return;
    drag.end=coordinate(event);
    const {start,end}=drag;drag=null;
    if(Math.abs(end-start)<3){
      const nearest=points().reduce((best,p)=>!best||Math.abs(x(p.value)-end)<Math.abs(x(best.value)-end)?p:best,null);
      setSelection(nearest&&Math.abs(x(nearest.value)-end)<=8?[nearest.value,nearest.value]:[]);
    }else setSelection([value(Math.min(start,end)),value(Math.max(start,end))]);
  }
  function cancel(){drag=null;draw();}
  function clearSelection(){setSelection([]);}
  function key(event){if(event.key==='Escape')clearSelection();}
  svg.addEventListener('pointerdown',down);svg.addEventListener('pointermove',move);
  svg.addEventListener('pointerup',up);svg.addEventListener('pointercancel',cancel);
  svg.addEventListener('keydown',key);clear.addEventListener('click',clearSelection);
  const traits=['points','selection','threshold','title','axis_label','disabled','message'];
  for(const name of traits)model.on(`change:${name}`,draw);
  draw();
  return ()=>{
    for(const name of traits)model.off(`change:${name}`,draw);
    svg.removeEventListener('pointerdown',down);svg.removeEventListener('pointermove',move);
    svg.removeEventListener('pointerup',up);svg.removeEventListener('pointercancel',cancel);
    svg.removeEventListener('keydown',key);clear.removeEventListener('click',clearSelection);
    root.remove();
  };
}
export default { render };
