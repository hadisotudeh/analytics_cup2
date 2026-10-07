export default function(component) {
  const {data, parentElement, setStateValue, setTriggerValue} = component;
  const NS='http://www.w3.org/2000/svg';
  const root=document.createElement('div');
  root.style.cssText='font:12px Arial,sans-serif;color:#17212b';
  parentElement.appendChild(root);
  const toolbar=document.createElement('div');
  toolbar.style.cssText='display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0';
  const status=document.createElement('span'); status.setAttribute('aria-live','polite');
  const clear=document.createElement('button'); clear.textContent='Clear feature filters';
  clear.style.cssText='padding:5px 8px;border:1px solid #ccd2da;border-radius:5px;background:white;cursor:pointer';
  toolbar.append(status,clear);root.append(toolbar);
  const scroll=document.createElement('div');scroll.style.overflowX='auto';root.append(scroll);
  const svg=document.createElementNS(NS,'svg');scroll.append(svg);
  const axes=data.axes, rows=data.rows, width=Math.max(640,axes.length*150);
  const top=82,bottom=352,missingY=390,height=468;
  svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
  svg.setAttribute('role','group');svg.setAttribute('aria-label','Parallel coordinates with feature distributions. Use range inputs below for keyboard filtering.');
  svg.style.cssText=`width:100%;min-width:${width}px;display:block;touch-action:none;user-select:none`;
  let ranges=structuredClone(data.ranges||{}), drag=null;
  let visibleAxes=axes.map((a,i)=>i);
  const x=i=>visibleAxes.length===1?width/2:65+visibleAxes.indexOf(i)*(width-130)/(visibleAxes.length-1);
  const y=(v,a)=>v===null?missingY:bottom-(v-a.low)/(a.high-a.low)*(bottom-top);
  const value=(py,a)=>a.low+(bottom-py)/(bottom-top)*(a.high-a.low);
  const fmt=v=>Number(v.toFixed(1)).toLocaleString();
  const matches=row=>row.highlighted&&axes.every((a,i)=>!ranges[a.key] ||
    (row.values[i]!==null&&row.values[i]>=ranges[a.key][0]&&row.values[i]<=ranges[a.key][1]));
  function node(parent,tag,attrs={},text){
    const el=document.createElementNS(NS,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    if(text!==undefined)el.textContent=text;parent.append(el);return el;
  }
  function commit(){setStateValue('ranges',structuredClone(ranges));}
  clear.onclick=()=>{ranges={};draw();commit();};
  function draw(){
    svg.replaceChildren();
    const selectedRows=rows.filter(matches);
    visibleAxes=axes.map((a,i)=>i).filter(i=>selectedRows.some(row=>row.values[i]!==null));
    // Preserve the axes during an empty result so brushes can still be adjusted.
    if(!selectedRows.length)visibleAxes=axes.map((a,i)=>i);
    status.textContent=`${selectedRows.length.toLocaleString()} / ${rows.length.toLocaleString()} windows`;
    const opacity=Math.max(.05,Math.min(.65,3/Math.sqrt(selectedRows.length||1)));
    root.querySelectorAll('[data-range-axis]').forEach(el=>{el.style.display=visibleAxes.includes(Number(el.dataset.rangeAxis))?'flex':'none';});
    const lines=node(svg,'g',{'fill':'none'});
    for(const row of selectedRows){
      const path=node(lines,'polyline',{points:visibleAxes.map(i=>`${x(i)},${y(row.values[i],axes[i])}`).join(' '),
        stroke:'#2563eb','stroke-opacity':opacity,
        'stroke-width':1.2,'stroke-dasharray':visibleAxes.some(i=>row.values[i]===null)?'3 3':'',
        'pointer-events':'stroke',cursor:'pointer',tabindex:0,role:'button','aria-label':'Show window on pitch: '+row.label});
      node(path,'title',{},row.label+'\n'+axes.map((a,i)=>a.label+': '+(row.values[i]===null?'Missing':fmt(row.values[i])+' '+a.unit)).join('\n'));
      path.onclick=()=>setTriggerValue('window_click',row.id);
      path.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setTriggerValue('window_click',row.id);}};
      path.onmouseenter=()=>{path.setAttribute('stroke','#0f172a');path.setAttribute('stroke-width','3');path.setAttribute('stroke-opacity','1');};
      path.onmouseleave=()=>{path.setAttribute('stroke','#2563eb');path.setAttribute('stroke-width','1.2');path.setAttribute('stroke-opacity',String(opacity));};
    }
    visibleAxes.forEach(i=>{
      const a=axes[i], px=x(i);
      const values=selectedRows.map(row=>row.values[i]).filter(v=>v!==null).sort((a,b)=>a-b);
      const quantile=p=>{const n=(values.length-1)*p,k=Math.floor(n);return values[k]+(values[Math.ceil(n)]-values[k])*(n-k);};
      const quartiles=values.length?[.25,.5,.75].map(quantile):null;
      node(svg,'text',{x:px,y:20,'text-anchor':'middle','font-weight':'bold'},a.label);
      node(svg,'text',{x:px,y:38,'text-anchor':'middle',fill:'#64748b'},a.unit);
      node(svg,'text',{x:px,y:56,'text-anchor':'middle',fill:'#64748b'},`${values.length.toLocaleString()} measured`);
      node(svg,'line',{x1:px,y1:top,x2:px,y2:bottom,stroke:'#64748b'});
      if(quartiles){
        node(svg,'rect',{x:px-5,y:y(quartiles[2],a),width:10,height:Math.max(2,y(quartiles[0],a)-y(quartiles[2],a)),fill:'#0f766e',opacity:.35});
        node(svg,'line',{x1:px-9,x2:px+9,y1:y(quartiles[1],a),y2:y(quartiles[1],a),stroke:'#0f766e','stroke-width':3});
      }
      for(let j=0;j<=4;j++){
        const v=a.low+(a.high-a.low)*j/4;
        node(svg,'text',{x:px-12,y:y(v,a)+4,'text-anchor':'end',fill:'#475569','font-size':10,stroke:'white','stroke-width':3,'paint-order':'stroke'},fmt(v));
      }
      node(svg,'text',{x:px,y:missingY+19,'text-anchor':'middle',fill:'#64748b','font-size':10},`Missing: ${selectedRows.length-values.length}`);
      node(svg,'circle',{cx:px,cy:missingY,r:3,fill:'#94a3b8'});
      node(svg,'text',{x:px,y:439,'text-anchor':'middle',fill:'#0f766e'},quartiles?`Median ${fmt(quartiles[1])}`:'No matching windows');
      const bounds=ranges[a.key];
      if(bounds){
        node(svg,'rect',{x:px-10,y:y(bounds[1],a),width:20,height:Math.max(2,y(bounds[0],a)-y(bounds[1],a)),fill:'#2563eb',opacity:.3,stroke:'#1d4ed8'});
        node(svg,'text',{x:px,y:459,'text-anchor':'middle',fill:'#1d4ed8','font-size':10},`${fmt(bounds[0])}–${fmt(bounds[1])}`);
      }
      const hit=node(svg,'rect',{x:px-11,y:top-3,width:45,height:bottom-top+6,fill:'transparent',cursor:'crosshair'});
      hit.onpointerdown=e=>{
        const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
        drag={axis:i,start:Math.max(top,Math.min(bottom,point.y))};svg.setPointerCapture(e.pointerId);e.preventDefault();
      };
      hit.ondblclick=()=>{delete ranges[a.key];draw();commit();};
    });
  }
  svg.onpointermove=e=>{
    if(!drag)return;
    const py=Math.max(top,Math.min(bottom,new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()).y));
    const a=axes[drag.axis];ranges[a.key]=[value(Math.max(drag.start,py),a),value(Math.min(drag.start,py),a)];draw();
  };
  svg.onpointerup=e=>{if(!drag)return;drag=null;if(svg.hasPointerCapture(e.pointerId))svg.releasePointerCapture(e.pointerId);commit();};
  svg.onpointercancel=()=>{drag=null;ranges=structuredClone(data.ranges||{});draw();};
  const legend=document.createElement('p');
  legend.textContent='Selected windows only · Green band: middle 50% · Green mark: median · Dashed lines: missing measurements';
  legend.style.cssText='color:#64748b;line-height:1.5;margin:4px 0 10px';root.append(legend);
  const details=document.createElement('details'), summary=document.createElement('summary');summary.textContent='Set exact ranges';details.append(summary);root.append(details);
  axes.forEach((a,i)=>{
    const line=document.createElement('div');line.style.cssText='display:flex;align-items:center;gap:8px;margin:8px 0;flex-wrap:wrap';
    line.dataset.rangeAxis=i;
    const label=document.createElement('span');label.textContent=a.label+' ('+a.unit+')';label.style.minWidth='140px';line.append(label);
    const inputs=['Minimum','Maximum'].map((name,i)=>{const input=document.createElement('input');input.type='number';input.step='any';input.value=(ranges[a.key]||[a.low,a.high])[i];input.setAttribute('aria-label',name+' '+a.label);input.style.width='85px';line.append(input);return input;});
    const apply=document.createElement('button');apply.textContent='Apply';apply.onclick=()=>{if(inputs.some(el=>el.value===''||!el.checkValidity()))return;const values=inputs.map(el=>Number(el.value));if(values.every(Number.isFinite)){ranges[a.key]=values.sort((a,b)=>a-b);draw();commit();}};
    const reset=document.createElement('button');reset.textContent='Reset';reset.onclick=()=>{delete ranges[a.key];draw();commit();};line.append(apply,reset);details.append(line);
  });
  draw();
  return ()=>root.remove();
}
