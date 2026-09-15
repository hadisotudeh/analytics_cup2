"""Self-contained browser playback for one parsed tracking interval."""
import json
from html import escape

import pandas as pd
from IPython.display import HTML


def window_epv_for(possessions):
    """Sum attacking-team for deltas once per possession; missing data stays missing."""
    columns = ["period", "frame_start", "frame_end", "player_id"]
    rows = possessions.drop_duplicates([c for c in columns if c in possessions])
    def component(delta, end, start):
        values = pd.to_numeric(rows[delta], errors="coerce") if delta in rows else pd.Series(float("nan"), index=rows.index)
        if end in rows and start in rows:
            derived = pd.to_numeric(rows[end], errors="coerce") - pd.to_numeric(rows[start], errors="coerce")
            values = values.fillna(derived)
        return float(values.sum()) if len(values) and values.notna().all() else None
    possession = component("possession_epv_delta_for", "possession_epv_for_end", "possession_epv_for_start")
    reception = component("pass_epv_delta_for", "pass_reception_epv_for", "possession_epv_for_end")
    return {"possession": possession, "pass_reception": reception,
            "total": possession + reception if possession is not None and reception is not None else None}


def animation_html(tracking, lineup, metadata, defending_team, formation, ball=None, events=None, window_duration=None, window_epv=None, organized=True, phases=None):
    numbers = lineup.set_index('player_id')['jersey_number'].to_dict()
    teams = {}
    for side in ('home_team', 'away_team'):
        name = metadata[side]['name']
        teams[name] = dict(name=name, defending=name == defending_team,
                           shirt=metadata[f'{side}_kit']['jersey_color'],
                           ink=metadata[f'{side}_kit']['number_color'])
    period = int(tracking.iloc[0]["period"])
    home_sign = 1 if metadata["home_team_side"][period - 1] == "left_to_right" else -1
    sign = home_sign if defending_team == metadata["home_team"]["name"] else -home_sign
    ball_lookup = {}
    if ball is not None:
        for row in ball.loc[ball.period.eq(period) & ball.frame.between(tracking.frame.min(), tracking.frame.max())].itertuples():
            if pd.notna(row.x) and pd.notna(row.y):
                ball_lookup[int(row.frame)] = dict(x=-row.y * sign, y=row.x * sign,
                    z=float(row.z) if pd.notna(row.z) else None,
                    detected=bool(row.is_detected) if pd.notna(row.is_detected) else None)
    event_records = []
    if events is not None:
        active = events.loc[events.period.eq(period)
                            & events.frame_start.le(tracking.frame.max())
                            & events.frame_end.ge(tracking.frame.min())
                            & events.event_type.isin(["player_possession", "off_ball_run", "passing_option", "on_ball_engagement"])]
        columns = [c for c in ["event_id", "event_type", "event_subtype", "frame_start", "frame_end",
                               "player_id", "player_name", "player_in_possession_id", "player_in_possession_name",
                               "player_targeted_id", "player_targeted_name", "end_type", "pass_outcome",
                               "start_type", "pass_direction_received", "pass_range_received", "high_pass",
                               "lead_to_shot", "lead_to_goal", "trajectory_direction", "in_to_out", "out_to_in",
                               "reception_difficulty_start", "time_to_impact_start", "time_to_impact_end",
                               "passing_option_ease_start", "passing_option_ease_end",
                               "overall_pressure_start", "overall_pressure_end",
                               "team_in_possession_phase_type", "team_out_of_possession_phase_type",
                               "first_line_break", "first_line_break_type", "second_last_line_break",
                               "second_last_line_break_type", "last_line_break", "last_line_break_type"] if c in active]
        event_records = json.loads(active[columns].to_json(orient="records"))
    phase_records = []
    if phases is not None:
        selected_phases = phases.loc[phases.period.eq(period)
                                    & phases.frame_start.le(tracking.frame.max())
                                    & phases.frame_end.gt(tracking.frame.min())]
        phase_records = json.loads(selected_phases[["frame_start", "frame_end",
            "team_in_possession_phase_type", "team_out_of_possession_phase_type"]].to_json(orient="records"))
    frames = []
    for frame, rows in tracking.sort_values('frame').groupby('frame'):
        players = []
        for row in rows.dropna(subset=['x', 'y']).itertuples():
            sign = 1 if row.team_name == defending_team else -1
            number = numbers.get(row.player_id)
            players.append(dict(id=int(row.player_id), x=-row.y * sign, y=row.x * sign,
                                number=str(int(number)) if pd.notna(number) else '?',
                                team=row.team_name))
        timestamp = rows.iloc[0].get('timestamp')
        frames.append(dict(frame=int(frame), period=int(rows.iloc[0]["period"]), players=players, ball=ball_lookup.get(int(frame)),
                           time=pd.Timestamp(timestamp).isoformat() if pd.notna(timestamp) else None))
    payload = dict(frames=frames, teams=teams, formation=formation, events=event_records, phases=phase_records,
                   window_duration=window_duration, window_epv=window_epv, organized=organized,
                   length=metadata['pitch_length'], width=metadata['pitch_width'])
    template = '''<!doctype html><html><head><style>
    body{margin:0;display:flow-root;background:white;font:12px Arial,sans-serif;color:#17212b}
    canvas{width:300px;height:470px;display:block}button{padding:5px 8px;border:1px solid #ccd2da;border-radius:5px;background:white}
    </style></head><body><div id="phase" style="line-height:1.6;padding:5px 0;font-weight:bold"></div>
    <canvas id="pitch" width="900" height="1410"></canvas>
    <div><button id="play">Play</button> <button id="restart">Restart</button>
    <span id="time"></span></div>
    <div style="margin:8px 0;line-height:1.8">
    <label style="color:#9a5a00"><input id="showpossession" type="checkbox" checked>Possession</label>
    <label style="color:#2563eb"><input id="runs" type="checkbox" checked>Runs</label>
    <label style="color:#13805e"><input id="options" type="checkbox" checked>Options</label>
    <label style="color:#c03555"><input id="engagements" type="checkbox" checked>Engagements</label>
    </div>
    <div style="margin:8px 0;padding:10px;border:1px solid #dce2e9;border-radius:8px;background:#f8fafc">
    <div id="possession" style="color:#9a5a00;line-height:1.5;margin:5px 0"></div>
    <div id="linebreaks" style="color:#704190;line-height:1.5;margin:5px 0"></div>
    <div id="actions" style="max-height:100px;overflow:auto;line-height:1.5;margin-top:6px"></div>
    <div id="possessiondetails" style="line-height:1.5;margin:5px 0"></div>
    </div>
    <script>
    const d=__DATA__,c=document.getElementById('pitch'),ctx=c.getContext('2d');ctx.scale(3,3);
    const play=document.getElementById('play');
    let index=0,running=false,last=null,elapsed=0;
    const scale=Math.min(270/d.width,350/d.length),X=x=>150+x*scale,Y=y=>265-y*scale;
    function line(x1,y1,x2,y2){ctx.beginPath();ctx.moveTo(X(x1),Y(y1));ctx.lineTo(X(x2),Y(y2));ctx.stroke()}
    function box(x,y,w,h){ctx.strokeRect(X(x),Y(y+h),w*scale,h*scale)}
    function circle(x,y,r){ctx.beginPath();ctx.arc(X(x),Y(y),r*scale,0,2*Math.PI);ctx.stroke()}
    const pretty=value=>String(value||'Unavailable').replaceAll('_',' ');
    const isTrue=value=>value===true||value===1||String(value).toLowerCase()==='true';
    function annotation(actor,text,color,offset=18){
      ctx.font='bold 8px Arial';
      const words=text.split(' '),lines=[];let current='';
      for(const word of words){const next=current?current+' '+word:word;if(current&&ctx.measureText(next).width>140){lines.push(current);current=word}else current=next}if(current)lines.push(current);
      lines.forEach((value,i)=>{const w=ctx.measureText(value).width,x=Math.max(w/2+3,Math.min(297-w/2,X(actor.x))),y=Math.max(95,Math.min(435-lines.length*11,Y(actor.y)+offset))+i*11;
        ctx.fillStyle='rgba(255,255,255,.94)';ctx.fillRect(x-w/2-2,y-9,w+4,12);ctx.fillStyle=color;ctx.fillText(value,x,y)});
    }
    function draw(){
      ctx.clearRect(0,0,300,470);ctx.fillStyle='white';ctx.fillRect(0,0,300,470);
      ctx.fillStyle='#17212b';ctx.font='bold 14px Arial';ctx.textAlign='center';ctx.fillText(d.organized?d.formation:'Unorganized defense',150,17);
      const current=d.frames[index];
      let clock='Time unavailable';
      if(current.time){const parts=current.time.split('T')[1].split(':');const minutes=Number(parts[0])*60+Number(parts[1]);clock=String(minutes).padStart(2,'0')+':'+String(Math.floor(Number(parts[2]))).padStart(2,'0')}
      ctx.fillStyle='#596574';ctx.font='11px Arial';ctx.fillText('Period '+current.period+' | Match time '+clock,150,33);
      ctx.font='10px Arial';ctx.fillText('Window duration: '+(d.window_duration===null?duration():d.window_duration).toFixed(1)+' s',150,47);
      if(d.window_epv){
        ctx.fillStyle='#17212b';ctx.font='bold 11px Arial';ctx.fillText('EPV Danger: '+formatEPV(d.window_epv.total),150,62);
      }
      ctx.strokeStyle='#9aa3ad';ctx.lineWidth=.8;
      box(-d.width/2,-d.length/2,d.width,d.length);line(-d.width/2,0,d.width/2,0);circle(0,0,9.15);
      for(const end of [-1,1]){const base=end*d.length/2;
        for(const [w,h] of [[40.32,16.5],[18.32,5.5]])box(-w/2,end<0?base:base-h,w,h);
        box(-3.66,end<0?base-2:base,7.32,2);
        const spot=base-end*11;circle(0,spot,.25);
        ctx.beginPath();ctx.arc(X(0),Y(spot),9.15*scale,(end<0?217:37)*Math.PI/180,(end<0?323:143)*Math.PI/180);ctx.stroke();
      }
      const f=d.frames[index];
      const positions=new Map(f.players.map(p=>[p.id,p]));
      const active=d.events.filter(e=>e.frame_start<=f.frame&&e.frame_end>=f.frame);
      const phase=d.phases.filter(p=>p.frame_start<=f.frame&&f.frame<p.frame_end).sort((a,b)=>b.frame_start-a.frame_start)[0]
        ||(!d.phases.length?active.find(e=>e.event_type==='player_possession'):null);
      const phasePanel=document.getElementById('phase');phasePanel.replaceChildren();
      for(const [label,key] of [['Defending phase','team_out_of_possession_phase_type']]){
        const row=document.createElement('div');row.textContent=label+': '+pretty(phase?.[key]);phasePanel.appendChild(row);
      }
      const notes=[],labels=[];
      const breaksPanel=document.getElementById('linebreaks');breaksPanel.replaceChildren();
      const actualBreaks=active.filter(e=>e.event_type==='player_possession'&&e.end_type==='pass'&&e.pass_outcome==='successful'&&['first','second_last','last'].some(k=>isTrue(e[k+'_line_break'])));
      for(const e of active.filter(e=>['player_possession','passing_option'].includes(e.event_type))){
        if(e.event_type==='passing_option'&&!document.getElementById('options').checked)continue;
        if(e.event_type==='passing_option'&&actualBreaks.some(p=>p.player_targeted_id===e.player_id&&p.player_id===e.player_in_possession_id))continue;
        const breaks=['first','second_last','last'].filter(k=>isTrue(e[k+'_line_break']));
        if(!breaks.length)continue;
        const heading=e.event_type==='passing_option'?'Potential line break: ':'Line break: ';
        const text=breaks.map(k=>pretty(k)+(e[k+'_line_break_type']?' / '+pretty(e[k+'_line_break_type']):'')).join(', ');
        let subject='';
        if(e.event_type==='passing_option'){
          const actor=positions.get(e.player_id);
          subject=(actor?'#'+actor.number+' ':'')+(e.player_name||'Player '+e.player_id)+' — ';
        }else if(e.end_type==='pass'&&e.player_targeted_id!=null){
          const receiver=positions.get(e.player_targeted_id);
          subject=(e.pass_outcome==='successful'?'Receiver ':'Pass target ')+(receiver?'#'+receiver.number+' ':'')+(e.player_targeted_name||'Player '+e.player_targeted_id)+' — ';
        }
        const row=document.createElement('div');row.textContent=heading+subject+text;breaksPanel.appendChild(row);
      }
      if(!breaksPanel.childElementCount)breaksPanel.textContent='No line breaks flagged in active events.';
      for(const e of active){
        const actor=positions.get(e.player_id),carrier=positions.get(e.player_in_possession_id);
        if(!actor)continue;
        let color=null,label=null;
        if(e.event_type==='off_ball_run'&&document.getElementById('runs').checked){
          color='#2563eb';label='Run';ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.beginPath();let first=true;
          for(let j=0;j<=index;j++){if(d.frames[j].frame<e.frame_start)continue;const p=d.frames[j].players.find(p=>p.id===e.player_id);if(!p){first=true;continue}if(first){ctx.moveTo(X(p.x),Y(p.y));first=false}else ctx.lineTo(X(p.x),Y(p.y))}ctx.stroke();
        }
        if(e.event_type==='passing_option'&&document.getElementById('options').checked){
          color='#13805e';label='Passing option';if(carrier){ctx.strokeStyle=color;ctx.lineWidth=1;ctx.setLineDash([3,3]);line(carrier.x,carrier.y,actor.x,actor.y);ctx.setLineDash([])}
        }
        if(e.event_type==='on_ball_engagement'&&document.getElementById('engagements').checked){
          color='#c03555';label=pretty(e.event_subtype);labels.push({actor,text:label,color,offset:18});
          if(carrier){ctx.strokeStyle=color;ctx.lineWidth=1.2;line(actor.x,actor.y,carrier.x,carrier.y)}
        }
        if(color){ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(X(actor.x),Y(actor.y),9,0,2*Math.PI);ctx.stroke();notes.push({color,text:label+' | #'+actor.number+' '+(e.player_name||'')+(e.event_type==='off_ball_run'&&e.event_subtype?' | '+e.event_subtype.replaceAll('_',' '):'')})}
      }
      ctx.lineWidth=.8;
      for(const p of f.players){const kit=d.teams[p.team];ctx.beginPath();ctx.arc(X(p.x),Y(p.y),6.8,0,Math.PI*2);ctx.fillStyle=kit.shirt;ctx.fill();ctx.strokeStyle='#222';ctx.stroke();ctx.fillStyle=kit.ink;ctx.font='bold 7px Arial';ctx.textBaseline='middle';ctx.fillText(p.number,X(p.x),Y(p.y));ctx.textBaseline='alphabetic'}
      const possession=active.filter(e=>e.event_type==='player_possession').sort((a,b)=>b.frame_start-a.frame_start)[0];
      const possessionInfo=document.getElementById('possession');
      const showPossession=document.getElementById('showpossession').checked;
      possessionInfo.style.display=showPossession?'block':'none';
      const details=document.getElementById('possessiondetails');details.replaceChildren();
      details.style.display=showPossession?'block':'none';
      if(possession&&showPossession){
        for(const [key,label] of [
          ['start_type','Start type'],['end_type','End type'],
          ['pass_direction_received','Pass direction received'],['pass_range_received','Pass range received'],
          ['pass_outcome','Pass outcome'],['high_pass','High pass'],
          ['lead_to_shot','Lead to shot'],['lead_to_goal','Lead to goal'],
          ['trajectory_direction','Trajectory direction'],['in_to_out','In to out'],['out_to_in','Out to in'],
          ['reception_difficulty_start','Reception difficulty at start'],
          ['time_to_impact_start','Time to impact at start'],['time_to_impact_end','Time to impact at end'],
          ['passing_option_ease_start','Passing option ease at start'],['passing_option_ease_end','Passing option ease at end'],
          ['overall_pressure_start','Overall pressure at start'],['overall_pressure_end','Overall pressure at end']
        ]){
          const value=possession[key];
          if(value==null||value===false||String(value).trim()===''||String(value).toLowerCase()==='false')continue;
          const row=document.createElement('div');row.textContent=label+': '+(value===true?'Yes':pretty(value));details.appendChild(row);
        }
      }
      if(possession&&showPossession){
        const carrier=positions.get(possession.player_id);
        const subtype=possession.event_subtype;
        possessionInfo.textContent='In possession: '+(carrier?'#'+carrier.number+' ':'')+(possession.player_name||'Player '+possession.player_id)+(subtype?' | Subtype: '+pretty(subtype):'');
        if(carrier){
          ctx.strokeStyle='#c07b00';ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(X(carrier.x),Y(carrier.y),10.5,0,2*Math.PI);ctx.stroke();
        }
      }else{possessionInfo.textContent='No active player-possession event at this time.'}
      for(const label of labels)annotation(label.actor,label.text,label.color,label.offset);
      if(f.ball){ctx.beginPath();ctx.arc(X(f.ball.x),Y(f.ball.y),3.2,0,2*Math.PI);ctx.fillStyle='#ffcd38';ctx.fill();ctx.strokeStyle='#111';ctx.lineWidth=1;ctx.stroke();}
      const list=document.getElementById('actions');list.replaceChildren();
      for(const note of notes){const row=document.createElement('div');row.style.color=note.color;row.textContent=note.text;list.appendChild(row)}
      if(!notes.length)list.textContent='No active events in the enabled layers.';
      const seconds=f.time?(Date.parse(f.time)-Date.parse(d.frames[0].time))/1000:(f.frame-d.frames[0].frame)/10;
      document.getElementById('time').textContent=seconds.toFixed(1)+' s / '+duration().toFixed(1)+' s';
    }
    function duration(){const a=d.frames[0],b=d.frames[d.frames.length-1];return a.time&&b.time?(Date.parse(b.time)-Date.parse(a.time))/1000:(b.frame-a.frame)/10}
    function delay(){const a=d.frames[index],b=d.frames[index+1];return a.time&&b.time?Math.max(1,Date.parse(b.time)-Date.parse(a.time)):Math.max(1,(b.frame-a.frame)*100)}
    function stop(){running=false;play.textContent='Play';last=null}
    function tick(now){if(!running)return;if(last!==null)elapsed+=now-last;last=now;
      while(index<d.frames.length-1&&elapsed>=delay()){elapsed-=delay();index++;draw()}
      if(index===d.frames.length-1){stop();return}requestAnimationFrame(tick)}
    play.onclick=()=>{if(running){stop();return}if(index===d.frames.length-1){index=0;elapsed=0;draw()}running=true;play.textContent='Pause';last=null;requestAnimationFrame(tick)};
    document.getElementById('restart').onclick=()=>{stop();index=0;elapsed=0;draw()};
    for(const id of ["runs","options","engagements","showpossession"])document.getElementById(id).onchange=draw;
    const formatEPV=value=>value===null||value===undefined?'Unavailable':(value>=0?'+':'')+value.toFixed(4);
    play.disabled=d.frames.length<2;draw();
    const reportHeight=()=>parent.postMessage({type:'defense-animation-height',height:Math.ceil(document.body.getBoundingClientRect().height)},'*');
    new ResizeObserver(reportHeight).observe(document.body);
    window.addEventListener('message',event=>{if(event.source===parent&&event.data==='measure-defense-animation')reportHeight()});
    </script></body></html>'''
    document = template.replace('__DATA__', json.dumps(payload).replace('<', '\\u003c'))
    resize_handler = """const frame=this;
    if(!frame._resizeListener){frame._resizeListener=event=>{
      if(!frame.isConnected){window.removeEventListener('message',frame._resizeListener);return;}
      if(event.source===frame.contentWindow&&event.data?.type==='defense-animation-height'&&Number.isFinite(event.data.height)&&event.data.height>0){frame.style.height=(event.data.height+2)+'px';}
    };window.addEventListener('message',frame._resizeListener);}
    frame.contentWindow.postMessage('measure-defense-animation','*');"""
    return HTML('<iframe title="Defensive moment animation" sandbox="allow-scripts" '
                'style="width:310px;height:1030px;border:0;display:block" onload="'
                + escape(resize_handler, quote=True) + '" srcdoc="'
                + escape(document, quote=True) + '"></iframe>')
