"""Self-contained browser playback for one parsed tracking interval."""
import json
import re
from html import escape

import numpy as np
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


def average_defender_positions(tracking, lineup, defending_team):
    """Mean available x/y per outfield defender over the supplied window."""
    keepers = lineup.loc[lineup.skillcorner_position.eq("GK"), "player_id"]
    rows = tracking.loc[tracking.team_name.eq(defending_team)
                        & ~tracking.player_id.isin(keepers)]
    return (rows.replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y"])
            .drop_duplicates(["period", "frame", "player_id"])
            .groupby("player_id")[["x", "y"]].mean())


def defensive_line_groups(tracking, lineup, defending_team, formation):
    """Partition mean depths from own goal forward using formation group sizes."""
    label = re.sub(r"\.0$", "", str(formation).strip()).replace("-", "")
    if not re.fullmatch(r"[1-9]{2,5}", label):
        return []
    sizes = [int(digit) for digit in label]
    means = average_defender_positions(tracking, lineup, defending_team)
    # Do not invent memberships if missing players or substitutions make the
    # available roster incompatible with this window's formation.
    if len(means) != sum(sizes):
        return []
    # Parsed team-oriented x increases away from the defending team's own goal.
    players = means.sort_values("x", kind="stable").index.tolist()
    groups, offset = [], 0
    for size in sizes:
        groups.append([int(player) for player in players[offset:offset + size]])
        offset += size
    return groups


def tv_view_polygon(projection, sign):
    """Rotate a complete camera footprint into the defending team's pitch view."""
    if not isinstance(projection, dict):
        return None
    points = []
    for corner in ('top_left', 'bottom_left', 'bottom_right', 'top_right'):
        x, y = projection.get('x_' + corner), projection.get('y_' + corner)
        if x is None or y is None or not np.isfinite([x, y]).all():
            return None
        points.append(dict(x=-float(y) * sign, y=float(x) * sign))
    return points


def animation_html(tracking, lineup, metadata, defending_team, formation, ball=None, events=None, window_duration=None, window_epv=None, organized=True, phases=None, raw_html=False, defensive_activity=None, window_bounds=None, example_navigation=None):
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
    tv_lookup = {}
    if ball is not None:
        for row in ball.loc[ball.period.eq(period) & ball.frame.between(tracking.frame.min(), tracking.frame.max())].itertuples():
            tv_lookup[int(row.frame)] = tv_view_polygon(getattr(row, 'image_corners_projection', None), sign)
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
        for row in rows.replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'y']).itertuples():
            sign = 1 if row.team_name == defending_team else -1
            number = numbers.get(row.player_id)
            players.append(dict(id=int(row.player_id), x=-row.y * sign, y=row.x * sign,
                                number=str(int(number)) if pd.notna(number) else '?',
                                team=row.team_name))
        timestamp = rows.iloc[0].get('timestamp')
        frames.append(dict(frame=int(frame), period=int(rows.iloc[0]["period"]), players=players, ball=ball_lookup.get(int(frame)),
                           tv_view=tv_lookup.get(int(frame)),
                           time=pd.Timestamp(timestamp).isoformat() if pd.notna(timestamp) else None))
    window_tracking = (tracking.loc[tracking.frame.between(*window_bounds)]
                       if window_bounds is not None else tracking)
    line_groups = defensive_line_groups(window_tracking, lineup, defending_team, formation) if organized is True else []
    formation_title = f'{formation} · {defensive_activity.title()}' if defensive_activity else formation
    opponent = next(name for name in teams if name != defending_team)
    match_date = str(metadata.get('date_time') or '')[:10] or 'Date unavailable'
    payload = dict(frames=frames, teams=teams, formation=formation_title, events=event_records, phases=phase_records,
                   match_label=f'{match_date} · vs {opponent}',
                   defensive_lines=line_groups, window_bounds=window_bounds,
                   window_duration=window_duration, window_epv=window_epv, organized=organized,
                   length=metadata['pitch_length'], width=metadata['pitch_width'])
    template = '''<!doctype html><html><head><style>
    html{overflow:hidden}
    body{margin:0;display:flow-root;overflow:hidden;overflow-wrap:anywhere;background:white;font:12px Arial,sans-serif;color:#17212b}
    canvas{width:100%;height:auto;display:block;margin:0;padding:0}button{padding:5px 8px;border:1px solid #ccd2da;border-radius:5px;background:white}
    #exportstatus:empty{display:none}
    </style></head><body>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
    <div id="phase" style="line-height:1.6;padding:2px 0;font-weight:bold"></div>
    <div style="display:flex;justify-content:flex-end;align-items:center;gap:6px;margin-left:auto;flex-wrap:wrap">
    <button id="exportmp4">Export MP4</button><button id="cancelExport" hidden>Cancel export</button>
    </div></div>
    <div id="exportstatus" role="status" style="padding:5px 0;text-align:right"></div>
    <canvas id="pitch" width="1080" height="1692"></canvas>
    <div><button id="play">Play</button> <button id="restart">Restart</button>
    <span id="time"></span></div>
    <div style="margin:8px 0;line-height:1.8">
    <label style="color:#9a5a00"><input id="showpossession" type="checkbox" checked>Possession</label>
    <label style="color:#2563eb"><input id="runs" type="checkbox" checked>Runs</label>
    <label style="color:#13805e"><input id="options" type="checkbox" checked>Options</label>
    <label style="color:#c03555"><input id="engagements" type="checkbox" checked>Engagements</label>
    <label style="color:#dc2626"><input id="defenselines" type="checkbox" checked>Defensive lines</label>
    <label style="color:#dc2626"><input id="linegaps" type="checkbox" checked>Line distances</label>
    <label style="color:#64748b"><input id="tvview" type="checkbox" checked>TV view</label>
    <label style="color:#64748b"><input id="pitchzones" type="checkbox">Show pitch zones</label>
    </div>
    <div id="tvstatus" style="color:#64748b;line-height:1.6"></div>
    <div id="zonestatus" style="color:#64748b;line-height:1.6"></div>
    <div id="linegapdetails" style="color:#a51d1d;line-height:1.6;margin:6px 0"></div>
    <div style="margin:8px 0;padding:10px;border:1px solid #dce2e9;border-radius:8px;background:#f8fafc">
    <div id="possession" style="color:#9a5a00;line-height:1.5;margin:5px 0"></div>
    <div id="linebreaks" style="color:#704190;line-height:1.5;margin:5px 0"></div>
    <div id="actions" style="line-height:1.5;margin-top:6px"></div>
    <div id="possessiondetails" style="line-height:1.5;margin:5px 0"></div>
    </div>
    <script>
    const d=__DATA__,c=document.getElementById('pitch'),ctx=c.getContext('2d');ctx.scale(c.width/300,c.height/470);
    const play=document.getElementById('play');
    let index=0,running=false,last=null,elapsed=0;
    // Use the same fixed groups and pairwise complete frames as the gap explorer.
    const redLines=d.defensive_lines.filter(group=>group.length>0);
    function lineDepth(group,positions){
      const members=group.map(id=>positions.get(id));
      return members.every(p=>p&&Number.isFinite(p.x)&&Number.isFinite(p.y))
        ?members.reduce((total,p)=>total+p.y,0)/members.length:null;
    }
    const gapPairs=redLines.slice(0,-1).map((back,i)=>{
      const front=redLines[i+1],samples=[];
      for(const frame of d.frames){
        if(d.window_bounds&&(frame.frame<d.window_bounds[0]||frame.frame>d.window_bounds[1]))continue;
        const positions=new Map(frame.players.map(p=>[p.id,p]));
        const a=lineDepth(back,positions),b=lineDepth(front,positions);
        if(a!==null&&b!==null)samples.push(Math.abs(b-a));
      }
      return {back,front,label:'L'+(i+1)+'–L'+(i+2),count:samples.length,
        mean:samples.length?samples.reduce((a,b)=>a+b,0)/samples.length:null};
    });

    const scale=Math.min(284/d.width,374/d.length),X=x=>150+x*scale,Y=y=>270-y*scale;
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
      const inWindow=!d.window_bounds||(d.frames[index].frame>=d.window_bounds[0]&&d.frames[index].frame<=d.window_bounds[1]);
      const contextLabel=d.window_bounds&&d.frames[index].frame<d.window_bounds[0]?'Before selected window':'After selected window';
      ctx.fillStyle='#17212b';ctx.font='bold 14px Arial';ctx.textAlign='center';ctx.fillText(inWindow?(d.organized?d.formation:'Unorganized defense'):contextLabel,150,14);
      ctx.font='10px Arial';ctx.fillText(d.match_label,150,28,284);
      const current=d.frames[index];
      let clock='Time unavailable';
      if(current.time){const parts=current.time.split('T')[1].split(':');const minutes=Number(parts[0])*60+Number(parts[1]);clock=String(minutes).padStart(2,'0')+':'+String(Math.floor(Number(parts[2]))).padStart(2,'0')}
      ctx.fillStyle='#596574';ctx.font='11px Arial';ctx.fillText('Period '+current.period+' | Match time '+clock,150,41);
      ctx.font='10px Arial';ctx.fillText('Window duration: '+(d.window_duration===null?duration():d.window_duration).toFixed(1)+' s',150,54);
      if(d.window_epv){
        ctx.fillStyle='#17212b';ctx.font='bold 11px Arial';ctx.fillText('EPV Danger: '+formatEPV(d.window_epv.total),150,67);
      }
      const showTV=document.getElementById('tvview').checked;
      document.getElementById('tvstatus').textContent=showTV
        ?(current.tv_view?'Shaded area: visible TV view':'TV view unavailable for this frame'):'';
      if(showTV&&current.tv_view){
        ctx.save();ctx.beginPath();ctx.rect(X(-d.width/2),Y(d.length/2),d.width*scale,d.length*scale);ctx.clip();
        ctx.beginPath();current.tv_view.forEach((p,i)=>{if(i===0)ctx.moveTo(X(p.x),Y(p.y));else ctx.lineTo(X(p.x),Y(p.y))});ctx.closePath();
        ctx.fillStyle='rgba(76,133,39,0.05)';ctx.fill();ctx.restore();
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
      const showZones=document.getElementById('pitchzones').checked;
      document.getElementById('zonestatus').textContent=showZones
        ?'Pitch zones: defending team’s perspective. Wing and Half Space include both sides, matching the filters.':'';
      if(showZones){
        ctx.save();ctx.strokeStyle='#94a3b8';ctx.lineWidth=.65;ctx.setLineDash([]);
        for(const x of [-20.16,-9.16,9.16,20.16])line(x,-d.length/2,x,d.length/2);
        for(const y of [-d.length/6,d.length/6])line(-d.width/2,y,d.width/2,y);
        const bounds=[-d.width/2,-20.16,-9.16,9.16,20.16,d.width/2];
        const names=[['Wing'],['Half','Space'],['Centre'],['Half','Space'],['Wing']];
        ctx.fillStyle='#64748b';ctx.textAlign='center';ctx.font='6px Arial';
        names.forEach((words,i)=>words.forEach((word,j)=>ctx.fillText(word,X((bounds[i]+bounds[i+1])/2),Y(d.length/2-3)+j*7)));
        ctx.font='7px Arial';
        for(const [y,label] of [[d.length/3,'Attacking third'],[0,'Middle third'],[-d.length/3,'Defensive third']]){
          ctx.save();ctx.translate(X(-d.width/2)+7,Y(y));ctx.rotate(-Math.PI/2);
          ctx.fillText(label,0,0);ctx.restore();
        }
        ctx.restore();
      }
      const positions=new Map(f.players.map(p=>[p.id,p]));
      if(inWindow&&document.getElementById('defenselines').checked){
        ctx.save();ctx.strokeStyle='#dc2626';ctx.lineWidth=2;ctx.setLineDash([]);
        for(const group of d.defensive_lines){
          const members=group.map(id=>positions.get(id));
          if(!members.length||members.some(p=>!p))continue;
          if(members.length===1){const p=members[0];line(p.x-3,p.y,p.x+3,p.y);continue;}
          members.sort((a,b)=>a.x-b.x||a.id-b.id);
          ctx.beginPath();members.forEach((p,i)=>{if(i===0)ctx.moveTo(X(p.x),Y(p.y));else ctx.lineTo(X(p.x),Y(p.y))});ctx.stroke();
        }
        ctx.restore();
      }
      const gapPanel=document.getElementById('linegapdetails');gapPanel.replaceChildren();
      const showGaps=inWindow&&document.getElementById('linegaps').checked&&document.getElementById('defenselines').checked;
      gapPanel.hidden=!showGaps;
      if(showGaps){
        const heading=document.createElement('strong');heading.textContent='Red-line gaps · metres';gapPanel.appendChild(heading);
        if(!gapPairs.length){
          const row=document.createElement('div');row.textContent='Need at least two inferred red lines.';gapPanel.appendChild(row);
        }
        gapPairs.forEach((pair,i)=>{
          const a=lineDepth(pair.back,positions),b=lineDepth(pair.front,positions);
          const gap=a===null||b===null?null:Math.abs(b-a);
          const row=document.createElement('div');row.dataset.linePair=pair.label;
          row.textContent=pair.label+' · now: '+(gap===null?'Unavailable':gap.toFixed(1)+' m')
            +' · window mean: '+(pair.mean===null?'Unavailable':pair.mean.toFixed(1)+' m')
            +' ('+pair.count+' valid frames)';gapPanel.appendChild(row);
          if(gap!==null){
            ctx.save();ctx.strokeStyle='#dc2626';ctx.lineWidth=1.2;
            const x=d.width/2-3-i*3;
            line(x,a,x,b);line(x-1,a,x+1,a);line(x-1,b,x+1,b);
            const text=pair.label+' '+gap.toFixed(1)+' m';ctx.font='bold 9px Arial';
            const width=ctx.measureText(text).width,px=Math.min(296-width/2,X(x)-width/2-4),py=Y((a+b)/2);
            ctx.fillStyle='rgba(255,255,255,.92)';ctx.fillRect(px-width/2-2,py-7,width+4,13);
            ctx.fillStyle='#a51d1d';ctx.textAlign='center';ctx.fillText(text,px,py+3);ctx.restore();
          }
        });
        const note=document.createElement('div');note.style.fontSize='10px';
        note.textContent='Mean-depth spacing; lines numbered from own goal. Single-player groups count as lines.';gapPanel.appendChild(note);
      }
      const active=d.events.filter(e=>e.frame_start<=f.frame&&e.frame_end>=f.frame);
      const phase=d.phases.filter(p=>p.frame_start<=f.frame&&f.frame<p.frame_end).sort((a,b)=>b.frame_start-a.frame_start)[0]
        ||(!d.phases.length?active.find(e=>e.event_type==='player_possession'):null);
      const phasePanel=document.getElementById('phase');phasePanel.replaceChildren();
      phasePanel.textContent=pretty(phase?.team_out_of_possession_phase_type)
        .replace(/\\b\\w/g,letter=>letter.toUpperCase());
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
    for(const id of ["runs","options","engagements","showpossession","defenselines","linegaps","tvview","pitchzones"])document.getElementById(id).onchange=draw;
    const exportButton=document.getElementById('exportmp4'),cancelExport=document.getElementById('cancelExport');
    const exportStatus=document.getElementById('exportstatus'),download=document.createElement('a');
    download.hidden=true;document.body.appendChild(download);
    const mp4Type=typeof MediaRecorder!=='undefined'&&typeof c.captureStream==='function'
      ?['video/mp4;codecs=avc1.640033','video/mp4;codecs=avc1.42E033','video/mp4'].find(type=>MediaRecorder.isTypeSupported(type)):null;
    let exporting=false,cancelled=false,downloadURL=null;
    if(!mp4Type){exportButton.disabled=true;exportStatus.textContent='MP4 recording is unavailable in this browser. Open this page in a current Chrome or Safari browser.';}
    cancelExport.onclick=()=>{cancelled=true};
    document.addEventListener('visibilitychange',()=>{if(exporting&&document.hidden)cancelled=true});
    exportButton.onclick=async()=>{
      if(exporting||!mp4Type)return;
      const savedIndex=index,savedElapsed=elapsed;
      stop();exporting=true;cancelled=false;
      const controls=[play,document.getElementById('restart'),exportButton,...document.querySelectorAll('input[type=checkbox]')];
      const disabled=controls.map(control=>control.disabled);controls.forEach(control=>control.disabled=true);
      cancelExport.hidden=false;
      if(downloadURL){URL.revokeObjectURL(downloadURL);downloadURL=null}
      let stream,recorder,recordingError=null;
      try{
        index=0;elapsed=0;draw();
        stream=c.captureStream(30);
        recorder=new MediaRecorder(stream,{mimeType:mp4Type,videoBitsPerSecond:12000000});
        const chunks=[];
        const finished=new Promise(resolve=>{
          recorder.ondataavailable=event=>{if(event.data.size)chunks.push(event.data)};
          recorder.onerror=event=>{recordingError=event.error||new Error('Video encoder failed')};
          recorder.onstop=resolve;
        });
        recorder.start(1000);
        const start=performance.now(),end=duration()*1000+100;
        let nextFrame=index<d.frames.length-1?delay():Infinity;
        while(performance.now()-start<end&&!cancelled&&!recordingError){
          const time=performance.now()-start;
          while(index<d.frames.length-1&&time>=nextFrame){index++;nextFrame+=index<d.frames.length-1?delay():Infinity}
          draw();
          exportStatus.textContent='Exporting MP4: '+Math.min(100,Math.floor(time/end*100))+'% — keep this tab visible.';
          await new Promise(resolve=>setTimeout(resolve,1000/30));
        }
        if(recorder.state!=='inactive')recorder.stop();
        await finished;
        if(recordingError)throw recordingError;
        if(cancelled){exportStatus.textContent='Export cancelled. Keep this tab visible while exporting.';return}
        const blob=new Blob(chunks,{type:recorder.mimeType});
        if(!blob.size)throw new Error('The video encoder produced an empty file');
        downloadURL=URL.createObjectURL(blob);download.href=downloadURL;
        download.download='pitch-period-'+d.frames[0].period+'-frames-'+d.frames[0].frame+'-'+d.frames[d.frames.length-1].frame+'.mp4';
        download.click();
        exportStatus.textContent='';
      }catch(error){exportStatus.textContent='MP4 export failed: '+error.message+'. Try a current Chrome or Safari browser.';}
      finally{
        if(recorder&&recorder.state!=='inactive')recorder.stop();
        if(stream)stream.getTracks().forEach(track=>track.stop());
        exporting=false;cancelExport.hidden=true;
        controls.forEach((control,i)=>control.disabled=disabled[i]);
        index=savedIndex;elapsed=savedElapsed;draw();
      }
    };
    const formatEPV=value=>value===null||value===undefined?'Unavailable':(value>=0?'+':'')+value.toFixed(4);
    play.disabled=d.frames.length<2;draw();
    const reportHeight=()=>parent.postMessage({type:'defense-animation-height',height:Math.ceil(document.body.getBoundingClientRect().height)},'*');
    new ResizeObserver(reportHeight).observe(document.body);
    window.addEventListener('message',event=>{if(event.source===parent&&event.data==='measure-defense-animation')reportHeight()});
    </script></body></html>'''
    if example_navigation is not None:
        current, total = example_navigation
        navigation = (
            f'<button id="previousExample" {"disabled" if current == 0 else ""}>Previous</button> '
            f'<button id="nextExample" {"disabled" if current == total - 1 else ""}>Next</button> '
            f'<span>Example {current + 1} of {total}</span> '
        )
        template = template.replace('<button id="restart">', navigation + '<button id="restart">')
        template = template.replace("const play=document.getElementById('play');", """
        for (const [id, direction] of [['previousExample', -1], ['nextExample', 1]]) {
          document.getElementById(id).onclick=()=>parent.postMessage({type:'defense-example-navigation',direction},'*');
        }
        const play=document.getElementById('play');""")
    document = template.replace('__DATA__', json.dumps(payload).replace('<', '\\u003c'))
    resize_handler = """const frame=this;
    if(!frame._resizeListener){frame._resizeListener=event=>{
      if(!frame.isConnected){window.removeEventListener('message',frame._resizeListener);return;}
      if(event.source===frame.contentWindow&&event.data?.type==='defense-animation-height'&&Number.isFinite(event.data.height)&&event.data.height>0){frame.style.height=(event.data.height+2)+'px';}
    };window.addEventListener('message',frame._resizeListener);}
    frame.contentWindow.postMessage('measure-defense-animation','*');"""
    markup = ('<iframe title="Defensive moment animation" scrolling="no" sandbox="allow-scripts allow-downloads" '
                'style="width:100%;height:1030px;border:0;display:block;margin:0;padding:0" onload="'
                + escape(resize_handler, quote=True) + '" srcdoc="'
                + escape(document, quote=True) + '"></iframe>')
    return markup if raw_html else HTML(markup)
