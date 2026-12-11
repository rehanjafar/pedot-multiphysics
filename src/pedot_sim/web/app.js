'use strict';
const $ = id => document.getElementById(id);
const colors = {driven:'#c97038',ground:'#3265a4',teal:'#087f86',gold:'#c5a14a',muted:'#8499aa'};
const terminal = new Set(['completed','cancelled','failed','interrupted']);
let token='', defaults={}, viewerProvenance={}, selected='', cursor=-1, records=[], frames=[], current=null;
let follow=true, selectedFrame=null, replayTimer=null, generation=0, cameraRevision=0, referenceLoaded=false;
let renderedFrame='', pending=false;
const formGroups = [
 ['Geometry',[['nx','Domain width','cells',7,201,1],['ny','Domain height','cells',7,201,1],['wire_length','Wire length','cells',1,99,1],['wire_width','Wire width','odd cells',1,99,2]]],
 ['Electrical drive',[['amplitude_V','Peak amplitude','V',0,100,'any'],['offset_V','DC offset','V',-100,100,'any'],['period_steps','Drive period','model steps',.01,10000,'any'],['duty_cycle','Positive duty','fraction',.001,.999,'any']]],
 ['Aggregate dynamics',[['n_particles','Mobile inventory','aggregates',1,5000,1],['diffusion_cells2_per_step','Diffusion','cells² / step',0,100,.01],['mobility_cells2_per_V_step','Mobility','cells² / V / step',0,100,.01],['species_charge_sign','Effective carrier sign','−1, 0 or +1',-1,1,1],['attachment_probability','Attachment hazard','probability per model step',0,1,.01],['activation_voltage_V','Activation threshold','V',0,100,.01]]],
 ['Run and reproducibility',[['steps','Planned horizon','model steps',1,100000,1],['integration_dt','Maximum interval','model steps',.001,100,'any'],['seed','Random seed','integer',0,4294967295,1],['snapshot_stride','Archive spacing','model steps',1,10000,1]]]
];
function configForm(){
 for(const [group,fields] of formGroups){
  const detail=document.createElement('details'); detail.className='config-group'; detail.open=group==='Electrical drive'||group==='Run and reproducibility';
  const summary=document.createElement('summary');summary.textContent=group;detail.append(summary);
  const grid=document.createElement('div');grid.className='config-grid';
  for(const [key,label,unit,min,max,step] of fields){
   const box=document.createElement('div');box.className='field';
   const lab=document.createElement('label');lab.htmlFor='cfg-'+key;lab.textContent=label;
   const input=document.createElement('input');Object.assign(input,{type:'number',id:'cfg-'+key,name:key,min:String(min),max:String(max),step:String(step),required:true,value:defaults[key]});
   const small=document.createElement('small');small.textContent=unit;box.append(lab,input,small);grid.append(box);
  }
  if(group==='Aggregate dynamics'){
   const box=document.createElement('div');box.className='field';
   const label=document.createElement('label');label.htmlFor='cfg-transport_scheme';label.textContent='Transport scheme';
   const select=document.createElement('select');select.id=label.htmlFor;select.name='transport_scheme';
   for(const [value,text] of [['exponential','Exponential'],['upwind','Legacy upwind']]){
    const option=document.createElement('option');option.value=value;option.textContent=text;select.append(option);
   }
   select.value=defaults.transport_scheme;
   box.append(label,select);grid.append(box);
  }
  detail.append(grid);$('config-fields').append(detail);
 }
}
function readRunConfig(form, initial){
 const config={...initial};
 for(const input of form.querySelectorAll('input'))config[input.name]=Number(input.value);
 const scheme=form.querySelector('#cfg-transport_scheme');
 if(scheme)config.transport_scheme=scheme.value;
 return config;
}
function error(message){$('error').textContent=message;$('error').hidden=!message;}
async function api(path,body){
 const options=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Pedot-Token':token},body:JSON.stringify(body)};
 const response=await fetch(path,options);const value=await response.json();if(!response.ok)throw new Error(value.error||'Request failed');return value;
}
function number(value,digits=3){return value===null||value===undefined?'—':Number(value).toLocaleString(undefined,{maximumFractionDigits:digits});}
function emptyPlot(id,title){return Plotly.react(id,[],{...baseLayout(),annotations:[{text:title,x:.5,y:.5,xref:'paper',yref:'paper',showarrow:false,font:{color:'#8499aa',size:12}}],xaxis:{visible:false},yaxis:{visible:false}},plotConfig());}
function plotConfig(){return{responsive:true,displaylogo:false,modeBarButtonsToRemove:['lasso2d','select2d'],toImageButtonOptions:{format:'png',scale:2}};}
function baseLayout(){return{paper_bgcolor:'white',plot_bgcolor:'white',font:{family:'Arial, sans-serif',size:10,color:'#546e83'},margin:{l:57,r:20,t:15,b:44},showlegend:true,legend:{orientation:'h',y:1.19,x:0,font:{size:10}},uirevision:selected||'empty',hovermode:'x unified'};}
function line(name,key,color,scale=1){return{name,type:'scatter',mode:'lines',x:records.map(r=>r.time),y:records.map(r=>r[key]===null?null:r[key]*scale),line:{color,width:1.8},connectgaps:false};}
function chart(id,traces,ylabel,extra={}){
 const marker=current?.frame?.time;
 return Plotly.react(id,traces,{...baseLayout(),xaxis:{title:{text:'Time [model steps]'},gridcolor:'#edf2f5',zeroline:false},yaxis:{title:{text:ylabel},gridcolor:'#edf2f5',zeroline:false},shapes:marker===undefined?[]:[{type:'line',xref:'x',yref:'paper',x0:marker,x1:marker,y0:0,y1:1,line:{color:'#829eac',dash:'dot',width:1}}],...extra},plotConfig());
}
function graphs(){
 if(!records.length)return;
 chart('growth-chart',[line('Driven','left_deposited_cells',colors.driven),line('Grounded','right_deposited_cells',colors.ground)],'Deposited cells');
 chart('completion-chart',[line('Gap closure','gap_closure_fraction',colors.teal,100),line('Horizon elapsed','horizon_fraction',colors.muted,100)],'Fraction [%]',{yaxis:{title:{text:'Fraction [%]'},range:[-2,102],gridcolor:'#edf2f5'}});
 // Each midpoint value is shown across its actual integration interval.
 const x=[],y=[];for(let i=1;i<records.length;i++){x.push(records[i-1].time,records[i].time);y.push(records[i].applied_voltage_V,records[i].applied_voltage_V);}
 chart('drive-chart',[{type:'scatter',mode:'lines',name:'Applied drive',x,y,line:{color:colors.teal,width:1.5}}],'Applied voltage [V]',{showlegend:false});
 if(!$('panel-diagnostics').hidden){
  chart('balance-chart',[line('Inventory residual','inventory_error_cells',colors.teal)],'Aggregate count residual',{showlegend:false,yaxis:{title:{text:'Aggregate residual'},range:[-1,1],gridcolor:'#edf2f5'}});
  chart('residual-chart',[line('Maximum residual','max_laplace_residual',colors.ground)],'Discrete residual [V/cell²]',{showlegend:false});
  chart('asymmetry-chart',[line('Signed imbalance','area_asymmetry',colors.driven)],'Signed area imbalance',{showlegend:false,yaxis:{title:{text:'(Driven − grounded) / total'},range:[-1.05,1.05],gridcolor:'#edf2f5'}});
 }
}
function meshTraces(frame){
 const owner=frame.owner,initial=frame.initial_owner,ny=owner.length,nx=owner[0].length;
 const groups=[{name:'Gold wires',color:colors.gold},{name:'Driven deposit',color:colors.driven},{name:'Grounded deposit',color:colors.ground}].map(v=>({...v,type:'mesh3d',x:[],y:[],z:[],i:[],j:[],k:[],flatshading:true,showlegend:false,lighting:{ambient:.65,diffuse:.8,specular:.25},hovertemplate:'x=%{x} cells<br>y=%{y} cells<br>Illustrative depth=%{z}<extra>'+v.name+'</extra>'}));
 const offsets=[[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0],[-.5,-.5,1],[.5,-.5,1],[.5,.5,1],[-.5,.5,1]];
 const quads=[[0,3,2,1],[4,5,6,7],[0,4,7,3],[1,2,6,5],[0,1,5,4],[3,7,6,2]];
 for(let y=0;y<ny;y++)for(let x=0;x<nx;x++)if(owner[y][x]){
  const group=groups[initial[y][x]?0:owner[y][x]],base=group.x.length;
  for(const [dx,dy,z]of offsets){group.x.push(x+dx);group.y.push(y+dy);group.z.push(z);}
  const visible=[true,true,x===0||!owner[y][x-1],x===nx-1||!owner[y][x+1],y===0||!owner[y-1][x],y===ny-1||!owner[y+1][x]];
  quads.forEach(([a,b,c,d],q)=>{if(visible[q]){group.i.push(base+a,base+a);group.j.push(base+b,base+c);group.k.push(base+c,base+d);}});
 }
 if($('show-particles').checked&&frame.mobile_positions.length)groups.push({type:'scatter3d',mode:'markers',name:'Mobile aggregates',showlegend:false,x:frame.mobile_positions.map(p=>p[1]),y:frame.mobile_positions.map(p=>p[0]),z:frame.mobile_positions.map(()=>.15),marker:{size:2,color:'#839daa',opacity:.5},hovertemplate:'Mobile aggregate<br>x=%{x}, y=%{y} cells<extra></extra>'});
 return groups.filter(g=>g.x.length);
}
function fieldMagnitude(frame){
 const v=frame.potential_V,owner=frame.potential_owner,ny=v.length,nx=v[0].length;
 return v.map((row,y)=>row.map((_,x)=>{
  if(owner[y][x])return null;
  const left=Math.max(x-1,0),right=Math.min(x+1,nx-1),bottom=Math.max(y-1,0),top=Math.min(y+1,ny-1);
  return Math.hypot((v[y][right]-v[y][left])/(right-left),(v[top][x]-v[bottom][x])/(top-bottom));
 }));
}
async function scene(force=false){
 const frame=current?.frame;if(!frame)return;
 const mode=$('view-mode').value,key=selected+':'+frame.frame_index+':'+mode+':'+$('show-particles').checked+':'+cameraRevision;
 $('show-particles').closest('.scene-footer').style.display=mode==='network'?'':'none';
 if(!force&&key===renderedFrame)return;renderedFrame=key;
 const nx=frame.owner[0].length,ny=frame.owner.length;
 let traces,sceneLayout;
 if(mode==='network'){
  traces=meshTraces(frame);sceneLayout={aspectmode:'manual',aspectratio:{x:nx/ny,y:1,z:.13},xaxis:{title:{text:'x [lattice cells]'},range:[-.5,nx-.5]},yaxis:{title:{text:'y [lattice cells]'},range:[-.5,ny-.5]},zaxis:{title:{text:'Illustrative depth'},range:[0,1.5],tickvals:[0,1]}};
  $('field-caption').textContent='2D network at t = '+number(frame.time)+' model steps, extruded by one display cell. Depth is assumed; no measured volume or physical thickness is implied.';
 }else{
  const potential=mode==='potential',limit=Math.max(1e-12,Math.abs(current.config.offset_V)+current.config.amplitude_V),values=potential?frame.potential_V:fieldMagnitude(frame);
  // A fixed upper bound preserves field colors across frames: component jumps
  // cannot exceed the imposed conductor difference in a maximum-principle solve.
  const bound=Math.SQRT2*limit,logFloor=bound*1e-6;
  const fieldColor=potential?{}:{surfacecolor:values.map(row=>row.map(v=>v===null?null:Math.log10(Math.max(logFloor,v)))),cmin:Math.log10(logFloor),cmax:Math.log10(bound)};
  const ticks=[-6,-4,-2,0].map(p=>bound*10**p);
  traces=[{type:'surface',z:values,colorscale:potential?'RdBu':'Viridis',reversescale:false,cmin:potential?-limit:0,cmax:potential?limit:bound,...fieldColor,colorbar:{title:{text:potential?'V':'V/cell<br>log color'},thickness:12,len:.65,...(potential?{}:{tickvals:ticks.map(v=>Math.log10(v)),ticktext:ticks.map((v,i)=>(i===0?'≤ ':'')+v.toExponential(1))})},hovertemplate:'x=%{x} cells<br>y=%{y} cells<br>value=%{z:.5g}<extra></extra>',connectgaps:false}];
  sceneLayout={aspectmode:'manual',aspectratio:{x:1.3,y:1,z:.65},xaxis:{title:{text:'x [cells]'}},yaxis:{title:{text:'y [cells]'}},zaxis:{title:{text:potential?'Potential [V]':'Field magnitude [V/cell]'}}};
  $('field-caption').textContent='Last solved pre-attachment geometry at t = '+number(frame.potential_time)+' model steps. Height encodes '+(potential?'voltage':'field magnitude')+', not physical elevation. '+(potential?'':'Fixed logarithmic colors; values below '+logFloor.toExponential(1)+' V/cell share the lowest color. Heights remain linear. ')+'The final shorted geometry is never solved.';
 }
 sceneLayout.uirevision=selected+':'+mode+':'+cameraRevision;
 sceneLayout.camera={eye:{x:1.5,y:-1.6,z:1.3}};
 await Plotly.react('scene',traces,{...baseLayout(),hovermode:'closest',margin:{l:10,r:15,t:0,b:0},scene:sceneLayout,showlegend:false,uirevision:sceneLayout.uirevision},plotConfig());
}
function setStatus(run){
 const row=run.latest;const busy=!terminal.has(run.status);
 $('status').textContent=run.status.toUpperCase();$('status').className='pill '+run.status;
 $('run-title').textContent=run.status==='completed'?'Run complete · '+(run.termination_reason==='bridged'?'bridge formed':'horizon reached'):run.status==='cancelled'?'Run stopped · partial recording':run.status==='failed'?'Run failed · inspect diagnostics':run.status==='interrupted'?'Interrupted session · retained observations':run.status==='paused'?'Solver paused · state retained':run.status==='finalizing'?'Saving scientific outputs':'Inspect the evolving network';
 $('run-description').textContent='Seed '+run.config.seed+' · '+run.config.nx+' × '+run.config.ny+' cells · period '+number(run.config.period_steps)+' model steps';
 $('pause').disabled=!['running','pausing','paused'].includes(run.status);$('pause').textContent=['pausing','paused'].includes(run.status)?'Resume':'Pause';
 $('cancel').disabled=!['queued','running','pausing','paused'].includes(run.status);
 if(row){
  $('horizon').textContent=number(100*row.horizon_fraction,1)+'%';$('progress').value=row.horizon_fraction;
  $('intervals').textContent=number(row.time)+' / '+number(run.config.steps)+' model steps';
  $('attachment').textContent=number(row.deposited_cells);$('inventory').textContent=number(row.mobile_aggregates)+' still mobile · '+number(100*row.attachment_fraction,1)+'% attached';
  $('gap').textContent=number(row.minimum_gap_cells)+' cells';$('bridge').textContent=row.bridged?'Formed':'Not formed';
  $('outcome').textContent=row.bridged?'Stopped at first contact':run.status==='completed'?'Unbridged at planned horizon':terminal.has(run.status)?'Incomplete observation':'Monitoring four-neighbor contact';
 }
 $('frame-slider').disabled=!run.frames.length;$('frame-slider').max=Math.max(0,run.frames.length-1);$('play-replay').disabled=run.frames.length<2;$('follow-live').disabled=!run.frames.length;
 if(follow)$('frame-slider').value=Math.max(0,run.frames.length-1);
 $('follow-live').textContent=follow?(busy?'Following live':'Latest state'):'Follow live';
 if(run.frame)$('frame-label').textContent=(follow?'Latest recorded':'Inspecting recorded')+' t = '+number(run.frame.time)+' · frame '+(run.frame.frame_index+1)+' / '+run.frames.length;
 $('frame-note').textContent='Render stride: '+run.frame_stride+' intervals · '+run.record_count+' scalar records'+(records.length<run.record_count?' · loading history '+records.length+'/'+run.record_count:'');
 $('provenance').textContent=JSON.stringify({model:run.model,experimental_validation:run.experimental_validation,config:run.config,recording_provenance:run.provenance,current_viewer_provenance:viewerProvenance,termination_reason:run.termination_reason},null,2);
 if(run.error)error(run.error);
 const facts=[['Session',run.id],['Integration intervals',row?number(row.interval_index)+' / '+number(row.total_intervals):'—'],['Elapsed wall time',number(run.wall_elapsed_s,1)+' s'],['Paused wall time',number(run.paused_wall_s,1)+' s'],['Numerical state',run.status],['Transport scheme',run.config.transport_scheme||'upwind (legacy recording)'],['Experimental validation','Not established']];
 $('run-facts').replaceChildren();for(const [name,value]of facts){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=name;dd.textContent=value;$('run-facts').append(dt,dd);}
 const assets=[['Session & parameters','recording/session.json']];
 if(run.record_count)assets.push(['Every-step history','recording/history.jsonl']);
 if(run.frames.length)assets.push(['Recorded frame index','recording/frames.jsonl']);
 if(terminal.has(run.status)&&records.length)assets.push(['History CSV','recording/history.csv']);
 if(run.status==='completed')assets.push(['Full scientific gallery','results/views/index.html'],['Numerical state','results/morphology.npz'],['3D mesh (OBJ)','results/views/network_illustrative.obj']);
 $('downloads').replaceChildren();for(const [label,path]of assets){const a=document.createElement('a');a.href='/api/artifacts/'+encodeURIComponent(run.id)+'/'+path;a.textContent=label;a.target='_blank';a.rel='noopener';$('downloads').append(a);}
}
async function refreshSessions(){
 const result=await api('/api/runs');const select=$('session-select');select.replaceChildren(new Option('Choose a session',''));
 for(const run of result.runs)select.add(new Option(run.id+' · '+run.status,run.id));select.value=selected;
 $('start').disabled=result.runs.some(r=>!terminal.has(r.status));
}
function chooseSession(id){
 generation++;selected=id;cursor=-1;records=[];frames=[];current=null;follow=true;selectedFrame=null;renderedFrame='';stopReplay();$('session-select').value=id;error('');
 for(const key of ['horizon','attachment','gap','bridge'])$(key).textContent='—';
 $('progress').value=0;$('intervals').textContent='No recorded state';$('inventory').textContent='Deposited / initial mobile inventory';$('outcome').textContent='Separate from elapsed horizon';
 $('status').textContent=id?'LOADING':'READY';$('status').className='pill';$('run-title').textContent=id?'Loading recorded session':'A process you can inspect';$('run-description').textContent='Start a run or select a recorded session.';
 for(const key of ['pause','cancel','play-replay','follow-live','frame-slider'])$(key).disabled=true;
 $('frame-slider').value=0;$('frame-label').textContent='No recorded state';$('frame-note').textContent='All scalar integration records are retained.';$('field-caption').textContent='Recorded numerical states appear here. No interpolated growth is generated.';
 $('downloads').replaceChildren();$('run-facts').replaceChildren();$('provenance').textContent='';
 for(const key of ['scene','growth-chart','completion-chart','drive-chart','balance-chart','residual-chart','asymmetry-chart'])emptyPlot(key,'Awaiting recorded values');
}
async function poll(){
 if(selected&&!pending){
  const epoch=generation,id=selected;pending=true;
  try{
   const query='?after='+cursor+(!follow&&selectedFrame!==null?'&frame='+selectedFrame:'');
   const run=await api('/api/runs/'+encodeURIComponent(id)+query);
   if(epoch===generation){
    if($('connection').textContent==='Connection interrupted')error('');
    const was=current?.status;records.push(...run.history);cursor=run.next_record;frames=run.frames;current=run;
    setStatus(run);await scene();graphs();$('connection').textContent='Local solver connected';
    if(was!==run.status)await refreshSessions();
   }
  }catch(exc){if(epoch===generation){error(exc.message);$('connection').textContent='Connection interrupted';}}
  finally{pending=false;}
 }
 setTimeout(poll,400);
}
function stopReplay(){if(replayTimer)clearInterval(replayTimer);replayTimer=null;$('play-replay').textContent='Play recording';}
async function reference(){
 if(referenceLoaded)return;
 const data=await api('/api/reference');const rows=data.tables.frequency_morphology;
 const common={...baseLayout(),showlegend:false,xaxis:{title:{text:'Growth drive [Hz]'},type:'log',gridcolor:'#edf2f5'},margin:{l:66,r:22,t:18,b:50}};
 await Plotly.react('reference-time',[{x:rows.map(r=>r.frequency_Hz),y:rows.map(r=>r.completion_time_s),type:'scatter',mode:'markers',marker:{color:colors.ground,size:8}}],{...common,yaxis:{title:{text:'Reported completion time [s]'},gridcolor:'#edf2f5'}},plotConfig());
 await Plotly.react('reference-area',[{x:rows.map(r=>r.frequency_Hz),y:rows.map(r=>r.projected_area_m2*1e6),type:'scatter',mode:'markers',marker:{size:8,color:rows.map(r=>r.quality_status==='as_reported'?colors.teal:colors.driven),symbol:rows.map(r=>r.quality_status==='as_reported'?'circle':'x')}}],{...common,yaxis:{title:{text:'Projected area [mm²]'},gridcolor:'#edf2f5'},annotations:[{x:1,y:0,text:'Reported zero · unresolved',ax:90,ay:-35,arrowcolor:colors.driven,font:{size:10}}]},plotConfig());referenceLoaded=true;
}
async function boot(){
 try{
  const data=await api('/api/bootstrap');token=data.token;defaults=data.defaults;viewerProvenance=data.viewer_provenance;configForm();
  for(const id of ['scene','growth-chart','completion-chart','drive-chart','balance-chart','residual-chart','asymmetry-chart'])await emptyPlot(id,id==='scene'?'Start a simulation to see the live numerical state':'Awaiting recorded values');
  await refreshSessions();if(data.runs.length)chooseSession(data.runs[0].id);
  $('connection').textContent='Local solver ready';poll();
 }catch(exc){error(exc.message);$('connection').textContent='Could not connect';}
}
$('config-form').addEventListener('submit',async event=>{event.preventDefault();error('');const config=readRunConfig($('config-form'),defaults);$('start').disabled=true;try{const run=await api('/api/runs',{config});chooseSession(run.id);await refreshSessions();}catch(exc){error(exc.message);await refreshSessions();}});
$('session-select').addEventListener('change',event=>chooseSession(event.target.value));
$('refresh').addEventListener('click',()=>refreshSessions().catch(exc=>error(exc.message)));
for(const id of ['pause','cancel'])$(id).addEventListener('click',async()=>{if(!current)return;const action=id==='cancel'?'cancel':['paused','pausing'].includes(current.status)?'resume':'pause';try{await api('/api/runs/'+selected+'/'+action,{});}catch(exc){error(exc.message);}});
$('view-mode').addEventListener('change',()=>scene(true));$('show-particles').addEventListener('change',()=>scene(true));$('reset-camera').addEventListener('click',()=>{cameraRevision++;scene(true);});
$('frame-slider').addEventListener('input',event=>{stopReplay();follow=false;selectedFrame=Number(event.target.value);});
$('follow-live').addEventListener('click',()=>{stopReplay();follow=true;selectedFrame=null;});
 $('play-replay').addEventListener('click',()=>{if(replayTimer){stopReplay();return;}follow=false;selectedFrame=0;$('frame-slider').value=0;$('play-replay').textContent='Pause playback';replayTimer=setInterval(()=>{if(selectedFrame>=frames.length-1){stopReplay();return;}selectedFrame++;$('frame-slider').value=selectedFrame;},600);});
for(const tab of document.querySelectorAll('[data-tab]'))tab.addEventListener('click',()=>{for(const button of document.querySelectorAll('[data-tab]'))button.classList.toggle('active',button===tab);for(const panel of document.querySelectorAll('.tab-panel'))panel.hidden=panel.id!=='panel-'+tab.dataset.tab;graphs();if(tab.dataset.tab==='evidence')reference().catch(exc=>error(exc.message));setTimeout(()=>{for(const plot of document.querySelectorAll('.tab-panel:not([hidden]) .plot'))if(plot.data)Plotly.Plots.resize(plot);},0);});
boot();
