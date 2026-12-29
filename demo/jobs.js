const editors={}, running=new Map();
const money='Stopping a collection locally cannot undo a request already sent to Apify.';
async function send(path,body){
 const response=await fetch('/'+path,{method:'POST',headers:{'X-Lab':config.token},body:body instanceof File?body:JSON.stringify(body)});
 if(!response.ok)throw Error(response.status===409?'A job is running or that dataset has changed. Wait or reload the dataset.':'Check the selected input, size and interval.');
 return response.json()
}
function modeChoice(){
 const el=document.createElement('div');el.className='actions';
 el.innerHTML='<select id="boxes" aria-label="Box policy"><option value="project">Project · best per class, max 3</option><option value="all">All detected instances</option></select>';
 return el
}
function manualPreview(){
 const original=$('comment').value;
 const clean=original.replace(/https?:\/\/\S+|www\.\S+/gi,' ').replace(/@[\p{L}\p{N}_.]+/gu,'@user').trim().replace(/\s+/g,' ');
 $('pair').innerHTML=pair(original,clean,'Cleaning preview')
}
function pair(before,after,label='Cleaned for inference'){
 return '<div class="pair"><div><small>Original</small><p dir="auto">'+esc(before)+'</p></div><div><small>'+label+'</small><p dir="auto">'+esc(after)+'</p></div></div>'
}
const names={PER:'Person',ORG:'Organization',LOC:'Location',MISC:'Other'};
function prediction(v){
 let text='',pos=0;
 for(const e of v.entities){
  if(!Number.isInteger(e.start)||!Number.isInteger(e.end)||e.start<pos)continue;
  text+=esc(v.cleaned.slice(pos,e.start))+'<mark class="'+esc(e.entity)+'">'+esc(v.cleaned.slice(e.start,e.end))+' <b>'+esc(e.entity)+'</b></mark>';pos=e.end;
 }
 text+=esc(v.cleaned.slice(pos));
 $('result').innerHTML='<h3>Live model output</h3>'+pair(v.original,v.cleaned)+'<div class="well"><small>AraBERT sentiment</small><h2>'+esc(v.sentiment)+' · '+(100*v.confidence).toFixed(2)+'%</h2><span class="tiny">Model confidence on this comment</span></div><h3>CAMeLBERT entities</h3><div class="marked" dir="auto">'+text+'</div>'+(v.entities.length?table(v.entities.map(e=>({span:e.word,type:names[e.entity]||e.entity,confidence:(e.score*100).toFixed(1)+'%'}))):'<p>No entities detected.</p>');
 $('result').scrollIntoView({block:'nearest'});
}
function summary(v){
 const cards=Object.entries(v.ranks).map(([type,pairs])=>'<div><h3>'+esc(names[type]||type)+' · '+(v.mentions[type]||0)+'</h3>'+(pairs.length?table(pairs.map(([mention,count])=>({mention,count}))):'No mentions')+'</div>').join('');
 $('result').innerHTML='<h3>'+esc(v.title)+'</h3>'+table(v.rows)+'<img src="/'+v.image+'?'+Date.now()+'" alt="Sentiment counts"><h3>Top 10 by entity type</h3><p>Totals count mentions including repetitions. Check names before sharing.</p><div class="ranks">'+cards+'</div>';
 $('result').scrollIntoView({block:'start'});
}
function ranked(v){
 $('result').innerHTML='<h3>Highest reported comment count</h3><p>Ranked '+v.posts.length+' of '+v.total+' returned posts with known counts. This covers the fetched sample only. Select a post to see its available services.</p><div id="ranked"></div>';
 v.posts.forEach((p,i)=>{
  const b=document.createElement('button');b.textContent=(i===0?'★ Most commented · ':'#'+(i+1)+' · ')+p.count+' comments · '+p.url;
  b.onclick=()=>{services(p);$('services').scrollIntoView({block:'center'})};$('ranked').append(b)
 })
}
function feedback(id){
 const box=$('feedback');
 box.innerHTML='<span>As expected?</span>';
 for(const value of ['Expected','Unexpected','Unsure']){
  const b=document.createElement('button');b.textContent=value;
  b.onclick=async()=>{await send('feedback',{id,value});box.textContent='Review saved · '+value;if(!$('history').hidden)historyView()};
  box.append(b)
 }
}
async function historyView(){
 const h=await get('history');
 $('log').innerHTML='<h3>'+h.launches+' launches · '+h.counts.reduce((n,c)=>n+c.runs,0)+' service requests</h3><p>Local history only. Runtime includes model loading. Visible time measures clicks to rendered results, including queue and browser delays. Imported Colab times exclude transfer.</p>'+(h.counts.length?table(h.counts):'No requests yet.')+'<h3>Recent activity</h3>';
 const exportLink=document.createElement('a');exportLink.href='/activity.csv';exportLink.download='demo-activity.csv';
 exportLink.textContent='Download all timings and reviews (CSV)';$('log').prepend(exportLink);
 for(const r of h.recent){
  const el=document.createElement('div');el.className='activity';
  el.innerHTML='<span>'+esc(r.started.replace('T',' '))+'</span><strong>'+esc(r.service)+'</strong><span>'+esc(r.status)+'</span><span>Run '+(r.runtime_s??'–')+' s · Visible '+(r.visible_s??'–')+' s</span>';
  const sel=document.createElement('select');sel.ariaLabel='Review '+r.service;
  ['Review','Expected','Unexpected','Unsure'].forEach(s=>sel.add(new Option(s,s)));
  sel.value=r.feedback||'Review';sel.options[0].disabled=true;sel.onchange=()=>send('feedback',{id:r.id,value:sel.value});
  el.append(sel);$('log').append(el)
 }
}
$('usage').onclick=()=>{let h=$('history');h.hidden=!h.hidden;h.open=true;if(!h.hidden)historyView()};
function restoreStudio(){
 const v=editors[index];if(v&&$('studio'))studio(v)
}
function intervalControls(v,a){
 const node=document.createElement('div');node.className='interval';
 node.innerHTML='<small>Custom range · seconds</small><div class="row"><label>Start <input id="from" type="number" min="0" step=".1" value="0"></label><label>End <input id="to" type="number" min="0" step=".1" value="'+Math.min(30,v.duration)+'"></label><button id="here">Start here</button><button id="playCut">Play range</button><button id="cut">Transcribe range</button></div><div id="cutText"></div><button id="gpuHelp" aria-expanded="false">Use Google Colab GPU instead →</button><div id="cloudSteps" hidden></div>';
 $('wave').after(node);
 function range(){
  const start=$('from').valueAsNumber,end=$('to').valueAsNumber;
  if(!(0<=start&&start<end&&end<=v.duration+.001)){alert('Choose a start before the end within this clip.');return}
  return {key:v.key,start,end,custom:true}
 }
 if(v.range){$('from').value=v.range.start;$('to').value=v.range.end}
 $('here').onclick=()=>{$('from').value=a.currentTime.toFixed(2);$('to').value=Math.min(a.currentTime+10,v.duration)};
 $('playCut').onclick=()=>{const r=range();if(r){$('loop').checked=false;a.dataset.stop=r.end;a.currentTime=r.start;a.play()}};
 a.addEventListener('timeupdate',()=>{if(a.dataset.stop&&a.currentTime>=+a.dataset.stop){a.pause();delete a.dataset.stop}});
 a.addEventListener('pause',()=>{delete a.dataset.stop});
 $('cut').onclick=()=>{const r=range();if(r){a.pause();v.range=r;run('part',r)}};
 $('cloudSteps').innerHTML=`
 <p class="note">Keep this page open. Colab runs in a separate tab. Nothing leaves this computer until you upload the files yourself.</p>
 <h3>1 · Choose the audio</h3>
 <select id="scope" aria-label="Audio for Colab"><option value="full">Entire loaded recording</option><option value="range">Start and end shown above</option></select>
 <p id="scopeLabel"></p>
 <div class="actions"><a id="getClip">Download selected audio (.wav)</a></div>
 ${config.colab ? `<h3>2. Switch to your notebook</h3>
 <div class="actions"><a id="openGPU" href="${config.colab}" target="_blank" rel="noopener noreferrer">Open Lebanese Transcriber in Colab &#8599;</a></div>
 <p>Choose a GPU under <b>Runtime &rarr; Change runtime type</b> and connect.</p>
 <ol><li>In Options, leave <b>drive_input</b> blank for a local upload. Enable <b>save_to_drive</b> for a Drive copy.</li>
 <li>Run steps 1 through 5. At step 4, select the downloaded WAV. Step 5 runs Whisper.</li>
 <li>Step 6 is optional. Review in step 7 and run step 8 to download your results ZIP.</li></ol>
 <h3>3. Bring the text back</h3>
 <p>Extract the ZIP and choose <b>edited.txt</b>. Check that it matches this recording. TXT files carry no audio identifier or runtime.</p>
 <label class="drop">Import transcript (.txt)<input id="cloudText" type="file" accept=".txt"></label>
 <p id="cloudStatus" role="status"></p>
 <details><summary>Alternative: Pipeline Lab JSON notebook</summary>` : `<h3>2. Run Whisper on Colab</h3>`}
 <p>Open <a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer">Google Colab</a>, select File &rarr; Upload notebook and choose the notebook below. Choose a GPU runtime, then connect.</p>
 <p>For automatic audio matching and timing, upload this notebook to Colab. Run its first cell and choose the same WAV.</p>
 <div class="actions"><a id="getBook">Download Whisper notebook</a></div>
 <label class="drop">Import result (.json)<input id="cloud" type="file" accept=".json"></label>${config.colab ? "</details>" : "<p id=cloudStatus role=status></p>"}`;
 if(config.colab)$('cloudText').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  if(!file.name.toLowerCase().endsWith('.txt')||file.size>2000000){$('cloudStatus').textContent='Choose the extracted edited.txt file.';return}
  const text=(await file.text()).trim();
  if(!text){$('cloudStatus').textContent='That file is empty.';return}
  showTranscript([{text}],'Lebanese Transcriber - Imported text');
  $('cloudStatus').textContent='Imported. Check the transcript above against your recording.';
  $('cutText').scrollIntoView({block:'center'});
 };
 function refreshCloud(){
  const full=$('scope').value==='full',start=full?0:$('from').valueAsNumber,end=full?v.duration:$('to').valueAsNumber;
  const first=Math.round(start*16000),last=Math.round(end*16000);
  const ok=first>=0&&first<last&&last<=Math.round(v.duration*16000);
  $('scopeLabel').textContent=ok?start.toFixed(2)+' to '+end.toFixed(2)+' seconds · '+(end-start).toFixed(2)+' s selected':'Correct the start and end above before downloading.';
  const query=new URLSearchParams({key:v.key,start,end});
  for(const [id,ext] of [['getBook','ipynb'],['getClip','wav']]){
   const link=$(id);link.hidden=!ok;link.href='/clip.'+ext+'?'+query;link.download=v.key+'_'+first+'-'+last+'.'+ext;
  }
 }
 $('gpuHelp').onclick=()=>{const panel=$('cloudSteps');panel.hidden=!panel.hidden;$('gpuHelp').setAttribute('aria-expanded',String(!panel.hidden));refreshCloud();if(!panel.hidden)$('gpuHelp').scrollIntoView({block:'start'})};
 $('scope').onchange=refreshCloud;
 for(const id of ['from','to'])$(id).addEventListener('input',refreshCloud);
 node.addEventListener('click',refreshCloud);

 $('parts').onclick=refreshCloud;
 refreshCloud();
 $('cloud').onchange=async e=>{
  try{
   if(!e.target.files.length)return;const obj=JSON.parse(await e.target.files[0].text());
   if(obj.fingerprint!==v.fingerprint||!Array.isArray(obj.records)||!obj.records.length||!obj.records.every(r=>typeof r.text==='string'&&r.start>=0&&r.end>r.start&&r.end<=v.duration+.001))throw Error('Choose the JSON for this exact WAV.');
   const id=await send('importTime',{seconds:obj.seconds});feedback(id);
   showTranscript(obj.records,'Colab · Whisper');$('cloudStatus').textContent='Imported successfully. See the transcript above.';$('cutText').scrollIntoView({block:'center'});$('status').textContent='Imported Colab run · '+obj.seconds.toFixed(2)+' s'
  }catch(err){$('cloudStatus').textContent='Import failed. Choose the whisper-*.json for this recording. '+err.message}
 }
}
function showTranscript(records,label){
 const host=$('cutText');if(!host)return;review.excerpt={records,label};
 host.innerHTML='<h3>'+esc(label)+'</h3><textarea rows="4" dir="auto" id="cutEdit"></textarea><button id="cutSave">Save transcript locally</button>';
 $('cutEdit').oninput=()=>review.excerpt={records:[{text:$('cutEdit').value}],label};
 $('cutEdit').value=records.map(r=>r.text).join('\n');$('cutSave').onclick=()=>download('whisper.txt',$('cutEdit').value);
}
function jobCard(id,task,start){
 const el=document.createElement('div');el.className='activity';
 const name=document.createElement('b'),timer=document.createElement('span'),b=document.createElement('button');
 name.textContent=task;b.textContent='Stop';b.className='stop';
 b.onclick=async()=>{if(task==='instagram'&&!confirm(money))return;b.disabled=true;await send('cancel',{id})};
 el.append(name,timer,b);$('tasks').append(el);
 const tick=setInterval(()=>timer.textContent=((performance.now()-start)/1000).toFixed(1)+' s',100);
 return {el,name,close:()=>{clearInterval(tick);el.remove()}}
}
function presentAudio(r,tab,v,opt){
 const records=r.result.records;
 if(!opt.custom){
  records.forEach((x,i)=>Object.assign(v.chunks[opt.all?i:opt.part],{text:x.text,cues:x.cues,missing:x.missing,source:'Fresh Whisper'}))
 }
 const open=()=>{
  editors[tab]=v;choose(tab);
  if(records)showTranscript(records,'Fresh Whisper · '+stamp(opt.start)+' – '+stamp(opt.end));
  feedback(r.id);showCode(r.code,r.hits);$('mode').textContent='Execution review';
  $('status').textContent='Whisper completed · '+r.elapsed+' s';
  $('studio').scrollIntoView({block:'start'})
 };
 if(index===tab&&!busy&&review===v){studio(v);showTranscript(records,'Whisper · '+stamp(opt.start)+' – '+stamp(opt.end));feedback(r.id);showCode(r.code,r.hits);$('mode').textContent='Execution review';$('status').textContent='Whisper completed · '+r.elapsed+' s'}
 return open
}
async function run(task,custom){
 const background=['listen','part'].includes(task);
 if(busy)return;
 if(background&&running.has('speech'))return alert('A transcription is running. Let it finish or stop it first.');
 if(['listen','classify','batch'].includes(task)&&!confirm('Load the project models locally? This needs several GB of memory.'))return;
 const option=custom??(task==='classify'?$('comment').value.trim():$('option')?.value||'');
 if(task==='classify'&&!option){$('comment').focus();return}
 const tab=index,v=review,lane=background?'speech':'other',start=performance.now();
 if(!background){toggle(true);delete cache[index];preview(task)}
 $('feedback').innerHTML='';$('status').className='running';$('status').textContent='Starting '+task+'…';
 running.set(lane,true);
 let card,key;
 try{
  key=await send(task==='uploadAudio'?'uploadAudio':'run',task==='uploadAudio'?option:{task,option});
  card=jobCard(key,task,start);
  let count=-1;
  while(true){
   const r=await get('/state/'+key);
   const focus=!background||(!busy&&tab===index&&review===v);
   if(!r.busy){
    r.option=option;
    if(background){
     const open=!r.error&&task==='part'?presentAudio(r,tab,v,option):()=>{choose(tab);finish(r)};
     const button=document.createElement('button');button.className='completed';
     button.textContent=(r.error?'Speech · '+r.error:'Speech ready · '+r.elapsed+' s · View')+'  ↗';
     button.onclick=()=>{if(!busy){open();button.remove()}};
     $('tasks').append(button);
     if(focus){$('status').className='';if(task==='listen'||r.error){finish(r);button.remove()}}
    }else{
     if(!r.error&&!['uploadAudio','instagram','route','filter','audio','photo'].includes(task))cache[tab]=r;
     finish(r)
    }
    requestAnimationFrame(()=>requestAnimationFrame(()=>send('shown',{id:key,value:(performance.now()-start)/1000})));
    if(!$('history').hidden)historyView();
    break
   }
   if(r.progress)card.name.textContent=r.progress;
   if(focus){
    $('status').textContent=r.progress||'Running '+task+'…';
    if(r.code&&r.hits.length!==count){count=r.hits.length;$('mode').textContent='Executing Python';showCode(r.code,r.hits,r.hits.at(-1)?.[0]||0)}
   }
   await new Promise(done=>setTimeout(done,300))
  }
 }catch(e){$('status').textContent=e.message;$('status').className='error'}
 finally{card?.close();running.delete(lane);if(!background)toggle(false)}
}
