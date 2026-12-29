const esc=escapeText;
let review,part=0;
$('pane').onclick=()=>{$('pane').textContent=document.body.classList.toggle('solo')?'Show code':'Hide code'};
const drop=(accept,label)=>'<label class="drop" id="drop">'+label+'<input id="browse" type=file accept="'+accept+'"></label>';
function setup(key){
 review=null;$('pair').innerHTML='';$('live').open=key==='text';
 $('extra').innerHTML='';$('pick').querySelector('#link')?.remove();
 if(key==='route'){
  $('pick').innerHTML='<input type="url" id="link" placeholder="https://www.instagram.com/…" autocomplete="off"><div id="services"></div>';
  $('link').oninput=()=>{$('services').innerHTML='';$('result').innerHTML=''};
  $('link').onkeydown=e=>{if(e.key==='Enter')$('go').click()};
  $('extra').innerHTML='<div class="well"><h3>How profile filtering works</h3><p>Follow five simulated posts through the same photo filter used for a live account.</p><button id="sample">Try offline example</button> <button id="inspect">Read original collector</button></div><div id="studio"></div>';
  $('sample').onclick=()=>run('filter');$('inspect').onclick=$('source').onclick;
  return;
 }
 if(key==='text'){
  $('extra').innerHTML='<div class="well"><h3>Before AraBERT</h3><p>Inspect excluded rows, masking and duplicates. Top comments are ranked by likes among retained rows.</p><div class="actions"><button id="raw">Review original 800 rows</button><a href="/template" download="comments.xlsx">Excel template</a></div>'+drop('.xlsx','Browse or drop an Excel workbook')+'<div class="tiny">First sheet · text or comment column · optional likes and id · up to 2,000 rows, 5 MB. Missing IDs are generated when the column is absent.</div></div>';
  if(!config.raw)$('raw').textContent='See cleaning totals';
  $('raw').onclick=()=>run('comments');
  $('comment').oninput=manualPreview;manualPreview();
 } else if(key==='vision'){
  $('extra').innerHTML='<div class="well"><h3>Detect in your own photo</h3><p>YOLO11m recognizes 80 common categories such as people, cars, chairs, cups and pets. It cannot identify a person, read writing or recognize every landmark or food. Small, dark or overlapping objects may be missed.</p>'+drop('image/png,image/jpeg,image/webp','Choose, drop or paste a photo')+'<div class="tiny">JPEG, PNG or WebP · 12 MB · 24 MP. All boxes at confidence ≥ 0.25 are shown. The project retains three distinct labels.</div><img id="pasted" hidden><button id="custom" hidden>Detect with YOLO11m</button></div>';
  $('custom').before(modeChoice());$('custom').onclick=()=>run('photo',{name:'upload.jpg',mode:$('boxes').value});
 } else if(key==='speech'){
  $('extra').innerHTML='<div class="well"><h3>Audio → Arabic text</h3><p>Review saved Gemma segments or transcribe one interval at a time with Whisper. Saved Gemma text requires the local checkpoint. Export edits before closing this page.</p><div class="actions"><button id="listenTrack">Open selected recording</button></div>'+drop('audio/*,video/mp4,video/webm','Choose or drop audio / video')+'<div class="tiny">WAV, MP3, M4A, MP4 or WebM · 50 MB · first 5 minutes. FFmpeg converts audio to 16 kHz mono.</div></div><div id="studio"></div>';
  $('listenTrack').onclick=()=>run('audio',$('option').value);
 } else return;
 const el=$('drop');el.ondragover=e=>{e.preventDefault();el.classList.add('drag')};
 el.ondragleave=()=>el.classList.remove('drag');
 el.ondrop=e=>{e.preventDefault();el.classList.remove('drag');upload(e.dataTransfer.files[0])};
 $('browse').onchange=e=>upload(e.target.files[0]);
}
document.addEventListener('paste',e=>{if(index===2&&e.clipboardData.files.length){e.preventDefault();upload(e.clipboardData.files[0])}});
async function upload(file){
 if(!file||busy)return;
 const [type,max]=({1:['Sheet',5],2:['Photo',12],3:['Audio',50]})[index];
 if(file.size>max*1000000)return alert('Choose a file up to '+max+' MB.');
 if(type==='Audio')return run('uploadAudio',file);
 toggle(true);$('result').innerHTML='';$('status').textContent='Opening file…';
 try{
  const response=await fetch('/upload'+type,{method:'POST',headers:{'X-Lab':config.token},body:file});
  if(!response.ok)throw Error('Cannot open this file. Check type and size.');
  toggle(false);
  if(type==='Sheet')return run('sheet');
  $('pasted').src='/upload.jpg?'+Date.now();$('pasted').hidden=false;$('custom').hidden=false;
  $('status').textContent='Photo ready. Press Detect with YOLO11m.';
 }catch(e){toggle(false);$('status').textContent=e.message}
}
function download(name,text){
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
function comments(v){
 const result=$('result');
 result.innerHTML='<h3>'+esc(v.title)+'</h3>'+table(v.rows)+'<p>'+Object.entries(v.reasons).map(([k,n])=>esc(k)+' · '+n).join(' &nbsp; ')+'</p><p class="note">These rules run before inference. Removing URLs and mentions can leave no words. Arabic normalization is used for deduplication. The preview masks handles, links and long numbers. Review personal details before sharing.</p><div class="actions"><select id="filter"></select><button id="saveRows">Download CSV</button></div><div class="report" id="report"></div><div class="row"><button id="prev">Previous</button><span id="page"></span><button id="more">Next</button></div>';
 const filters=['Top by likes','All rows','Excluded','Changed & kept',...Object.keys(v.reasons)];
 filters.forEach(f=>$('filter').add(new Option(f,f)));
 if(!v.top.length)$('filter').value='All rows';
 let page=0,rows=[];
 function update(){
  const f=$('filter').value;
  rows=f==='Top by likes'?v.top:v.items.filter(r=>f==='All rows'||(f==='Excluded'&&r.reason!=='Kept')||(f==='Changed & kept'&&r.reason==='Kept'&&r.original!==r.cleaned)||r.reason===f);
  $('report').innerHTML=rows.length?table(rows.slice(page*8,page*8+8)):'No matching comments. Add likes to rank the comments.';
  $('prev').disabled=page===0;$('more').disabled=(page+1)*8>=rows.length;
  $('page').textContent=rows.length?'Page '+(page+1)+' of '+Math.ceil(rows.length/8):'0 rows';
 }
 $('filter').onchange=()=>{page=0;update()};$('prev').onclick=()=>{page--;update()};$('more').onclick=()=>{page++;update()};
 $('saveRows').onclick=()=>{
  const quote=x=>'"'+String(x??'').replace(/^\s*[=+\-@]/,"'$&").replaceAll('"','""')+'"';
  download('comment-review.csv','\ufeffrow,original,cleaned,reason,likes\n'+rows.map(r=>Object.values(r).map(quote).join(',')).join('\n'));
 };update();
}
function services(v){
 const labels={popular:'Find most commented',photos:'Collect photos',comments:'Review comments',audio:'Extract audio'};
 $('services').innerHTML='<div class="well"><h3>'+esc(v.title)+'</h3><p>'+esc(v.note)+'</p><p class="note">Live requests use your local Apify account. Maximum requested charge $0.10 per run or your lower configured cap. Only use permitted public material.</p><div class="actions" id="choices"></div></div>';
 v.services.forEach(service=>{
  const b=document.createElement('button');b.textContent=labels[service];b.onclick=()=>{
   if($('link').value.trim()!==v.url)return alert('Check your link again.');
   if(confirm(labels[service]+' via Apify? This sends the URL externally and can incur charges. Confirm you have permission to process this material.'))run('instagram',{url:v.url,service,confirm:true});
  };$('choices').append(b)
 });$('link').value=v.url;
}
function stamp(t){return String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0')}
function studio(v){
 review=v;editors[index]=v;part=0;
 v.chunks.forEach(c=>c.source??=c.text?'Saved Gemma · segment timing':'Awaiting transcription');
 $('studio').innerHTML='<div class="well"><h3>Listen and review</h3><p>16 kHz mono · '+stamp(v.duration)+' · '+v.chunks.length+' parts</p><audio id="player" controls preload="auto"></audio><canvas width="900" height="160" id="wave" aria-label="Click to seek"></canvas><div class="row"><span id="clock"></span><button id="replay">Replay part</button><label><input type="checkbox" id="loop"> Loop</label><select id="rate" aria-label="Speed"><option>0.75</option><option selected>1</option><option>1.25</option><option>1.5</option></select>×</div><div class="parts" id="parts"></div><div id="origin" class="tiny"></div><textarea rows="5" dir="auto" id="edit" placeholder="Run Whisper or enter your transcription"></textarea><div class="actions"><button id="whisper" class="primary">Transcribe this part</button><button id="txt">TXT</button><button id="srt">SRT</button><button id="vtt">VTT</button></div><div class="tiny">Whisper uses timed captions where available. Edits and saved Gemma use 30-second part boundaries. Blank parts are omitted. Export before switching tabs.</div></div>';
 const a=$('player'),canvas=$('wave'),ctx=canvas.getContext('2d');
 a.src='/audio/'+v.key+'?'+Date.now();
 intervalControls(v,a);
 function paint(){
  const c=v.chunks[part],w=canvas.width/v.peaks.length;
  ctx.clearRect(0,0,900,160);ctx.fillStyle='#225560';ctx.fillRect(900*c.start/v.duration,0,900*(c.end-c.start)/v.duration,160);
  v.peaks.forEach((amp,i)=>{ctx.fillStyle=i*w<=900*a.currentTime/v.duration?'#71e2be':'#bad6d9';ctx.fillRect(w*i,80-amp*76,Math.max(w-0.5,1),amp*152+1)});
  ctx.fillStyle='#ffcd70';ctx.fillRect(900*a.currentTime/v.duration,0,3,160);
  $('clock').textContent=stamp(a.currentTime)+' / '+stamp(v.duration)
 }
 function select(i,seek=true){
  part=i;v.selected=i;const c=v.chunks[i];if(seek){$('from').value=c.start;$('to').value=c.end;}$('edit').value=c.text;$('origin').textContent=stamp(c.start)+' – '+stamp(c.end)+' · '+c.source;
  [...$('parts').children].forEach((el,k)=>el.classList.toggle('active',k===i));
  if(seek){a.pause();a.currentTime=c.start;}paint()
 }
 v.chunks.forEach((c,i)=>{const b=document.createElement('button');b.textContent=stamp(c.start);b.onclick=()=>select(i);$('parts').append(b)});
 $('rate').onchange=()=>a.playbackRate=+$('rate').value;
 $('replay').onclick=()=>{select(part);a.play()};
 $('edit').oninput=()=>{const c=v.chunks[part];c.text=$('edit').value;c.source='Manual edit';c.cues=[];$('origin').textContent=c.source};
 canvas.onclick=e=>{let t=e.offsetX/canvas.clientWidth*v.duration;select(Math.min(v.chunks.length-1,Math.floor(t/30)),false);a.currentTime=t};
 a.ontimeupdate=()=>{
  if(review!==v||!a.isConnected||a.seeking||a.paused)return;
  const c=v.chunks[part];
  if($('loop').checked&&a.currentTime>=c.end){a.currentTime=c.start;a.play()}
  else if(!$('loop').checked&&(a.currentTime<c.start||a.currentTime>=c.end))select(Math.min(v.chunks.length-1,Math.floor(a.currentTime/30)),false);
  paint()
 };
 const all=document.createElement('button');all.textContent='Transcribe all';$('whisper').after(all);
 all.onclick=()=>{
  if(confirm('Run Whisper for every part? This can take many minutes and will replace all editor text on success.')){a.pause();run('part',{key:v.key,start:0,end:v.duration,all:true})}
 };
 $('whisper').onclick=()=>{
  if(confirm('Load Whisper large-v3 on the CPU? This needs several GB of memory and replaces this part in the editor only.')){a.pause();run('part',{key:v.key,start:v.chunks[part].start,end:v.chunks[part].end,part})}
 };
 function time(t,ext){const s=new Date(Math.round(t*1000)).toISOString().slice(11,23);return ext==='srt'?s.replace('.',','):s}
 for(const ext of ['txt','srt','vtt'])$(ext).onclick=()=>{
  const items=v.chunks.filter(c=>c.text.trim()).flatMap(c=>ext!=='txt'&&c.cues?.length&&!c.missing?c.cues.map(([a,b,text])=>({start:c.start+a/1000,end:c.start+b/1000,text})):[c]);if(!items.length)return alert('Transcribe a part first.');
  const text=items.map((c,i)=>ext==='txt'?c.text:(ext==='srt'?(i+1)+'\n':'')+time(c.start,ext)+' --> '+time(c.end,ext)+'\n'+c.text.trim()).join('\n\n');
  download(v.key+'.'+ext,(ext==='vtt'?'WEBVTT\n\n':'')+text+'\n')
 };
 if(v.excerpt)showTranscript(v.excerpt.records,v.excerpt.label);
 select(v.selected||0,false);if(v.selected)a.currentTime=v.chunks[v.selected].start;
}
function renderExtra(v,r){
 if(v.kind==='comments'){
  comments(v);
  if(v.rows[0].kept){
   let b=document.createElement('button');b.className='primary';b.textContent=v.submitted?'Show submitted sentiment & NER':'Run models on '+v.rows[0].kept+' kept comments';
   b.onclick=()=>v.submitted?run('text'):run('batch',v.batch);$('result').append(b)
  }return true
 }
 if(v.kind==='summary'){summary(v);return true}
 if(v.kind==='prediction'){prediction(v);return true}
 if(v.kind==='ranked'){ranked(v);return true}
 if(v.kind==='route'){services(v);return true}
 if(v.kind==='audio'){studio(v);return true}
 if(v.kind==='part'){
  v.records.forEach(r=>Object.assign(review.chunks[r.part],r,{source:'Fresh Whisper'}));
  $('parts').children[v.records[0].part].click();return true
 }
 if(v.gallery){
  $('result').innerHTML='<h3>'+esc(v.title)+'</h3>'+table(v.rows)+'<p>'+esc(v.note)+'</p><div class="gallery" id="gallery"></div>';
  $('gallery').before(modeChoice());v.gallery.forEach(name=>{let b=document.createElement('button');b.innerHTML='<img src="/'+name+'?'+Date.now()+'">Run YOLO';b.onclick=()=>run('photo',{name,mode:$('boxes').value});$('gallery').append(b)});return true
 }
 return false;
}
