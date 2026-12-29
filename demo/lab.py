"""Additional local-only demonstration services."""
import io, json, re, zipfile, subprocess, hashlib, wave, math
from pathlib import Path
from urllib.parse import urlsplit
from collections import Counter
from PIL import Image,ImageOps
from src.text.preprocessing import normalize_arabic, URL_RE, MENTION_RE, first_value
from src.vision import get_color
from src.speech import WhisperSpeechRecognizer
from captions import transcribe
import comments
ROOT=Path(__file__).resolve().parents[1]
WORK=Path(__file__).resolve().parent/'sandbox'
DATA=ROOT/'data'
MEDIA=WORK/'media'
MEDIA.mkdir(exist_ok=True)
def mask(text):
    text=MENTION_RE.sub('@user',text)
    text=re.sub(r'(?:\+?\d[\s().-]*){7,}','[number]',text)
    return URL_RE.sub('[link]',text)

def read_sheet():
    """Read the first worksheet, only values. No formulas or macros are run."""
    import openpyxl
    path=MEDIA/'sheet.xlsx'
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist())>32_000_000 or len(z.infolist())>1000:
            raise ValueError('Please use a smaller workbook.')
    book=openpyxl.load_workbook(path,read_only=True,data_only=True,keep_links=False)
    try:
        rows=book.worksheets[0].iter_rows(max_col=50,max_row=2002,values_only=True)
        headers=[str(x or '').strip().lower().replace(' ','_') for x in next(rows,())]
        def index(keys):
            return next((headers.index(k) for k in keys if k in headers),None)
        text=index(['text','comment','comments','body','text_clean','comment_text','التعليق','تعليق','التعليقات'])
        likes=index(['likes','likescount','like_count','likes_count','الإعجابات'])
        ident=index(['id','comment_id','commentid'])
        if text is None:raise ValueError('Add a text or comment header in row 1 on the first sheet.')
        values=list(rows)
        while values and all(x is None for x in values[-1]):values.pop()
        if len(values)>2000:raise ValueError('Please use at most 2,000 comments.')
        return [dict(text='' if row[text] is None else str(row[text]),
                     likes=row[likes] if likes is not None else None,
                     id=str(row[ident] or '') if ident is not None else str(i))
                for i,row in enumerate(values,2)]
    finally:book.close()

def clean_rows(items,source):
    """Explain the same filtering order as prepare_comments(), before model inference."""
    frame=comments.prepare(items)
    ids,seen=set(),set()
    rows=[]
    for i,item in enumerate(items,1):
        raw=first_value(item,'text','comment','body')
        if len(raw)>5000:raise ValueError('Limit each comment to 5,000 characters.')
        clean=' '.join(MENTION_RE.sub('@user',URL_RE.sub(' ',raw)).split())
        norm=normalize_arabic(clean)
        key=first_value(item,'id','commentId','cid')
        if not raw: reason='Empty'
        elif not clean: reason='Link only'
        elif not any(c.isalnum() for c in norm.replace('@user','')):reason='No letters or numbers'
        elif not key:reason='Missing ID'
        elif key in ids:reason='Duplicate ID'
        elif norm in seen:reason='Duplicate normalized text'
        else:
            reason='Kept'
            seen.add(norm)
            ids.add(key)
        try:likes=int(float(item.get('likes',item.get('likesCount'))))
        except (ValueError,TypeError,OverflowError):likes=None
        before=mask(raw)
        if MENTION_RE.search(raw):before=before.replace('@user','[mention]')
        rows.append(dict(row=i,original=before,cleaned=mask(clean),reason=reason,likes=likes))
    kept=[r for r in rows if r['reason']=='Kept']
    top=sorted([r for r in kept if r['likes'] is not None],key=lambda r:-r['likes'])[:10]
    if [mask(t) for t in frame.text_clean]!=[r['cleaned'] for r in kept]:
        raise ValueError('Cleaning explanations do not match the project pipeline.')
    reasons=dict(Counter(r['reason'] for r in rows))
    submitted=source=='Local comment export'
    if submitted and reasons!={'Kept':550,'Empty':18,'Link only':1,'No letters or numbers':223,'Duplicate normalized text':8}:
        if len(rows)!=800 or len(kept)!=550 or reasons.get('Empty')!=18 or reasons.get('Link only')!=1 or reasons.get('No letters or numbers')!=223 or sum(n for k,n in reasons.items() if k.startswith('Duplicate'))!=8:
            raise ValueError('This export does not match the submitted cleaning statistics.')
    import secrets
    batch=secrets.token_hex(10)
    if not submitted:
        frame[['comment_id','text_clean']].to_csv(WORK/'incoming.csv',index=False)
        (WORK/'batch.txt').write_text(batch)
    return dict(kind='comments',title=source,items=rows,top=top,rows=[dict(total=len(rows),kept=len(kept),excluded=len(rows)-len(kept))],reasons=reasons,submitted=submitted,batch=batch)

def photo(data,name):
    """Decode a single JPEG, PNG or WebP, apply orientation and discard metadata."""
    with Image.open(io.BytesIO(data),formats=['JPEG','PNG','WEBP']) as im:
        if im.width*im.height>24000000:raise ValueError('Choose an image below 24 MP.')
        im=ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((2400,2400))
        im.save(MEDIA/name,quality=94)

def select_boxes(result,mode):
    """Match the project rule by default. All mode counts instances after YOLO suppression."""
    best={}
    for i,box in enumerate(result.boxes):
        label=int(box.cls.item())
        if label not in best or box.conf.item()>result.boxes[best[label]].conf.item():
            best[label]=i
    order=sorted(best.values(),key=lambda i:result.boxes[i].conf.item(),reverse=True)
    return (list(range(len(result.boxes))) if mode=='all' else order[:3]),len(order)

def detect_photo(option):
    name,mode=option['name'],option['mode']
    from ultralytics import YOLO
    weights=ROOT/'yolo11m.pt'
    if not weights.exists():raise ValueError('Local YOLO11m weights are missing.')
    image=Image.open(MEDIA/name).convert('RGB')
    result=YOLO(str(weights))(image,imgsz=640,conf=.25,device='cpu',verbose=False)[0]
    rows=[]
    keep,distinct=select_boxes(result,mode)
    for i in keep:
        box=result.boxes[i]
        x,y,u,v=map(int,box.xyxy[0].tolist())
        if u<=x or v<=y:continue
        area=(u-x)*(v-y)/(image.width*image.height)
        center=(x+u)/(2*image.width)
        rows.append(dict(object=result.names[int(box.cls)],confidence=round(float(box.conf),3),
                    color=get_color(image.crop((x,y,u,v))),size='small' if area<.05 else 'medium' if area<.25 else 'large',
                    position='left' if center<1/3 else 'right' if center>2/3 else 'center'))
    Image.fromarray(result[keep].plot()[:,:,::-1] if keep else __import__('numpy').asarray(image)).save(WORK/'custom.jpg')
    return dict(title=f'{len(rows)} shown · {len(result.boxes)} instances · {distinct} distinct labels',image='custom',rows=rows,
        note='Eligible for the three-label project filter.' if distinct>=3 else 'Below three distinct labels. Try a brighter, closer photo with different object types.')

def route(link):
    """Allow only public Instagram URL shapes and discard sharing parameters."""
    u=urlsplit(link.strip())
    if u.scheme!='https' or u.netloc.lower() not in ('instagram.com','www.instagram.com','m.instagram.com'):
        raise ValueError('Use an https://www.instagram.com/ link.')
    items=u.path.strip('/').split('/')
    if len(items)==1 and re.fullmatch(r'[A-Za-z0-9_.]{1,30}',items[0]) and items[0].lower() not in ('p','reel','reels','explore','stories','accounts','direct','share','tv','..','.'):
        kind='Profile'
    elif len(items)==2 and items[0] in ('p','reel','reels','tv') and re.fullmatch('[A-Za-z0-9_-]{3,50}',items[1]):
        kind='Post' if items[0]=='p' else 'Reel'
        if items[0]=='reels':items[0]='reel'
    else:raise ValueError('Use a profile, /p/…, /reel/… or /tv/… URL.')
    services={'Profile':['popular','photos'],'Post':['photos','comments','audio'],'Reel':['audio','comments']}[kind]
    return dict(title=kind+' link',kind='route',url='https://www.instagram.com/'+'/'.join(items)+'/',services=services,
                note='Link type inferred from its path. A post may be a picture, carousel or video. Availability depends on the public media.')

def filter_posts(posts):
    """Log every decision. Do not use reel covers as photographs."""
    log,links=[],[]
    for i,p in enumerate(posts,1):
        kind=str(p.get('type','Unknown'))
        if kind.lower() in ('reel','video','clips') or p.get('videoUrl') or p.get('productType')=='clips' or '/reel/' in str(p.get('url','')):
            action='Skip video / reel'
        else:
            children=p.get('childPosts') or []
            photos=[c.get('displayUrl') for c in children if c.get('type')!='Video' and not c.get('videoUrl')] if children else p.get('images') or [p.get('displayUrl')]
            unique=[v for v in photos if isinstance(v,str) and v and v not in links]
            links.extend(dict.fromkeys(unique))
            action=f'Collect {len(set(unique))} photo(s)' if unique else 'No new photos'
        log.append(dict(post=i,type=kind,decision=action))
    return log,links

def fetch_media(url,limit):
    import requests
    u=urlsplit(url)
    if u.scheme!='https' or not (u.hostname or '').endswith(('.cdninstagram.com','.fbcdn.net')) or u.port not in (None,443):
        raise ValueError('Unsupported media host. Upload a local file instead.')
    with requests.get(url,stream=True,allow_redirects=False,timeout=20) as r:
        if r.status_code!=200:raise ValueError('Media unavailable.')
        data=bytearray()
        for part in r.iter_content(65536):
            data.extend(part)
            if len(data)>limit:raise ValueError('Media too large.')
        return bytes(data)

def rank_posts(items):
    """Use reported comment totals only. Missing totals cannot be ranked."""
    known={}
    for post in items:
        value=post.get('commentsCount',post.get('commentCount'))
        if not str(value).isdigit():continue
        url=post.get('url') or post.get('postUrl')
        if not url and post.get('shortCode'):
            kind='reel' if post.get('productType')=='clips' else 'p'
            url=f"https://www.instagram.com/{kind}/{post['shortCode']}/"
        try:info=route(url or '')
        except ValueError:continue
        if info['title']=='Profile link':continue
        known[info['url']]=dict(**info,count=int(value))
    if not known:raise ValueError('No posts with a public URL and comment count returned.')
    return dict(kind='ranked',total=len(items),posts=sorted(known.values(),key=lambda p:-p['count']))

def collect(option):
    """One confirmed, capped Apify request. Tokens and direct media links stay server-side."""
    from src.scraping.instagram_scraper import InstagramScraper,get_max_charge_usd
    from decimal import Decimal
    info=route(option['url'])
    url=info['url']
    action=option['service']
    if action not in info['services'] or option.get('confirm') is not True:raise ValueError('Confirm a supported service.')
    client=InstagramScraper().client
    cap=min(Decimal('0.10'),get_max_charge_usd())
    if action=='comments':
        actor='automly/instagram-comments-scraper'
        params=dict(postUrls=[url],resultsLimit=50)
    elif action=='audio' and info['title']=='Reel link':
        actor='apify/instagram-reel-scraper'
        params=dict(username=[url],includeDownloadedVideo=False,includeTranscript=False,includeSharesCount=False)
    else:
        actor='apify/instagram-scraper'
        params=dict(directUrls=[url],resultsType='posts',resultsLimit=10 if info['title']=='Profile link' else 1)
    from datetime import timedelta
    run=client.actor(actor).call(run_input=params,max_total_charge_usd=cap,run_timeout=timedelta(seconds=100))
    if not run or not run.default_dataset_id:raise ValueError('No public dataset returned.')
    items=list(client.dataset(run.default_dataset_id).iterate_items(limit=50))
    if not items or items[0].get('error'):raise ValueError('No public items returned. Check the link or actor limits.')
    if action=='popular':return rank_posts(items)
    if action=='comments':
        for i,item in enumerate(items):
            if not first_value(item,'id','commentId','cid'):item['id']=str(i+1)
        return clean_rows(items,'Collected comments')
    if action=='audio':
        url=next((p['videoUrl'] for p in items if p.get('videoUrl')),None)
        if not url:raise ValueError('No video audio available. Try a public reel.')
        return prepare_audio(fetch_media(url,50_000_000))
    log,links=filter_posts(items)
    gallery=[]
    for i,url in enumerate(links[:6]):
        name=f'ig{i}.jpg'
        try:photo(fetch_media(url,12_000_000),name)
        except Exception:continue
        gallery.append(name)
    return dict(title='Public photo collection',rows=log,gallery=gallery,note=f'{len(links)} candidates. Loaded {len(gallery)} of the first six. Expired or unsupported media links are skipped.')

def prepare_audio(data):
    """Convert the first five minutes to mono PCM without opening external URLs."""
    # A seekable input is needed for MP4s with a trailing metadata block.
    source=MEDIA/'incoming.bin'
    source.write_bytes(data)
    try:
        proc=subprocess.run(['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe',
                '-format_whitelist','wav,mp3,ogg,flac,mov,matroska,webm,aac','-i',str(source),
                '-t','300','-map','0:a:0','-ac','1','-ar','16000','-f','s16le','pipe:1'],
                capture_output=True,timeout=40)
    finally:source.unlink(missing_ok=True)
    if proc.returncode or not proc.stdout:raise ValueError('Audio could not be decoded. Try WAV or MP3.')
    key='upload-'+hashlib.sha256(proc.stdout).hexdigest()[:20]
    with wave.open(str(MEDIA/f'{key}.wav'),'wb') as f:
        f.setparams((1,2,16000,0,'NONE',''))
        f.writeframes(proc.stdout)
    return audio_info(key)

def audio_path(key):
    if re.fullmatch('R00[1-5]',key):return DATA/f'audio/{key}.wav'
    if re.fullmatch('upload-[0-9a-f]{20}',key):return MEDIA/f'{key}.wav'
    raise ValueError('Unknown audio file.')

def cuts(opt):
    """Convert the exact requested window to sample indices."""
    path=audio_path(opt['key'])
    with wave.open(str(path)) as f:
        frames=f.getnframes()
    start=round(float(opt['start'])*16000)
    end=min(frames,round(float(opt['end'])*16000))
    if not 0<=start<end:raise ValueError('Choose a start before the end of this recording.')
    return [(i,min(i+480000,end)) for i in range(start,end,480000)]

def audio_info(key):
    """Build the waveform and show real saved segment text when available."""
    import numpy as np
    path=audio_path(key)
    with wave.open(str(path)) as f:
        samples=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)
    duration=len(samples)/16000
    chunks=[dict(start=i,end=min(i+30,duration),text='') for i in range(0,math.ceil(duration),30)]
    if key.startswith('R'):
        checkpoint=ROOT/'outputs/gemma/segment_predictions.jsonl'
        if checkpoint.exists():
            for line in checkpoint.read_text(encoding='utf8').splitlines():
                if not line.strip():continue
                r=json.loads(line)
                if r['track_id']==key and r['status']=='success':
                    chunks[int(r['segment_id'].split('_S')[1])-1]['text']=r['prediction']['transcription']
    peaks=[round(float(np.max(np.abs(v)))/32768,4) for v in np.array_split(samples,min(720,len(samples)))]
    return dict(title='Audio review',kind='audio',key=key,duration=duration,peaks=peaks,chunks=chunks,
                fingerprint=hashlib.sha256(samples.tobytes()).hexdigest()[:16])

def transcribe_part(opt):
    """Transcribe one selected interval with the project recognizer and timed captions."""
    import soundfile as sf
    from transformers import pipeline
    key=opt['key']
    path=audio_path(key)
    parts=cuts(opt)
    import torch
    torch.set_num_threads(min(4,torch.get_num_threads()))
    model=pipeline('automatic-speech-recognition',model='openai/whisper-large-v3',device=-1)
    class Timed(WhisperSpeechRecognizer):
        def transcribe_audio(self,path):
            def capture(*args,**kwargs):
                output=model(*args,**kwargs)
                self.segments=output.get('chunks',[])
                return output
            self.pipeline=capture
            result=super().transcribe_audio(path)
            result['segments']=self.segments
            return result
    records=[]
    for number,(start,end) in enumerate(parts,1):
        print(f'Batch progress {number} of {len(parts)}',flush=True)
        samples,rate=sf.read(path,start=start,stop=end)
        if len(samples)==0:raise ValueError('No audio for this part.')
        clip=WORK/'part.wav'
        sf.write(clip,samples,rate)
        text,cues,missing=transcribe(Timed(model),[clip],15,True)
        records.append(dict(start=start/16000,end=end/16000,text=text.strip(),cues=cues,missing=missing))
    return dict(kind='part',key=key,records=records)

def colab_file(options,notebook):
    """Prepare a matching notebook and audio clip without contacting Google."""
    from pathlib import Path
    import numpy as np
    intervals=cuts(options)
    begin,end=intervals[0][0],intervals[-1][1]
    with wave.open(str(audio_path(options['key']))) as f:
        raw=f.readframes(f.getnframes())
    segment=raw[begin*2:end*2]
    if not notebook:
        output=io.BytesIO()
        with wave.open(output,'wb') as f:
            f.setparams((1,2,16000,0,'NONE',''))
            f.writeframes(segment)
        return output.getvalue()
    template=json.loads((Path(__file__).parent/'Whisper_Colab.ipynb').read_text(encoding='utf8'))
    source_id=hashlib.sha256(np.frombuffer(raw,dtype='<i2').astype(float).tobytes()).hexdigest()[:16]
    label=f"{options['key']}_{begin}-{end}.wav"
    template['cells'][0]['source'].append(f"\n\n**Your file**  `{label}`  •  {begin/16000:.2f} to {end/16000:.2f} seconds. The interval is already selected.")
    template['cells'][1]['source'][0]=f"source_id={source_id!r}\noffset={begin/16000!r}\nexpected={hashlib.sha256(segment).hexdigest()!r}\n"
    return json.dumps(template,ensure_ascii=False).encode('utf8')
