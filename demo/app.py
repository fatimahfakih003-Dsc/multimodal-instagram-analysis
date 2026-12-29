"""Local interactive demo. Launch with Start Demo.cmd from this folder."""
import sys, os, json, shutil, webbrowser, threading, subprocess, inspect, ast
import secrets
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
if sys.version_info < (3,12): raise SystemExit('Pipeline Lab requires Python 3.12 or newer.')
os.chdir(ROOT)
WORK = HERE / 'sandbox'
WORK.mkdir(exist_ok=True)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', YOLO_OFFLINE='true',
                  MPLCONFIGDIR=str(WORK/'mpl'), YOLO_CONFIG_DIR=str(WORK/'yolo'))
DATA, OUT = ROOT/'data', ROOT/'outputs'
images = sorted(p.name for p in (DATA/'images').glob('*.jpg'))
tracks = [f'R00{i}' for i in range(1,6)]
from run_pipeline import validate
from src.evaluation.audit import audit
from src.text.reporting import summarize
from src.vision import YoloDetector, get_color
from src.speech import WhisperSpeechRecognizer
from src.evaluation.speech_evaluator import evaluate_speech, SpeechEvaluator, evaluate_predictions
from src.evaluation.compare_speech import reconstruct, compare_speech
import lab, comments, activity, re
from src.text.preprocessing import normalize_arabic

def attributes(name):
    """Recompute the palette color inside each saved box."""
    from PIL import Image
    photo = Image.open(DATA/'images'/name).convert('RGB')
    objects = json.loads((OUT/'image_objects.json').read_text())[name]
    for obj in objects:
        obj['color'] = get_color(photo.crop(obj['bbox']))
    return objects

steps = {
    'check':[validate,audit], 'text':[comments.overview,summarize], 'vision':[attributes,get_color],
    'speech':[evaluate_speech,SpeechEvaluator.evaluate],
    'compare':[compare_speech,reconstruct,evaluate_predictions],
    'detect':[YoloDetector.run,get_color], 'listen':[WhisperSpeechRecognizer.transcribe_audio],
    'route':[lab.route],'filter':[lab.filter_posts],
    'instagram':[lab.collect,lab.rank_posts,lab.filter_posts,lab.fetch_media,lab.clean_rows,lab.prepare_audio],
    'comments':[lab.clean_rows,comments.prepare,comments.prepare_comments,normalize_arabic],'sheet':[lab.read_sheet,lab.clean_rows,comments.prepare,comments.prepare_comments,normalize_arabic],
    'photo':[lab.detect_photo,lab.select_boxes,get_color],'audio':[lab.audio_info],
    'part':[lab.transcribe_part,lab.cuts,lab.transcribe,WhisperSpeechRecognizer.transcribe_audio],
    'uploadAudio':[lab.prepare_audio,lab.audio_info]
}
def snippet(name,path,start,lines):
    html = highlight(''.join(lines),PythonLexer(stripnl=False),HtmlFormatter(nowrap=True)).rstrip().splitlines()
    return dict(name=name,file=path,start=start,lines=html)

def collection_source():
    path='src/scraping/instagram_scraper.py'
    source=(ROOT/path).read_text(encoding='utf8')
    node=next(n for n in ast.parse(source).body if getattr(n,'name','')=='collect_images')
    return snippet(node.name,path,node.lineno,source.splitlines(True)[node.lineno-1:node.end_lineno])

def describe(fn):
    lines, start = inspect.getsourcelines(fn)
    path = Path(inspect.getfile(fn)).relative_to(ROOT).as_posix()
    return snippet(fn.__qualname__,path,start,lines)

def execute(task, option, note):
    import pandas as pd
    if task=='route':return lab.route(option)
    if task=='instagram':return lab.collect(option)
    if task=='filter':
        rows,links=lab.filter_posts([dict(type='Image',displayUrl='a'),dict(type='Video'),dict(type='Sidecar',images=['b','c']),dict(type='Reel'),dict(type='Image',displayUrl='a')])
        return dict(title='Illustrative profile · simulated posts',rows=rows,note=f'{len(links)} unique photos. No live request.')
    if task=='comments':
        path=next((DATA/'raw').glob('comments_*.json'),None)
        if not path:
            return dict(title='Submitted cleaning counts (raw export excluded)',rows=[
                dict(raw=800,empty=18,link_only=1,no_words=223,duplicate=8,retained=550)],
                note='Source: report/project1.md. Upload the example workbook to run the cleaning rules locally.')
        return lab.clean_rows(json.loads(path.read_text(encoding='utf-8-sig')),'Local comment export')
    if task=='sheet':return lab.clean_rows(lab.read_sheet(),'Workbook · first sheet')
    if task=='photo':return lab.detect_photo(option)
    if task=='audio':return lab.audio_info(option)
    if task=='uploadAudio':return lab.prepare_audio((lab.MEDIA/'pending.bin').read_bytes())
    if task=='part':return lab.transcribe_part(option)
    def copy(rel):
        dest = WORK/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/rel, dest)
        return dest
    def table(path):
        return pd.read_csv(WORK/path).round(2).to_dict('records')
    if task=='check':
        problems=validate()
        if problems: raise ValueError(' '.join(problems))
        audit(ROOT)
        return dict(title='All project checks passed',rows=[
            dict(check='Comment alignment',count=len(pd.read_csv(DATA/'comments.csv'))),
            dict(check='Three distinct labels',count=len(json.loads((OUT/'image_objects.json').read_text()))),
            dict(check='Scored recordings',count=len(pd.read_csv(OUT/'tables/evaluation_metrics.csv')))])
    if task=='text':
        path=copy('outputs/text_results.csv')
        return comments.overview(path,submitted=True)
    if task in ('classify','batch'):
        from src.text.analyzer import ArabicTextAnalyzer, AnalyzerConfig
        note([comments.classify,comments.prepare,comments.prepare_comments,normalize_arabic,
              ArabicTextAnalyzer.__init__,ArabicTextAnalyzer.analyze,comments.overview,summarize])
        return comments.classify(option if task=='classify' else None,ArabicTextAnalyzer,AnalyzerConfig)
    if task in ('vision','detect'):
        if task=='vision':
            objects=attributes(option)
            photo=OUT/'annotated'/option
        else:
            if not (ROOT/'yolo11m.pt').is_file():raise ValueError('Local yolo11m.pt missing. Use saved boxes.')
            folder=WORK/'single'/Path(option).stem
            folder.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(DATA/'images'/option,folder/option)
            objects=YoloDetector().run(folder,WORK/'vision').get(option,[])
            if not objects:raise ValueError('Fewer than three labels detected.')
            photo=WORK/'vision/annotated'/option
        shutil.copyfile(photo,WORK/'preview.jpg')
        return dict(title=option,image='photo',rows=objects)
    if task=='listen':
        import soundfile as sf
        from transformers import pipeline
        samples,rate=sf.read(DATA/f'audio/{option}.wav',frames=8*16000)
        clip=WORK/'clip.wav'
        sf.write(clip,samples,rate)
        model=pipeline('automatic-speech-recognition',model='openai/whisper-large-v3',device=-1)
        return dict(title='First 8 seconds · CPU',rows=[WhisperSpeechRecognizer(model).transcribe_audio(clip)])
    for track in tracks:
        copy(f'data/gold/transcripts/{track}.txt')
        copy(f'outputs/transcripts/{track}.txt')
    copy('outputs/transcripts/transcripts.csv')
    if task=='speech':
        evaluate_speech(WORK)
        return dict(title='Whisper · corpus and recordings',rows=table('outputs/tables/whisper_overall.csv'),
                    detail=table('outputs/tables/evaluation_metrics.csv'))
    if task=='compare':
        if not ((OUT/'gemma/segment_predictions.jsonl').exists() and (DATA/'audio_segments/manifest.csv').exists()):
            shutil.copyfile(OUT/'figures/speech_comparison.png',WORK/'saved.png')
            return dict(title='Saved comparison (no new inference or scoring)',image='saved',
                        rows=pd.read_csv(OUT/'gemma/comparison.csv').round(2).to_dict('records'),
                        detail=pd.read_csv(OUT/'gemma/per_track.csv')[['sample_id','system','WER_pct','CER_pct']].round(2).to_dict('records'))
        for track in tracks:copy(f'data/audio/{track}.wav')
        copy('data/audio_segments/manifest.csv')
        copy('outputs/gemma/segment_predictions.jsonl')
        compare_speech(WORK)
        return dict(title='Full recordings · same references',rows=table('outputs/gemma/comparison.csv'),image='comparison')

def worker(task,option,send):
    monitor=sys.monitoring
    watched=[]
    def watch(functions):
        send(code=[describe(f) for f in functions])
        monitor.use_tool_id(4,'demo')
        seen={}
        lookup={f.__code__:i for i,f in enumerate(functions)}
        def line(code,number):
            if number not in seen.setdefault(code,set()):
                seen[code].add(number)
                send(hit=[lookup[code],number])
        monitor.register_callback(4,monitor.events.LINE,line)
        for code in lookup:
            watched.append(code)
            monitor.set_local_events(4,code,monitor.events.LINE)
    try:
        if task not in ('classify','batch'):watch(steps[task])
        send(result=execute(task,option,watch))
    finally:
        if watched:
            for code in watched:monitor.set_local_events(4,code,0)
            monitor.register_callback(4,monitor.events.LINE,None)
            monitor.free_tool_id(4)

if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='worker':
    try:worker(sys.argv[2],json.loads(sys.stdin.readline()),lambda **e:print('@@'+json.dumps(e),flush=True))
    except Exception as exc:
        if sys.argv[2]=='instagram' and type(exc)!=ValueError:exc=ValueError('Collection failed. Check actor access and usage before retrying.')
        print('@@'+json.dumps(dict(error=type(exc).__name__+' · '+str(exc)[:240])))
    sys.exit()

assets={'saved':'saved.png','fresh':'fresh/figures/sentiment_distribution.png','custom':'custom.jpg','photo':'preview.jpg','chart':'outputs/figures/sentiment_distribution.png',
        'comparison':'outputs/figures/speech_comparison.png'}
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,data,mime='application/json'):
        body=data if isinstance(data,bytes) else json.dumps(data).encode()
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def audio(self,path):
        size=path.stat().st_size
        start,end=0,size-1
        partial=self.headers.get('Range')
        if partial:
            found=re.fullmatch(r'bytes=(\d+)-(\d*)',partial)
            if not found:return self.send_error(416)
            start=int(found[1]);end=min(end,int(found[2] or end))
            if start>end:return self.send_error(416)
        self.send_response(206 if partial else 200)
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Type','audio/wav')
        self.send_header('Content-Length',str(end-start+1))
        if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        with path.open('rb') as f:
            f.seek(start)
            try:self.wfile.write(f.read(end-start+1))
            except ConnectionError:pass
    def do_GET(self):
        if self.headers.get('Host')!=HOST:return self.send_error(403)
        path=urlsplit(self.path).path[1:]
        if not path:return self.reply((HERE/'index.html').read_bytes(),'text/html;charset=utf-8')
        if path=='lab.js':return self.reply((HERE/path).read_bytes(),'text/javascript;charset=utf-8')
        if path=='lab.css':return self.reply((HERE/path).read_bytes(),'text/css;charset=utf-8')
        if path=='template':return self.reply((HERE/'comments.xlsx').read_bytes(),'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        if path=='jobs.js':return self.reply((HERE/path).read_bytes(),'text/javascript;charset=utf-8')
        if path=='colab':return self.reply((HERE/'Whisper_Colab.ipynb').read_bytes(),'application/octet-stream')
        if path in ('clip.wav','clip.ipynb'):
            try:
                options={k:v[0] for k,v in parse_qs(urlsplit(self.path).query).items()}
                data=lab.colab_file(options,path=='clip.ipynb')
            except (ValueError,KeyError,FileNotFoundError,OverflowError):
                return self.send_error(400)
            return self.reply(data,'audio/wav' if path=='clip.wav' else 'application/octet-stream')
        if path=='activity.csv':return self.reply(activity.export_csv(),'text/csv;charset=utf-8')
        if path=='history':return self.reply(activity.history())
        if re.fullmatch(r'audio/(R00[1-5]|upload-[0-9a-f]{20})',path):
            audio=lab.audio_path(path.split('/')[1])
            if audio.exists():return self.audio(audio)
        if path in ['upload.jpg']+[f'ig{i}.jpg' for i in range(6)] and (lab.MEDIA/path).exists():
            return self.reply((lab.MEDIA/path).read_bytes(),'image/jpeg')
        if path=='init':
            code={k:[describe(f) for f in v] for k,v in steps.items()}
            code['collect']=[collection_source()]
            from dotenv import dotenv_values
            custom=os.getenv('PLDS_COLAB_URL') or dotenv_values(ROOT/'.env').get('PLDS_COLAB_URL') or ''
            if not re.fullmatch(r'https://colab\.research\.google\.com/drive/[\w-]+(?:#scrollTo=[\w-]+)?',custom):
                custom=''
            return self.reply(dict(images=images,tracks=tracks,code=code,token=TOKEN,colab=custom,
                                   raw=any((DATA/'raw').glob('comments_*.json'))))
        if path.startswith('state/'):return self.reply(activity.snapshot(path[6:]))
        if path in assets and (WORK/assets[path]).exists():
            return self.reply((WORK/assets[path]).read_bytes(),'image/jpeg' if path in ('photo','custom') else 'image/png')
        self.send_error(404)
    def do_POST(self):
        if self.headers.get('Origin')!='http://'+HOST or self.headers.get('Host')!=HOST or self.headers.get('X-Lab')!=TOKEN:return self.send_error(403)
        n=int(self.headers.get('Content-Length','0'))
        if self.path in ('/uploadAudio','/uploadPhoto','/uploadSheet'):
            if not 0<n<=({'/uploadAudio':50,'/uploadPhoto':12,'/uploadSheet':5}[self.path]*1000000):return self.send_error(413)
            data=self.rfile.read(n)
            with activity.lock:
                if any(j['busy'] and j['lane']=='general' for j in activity.jobs.values()):return self.send_error(409)
                try:
                    if self.path=='/uploadPhoto':lab.photo(data,'upload.jpg')
                    if self.path=='/uploadSheet':(lab.MEDIA/'sheet.xlsx').write_bytes(data)
                    if self.path=='/uploadAudio':
                        (lab.MEDIA/'pending.bin').write_bytes(data)
                        return self.reply(activity.launch('uploadAudio','',worker,__file__))
                except Exception:return self.send_error(400)
            return self.reply(True)

        if not 0<n<4096:return self.send_error(400)
        req=json.loads(self.rfile.read(n))
        if self.path=='/cancel':
            activity.cancel(req['id'])
            return self.reply(True)
        if self.path in ('/feedback','/shown'):
            activity.mark(req['id'],self.path[1:],req['value'])
            return self.reply(True)
        if self.path=='/importTime':
            return self.reply(activity.record_external(req['seconds']))
        if self.path!='/run':return self.send_error(404)
        task,opt=req['task'],req['option']
        if task not in (set(steps)-{'uploadAudio'})|{'classify','batch'}:return self.send_error(400)
        if task=='audio' and opt not in tracks+['upload']:return self.send_error(400)
        if task=='photo' and (opt['mode'] not in ('all','project') or opt['name'] not in ['upload.jpg']+[f'ig{i}.jpg' for i in range(6)]):return self.send_error(400)
        if task=='part':
            try:lab.cuts(opt)
            except Exception:return self.send_error(400)
        if task=='instagram' and opt.get('service') not in ('photos','audio','popular','comments'):return self.send_error(400)
        if task=='batch' and (not (WORK/'batch.txt').exists() or opt!=(WORK/'batch.txt').read_text()):return self.send_error(409)
        if task in ('vision','detect') and opt not in images:return self.send_error(400)
        if task=='listen' and opt not in tracks:return self.send_error(400)
        if task=='classify' and not 0<len(opt.strip())<=200:return self.send_error(400)
        job=activity.launch(task,opt,worker,__file__)
        if not job:return self.send_error(409)
        self.reply(job)

if __name__=='__main__':
    activity.init()
    TOKEN=secrets.token_urlsafe()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    HOST='127.0.0.1:'+str(server.server_port)
    url='http://'+HOST
    print(url,flush=True)
    if '--test' not in sys.argv:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        for key in list(activity.jobs):activity.cancel(key)
