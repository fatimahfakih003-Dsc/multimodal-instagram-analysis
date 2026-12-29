"""Local metrics only. No prompts, URLs, audio or model outputs in the log."""
import sqlite3, time, threading, secrets, subprocess, json, sys, os
from datetime import datetime
from pathlib import Path

DB=Path(__file__).parent/'sandbox'/('test-activity.sqlite' if '--test' in sys.argv else 'activity.sqlite')
lock=threading.RLock()
jobs={}
session=None

def sql(statement,*args):
    db=sqlite3.connect(DB,timeout=10)
    db.row_factory=sqlite3.Row
    try:
        with db:return [dict(r) for r in db.execute(statement,args)]
    finally:db.close()

def init():
    global session
    sql('CREATE TABLE IF NOT EXISTS launches (id TEXT PRIMARY KEY, started TEXT)')
    sql('CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, session TEXT, started TEXT, service TEXT, status TEXT, runtime_s REAL, visible_s REAL, feedback TEXT)')
    session=secrets.token_hex(8)
    sql('INSERT INTO launches VALUES(?,?)',session,datetime.now().isoformat(timespec='seconds'))

def history():
    return dict(launches=sql('SELECT COUNT(*) n FROM launches')[0]['n'],
                counts=sql("SELECT service,COUNT(*) runs,SUM(status='done') completed,ROUND(AVG(CASE WHEN status='done' THEN runtime_s END),2) mean_s FROM runs GROUP BY service ORDER BY runs DESC"),
                recent=sql('SELECT * FROM runs ORDER BY rowid DESC LIMIT 150'))

def export_csv():
    import csv,io
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(['launch','started_local','service','status','runtime_s','visible_s','feedback'])
    for row in sql('SELECT session,started,service,status,runtime_s,visible_s,feedback FROM runs ORDER BY rowid'):
        writer.writerow(row.values())
    return buf.getvalue().encode('utf-8-sig')

def mark(id,kind,value):
    if kind=='shown' and isinstance(value,(float,int)) and 0<=value<86400:
        sql('UPDATE runs SET visible_s=COALESCE(visible_s,?) WHERE id=?',round(value,3),id)
    if kind=='feedback' and value in ['Expected','Unexpected','Unsure']:
        sql('UPDATE runs SET feedback=? WHERE id=?',value,id)

def record_external(seconds):
    if not isinstance(seconds,(int,float)) or not 0<=seconds<=86400:raise ValueError()
    key=secrets.token_hex(8)
    sql('INSERT INTO runs VALUES(?,?,?,?,?,?,NULL,NULL)',key,session,datetime.now().isoformat(timespec='seconds'),'colab · imported','done',round(seconds,3))
    return key

def launch(task,option,worker,entry):
    with lock:
        lane='speech' if task in ('part','listen') else 'general'
        if any(j['lane']==lane and j['busy'] for j in jobs.values()):return None
        key=secrets.token_hex(8)
        label='instagram/'+option['service'] if task=='instagram' else task
        sql('INSERT INTO runs VALUES(?,?,?,?,?,NULL,NULL,NULL)',key,session,datetime.now().isoformat(timespec='seconds'),label,'running')
        data=dict(id=key,lane=lane,task=task,hits=[],busy=True)
        jobs[key]=data
        old=[k for k,j in jobs.items() if not j['busy'] and j['lane']==lane]
        for k in old[:-3]:del jobs[k]
        threading.Thread(target=execute,args=(data,option,worker,entry),daemon=True).start()
        return key

def cancel(key):
    with lock:
        j=jobs.get(key)
        if not j or not j['busy']:return
        j['stopped']=True
        p=j.get('proc')
        if p and p.poll() is None:
            if os.name=='nt':
                import psutil
                try:
                    for child in reversed(psutil.Process(p.pid).children(recursive=True)):
                        try:child.kill()
                        except psutil.NoSuchProcess:pass
                except psutil.Error:pass
            if p.poll() is None:p.kill()

def snapshot(key):
    with lock:
        j=jobs.get(key)
        if not j:return dict(error='Job no longer available.',busy=False)
        return {k:v for k,v in j.items() if k!='proc' and (k!='result' or not j['busy'])}

def execute(j,option,worker,entry):
    start=time.perf_counter()
    task=j['task']
    def update(**event):
        if j.get('stopped'):raise InterruptedError()
        if 'hit' in event:j['hits'].append(event['hit'])
        else:j.update(event)
    try:
        if task not in ('classify','batch','detect','listen','part','photo','instagram','uploadAudio','sheet'):
            worker(task,option,update)
        else:
            with subprocess.Popen([sys.executable,'-B','-X','utf8',entry,'worker',task],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    text=True,encoding='utf8',errors='replace',
                    env={**os.environ,'OMP_NUM_THREADS':'3','MKL_NUM_THREADS':'3'}) as p:
                with lock:
                    j['proc']=p
                    if j.get('stopped'):p.kill()
                timer=threading.Timer(1800 if task in ('batch','part') else 300,p.kill)
                timer.daemon=True
                timer.start()
                try:
                    p.stdin.write(json.dumps(option)+'\n')
                    p.stdin.close()
                    for line in p.stdout:
                        if line.startswith('@@'):update(**json.loads(line[2:]))
                        elif line.startswith('Batch progress '):j['progress']=line.strip()
                finally:timer.cancel()
            if 'result' not in j and 'error' not in j:j['error']='Worker stopped. Check memory or try a shorter input.'
    except Exception as exc:
        j['error']=str(exc)[:200]
    finally:
        with lock:
            if j.get('stopped'):
                j.pop('result',None)
                j['error']='Stopped locally.'+(' An accepted Apify request may still run or incur charges.' if task=='instagram' else '')
            status='stopped' if j.get('stopped') else 'error' if 'error' in j else 'done'
            j['elapsed']=round(time.perf_counter()-start,3)
            sql('UPDATE runs SET runtime_s=?,status=? WHERE id=?',j['elapsed'],status,j['id'])
            j['busy']=False
