"""Run the team's own preprocessing, classifier, NER and report generator."""
import json, secrets
from collections import Counter
from pathlib import Path
import pandas as pd
from src.text.preprocessing import prepare_comments, normalize_arabic, MENTION_RE, URL_RE, first_value
from src.text.reporting import summarize

BASE = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parent/'sandbox'

def prepare(items):
    """Use real project rules. Use private temporary files even for a single row."""
    key=secrets.token_hex(10)
    raw=WORK/(key+'.json')
    cleaned=WORK/(key+'.csv')
    try:
        raw.write_text(json.dumps(items),encoding='utf8')
        try:
            return prepare_comments(raw,cleaned)
        except ValueError as exc:
            if not str(exc).startswith('No usable comments'): raise
            return pd.DataFrame(columns=['text_clean','comment_id'])
    finally:
        raw.unlink(missing_ok=True)
        cleaned.unlink(missing_ok=True)

def overview(path,submitted=False):
    """Recompute rankings using the project report code and count all mentions."""
    data=pd.read_csv(path,keep_default_na=False,dtype=str)
    counts=dict(Counter(data.sentiment))
    mentions=Counter()
    for raw in data.entities:
        for item in json.loads(raw):
            mentions[item['entity']]+=1
    summarize(path)
    top=json.loads((path.parent/'top_10_entities.json').read_text(encoding='utf8'))
    if submitted:
        baseline=pd.read_csv(BASE/'data/comments.csv',dtype=str,keep_default_na=False)
        if (data.comment_id.tolist()!=baseline.comment_id.tolist() or
            data.text.tolist()!=baseline.text_clean.tolist() or
            counts!={'Positive':432,'Negative':45,'Neutral':73} or
            mentions!={'PER':59,'LOC':44,'ORG':18,'MISC':57} or
            top!=json.loads((BASE/'outputs/top_10_entities.json').read_text(encoding='utf8'))):
            raise ValueError('Submission check failed. Review saved predictions, labels and rankings.')
    return dict(kind='summary',title='Verified submission · 550 comments' if submitted else f'Fresh predictions · {len(data)} comments',
                image='chart' if submitted else 'fresh',ranks=top,mentions=dict(mentions),
                rows=[dict(sentiment=k,count=counts.get(k,0),percent=round(counts.get(k,0)*100/len(data),2))
                      for k in ('Positive','Neutral','Negative')])

def classify(option,analyzer,config):
    """Capture original tokenizer offsets while the project analyzer runs its two models once."""
    if isinstance(option,str):
        frame=prepare([dict(id='demo',text=option)])
        if frame.empty:raise ValueError('Excluded before inference. Enter a comment containing letters or numbers.')
    else:
        frame=pd.read_csv(WORK/'incoming.csv',dtype=str,keep_default_na=False)
        if frame.empty:raise ValueError('No retained rows to analyze.')
    model=analyzer(config())
    ner=model.ner_model
    spans=[]
    def capture(*args,**kwargs):
        groups=list(ner(*args,**kwargs))
        spans.extend(groups)
        return groups
    model.ner_model=capture
    result=model.analyze(frame)
    if isinstance(option,str):
        row=result.iloc[0]
        marks=[]
        for item,entity in zip(spans[0],json.loads(row.entities)):
            marks.append(dict(**entity,start=item.get('start'),end=item.get('end')))
        return dict(kind='prediction',title='Live AraBERT + CAMeLBERT',original=option,cleaned=row.text,
                    sentiment=row.sentiment,confidence=float(row.sentiment_score),entities=marks)
    path=WORK/'fresh/text_results.csv'
    path.parent.mkdir(exist_ok=True)
    result.to_csv(path,index=False)
    return overview(path)
