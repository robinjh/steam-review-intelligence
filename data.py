import json,hashlib,random,re,unicodedata,collections,sys
from pathlib import Path
ROOT=Path(__import__('os').environ.get('STEAM_REVIEW_ROOT',str(Path(__file__).resolve().parent/'data-root')))
OUT=Path(__file__).resolve().parent
FILES=['data/expanded.jsonl','data/external.jsonl','holdout/data/new.jsonl']
ASPECTS=['performance','stability','network','gameplay','money','content_ux']
MAP={'성능·최적화':0,'버그·오류':1,'접속·서버':2,'밸런스·난이도':3,'가격·과금':4,'콘텐츠·반복':5,'운영·업데이트':5,'조작·UI':5,'번역·언어':5}
def read(p):
    with p.open(encoding='utf-8-sig') as f:return [json.loads(s) for s in f if s.strip()]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def clean(s):
    s=unicodedata.normalize('NFKC',s)
    s=re.sub(r'https?://\S+|[\w.+-]+@[\w.-]+\.\w+|@[\w.-]+|\d{7,}|\[/?[a-zA-Z]+(?:=[^]]*)?\]',' ',s)
    return ' '.join(s.split())
def norm(s):return re.sub(r'[^가-힣a-z0-9]+','',clean(s).lower())
def tags(r):return sorted({MAP[k] for k in r['hits'] if k in MAP})
def load():
    rows=[read(ROOT/f) for f in FILES]
    assert len(set.intersection(*[{r['appid'] for r in s} for s in rows]))==0
    assert all(not ({r['appid'] for r in rows[i]}&{r['appid'] for r in rows[j]}) for i in range(3) for j in range(i))
    seen=set();ids=set();out=[]
    for rs in rows:
        v=[]
        for r in rs:
            if not r['substantive']:continue
            t=clean(r['review']);n=norm(t)
            if not n or n in seen or r['uid'] in ids:continue
            seen.add(n);ids.add(r['uid']);v.append(dict(t=t,game=r['appid'],up=r['voted_up'],y=tags(r),source_id=r['uid']))
        out.append(v)
    return out
def sample(rows):
    rng=random.Random(26122622);r=[x for x in rows if 20<=len(x['t'])<=200 and re.search('[가-힣]',x['t'])]
    games=sorted({x['game'] for x in r});result=[]
    for game in games:
        pool=[x for x in r if x['game']==game];used=set()
        for up in [True,False]:
            xs=[x for x in pool if x['up']==up and x['source_id'] not in used]
            if not xs:continue
            x=rng.choice(xs);used.add(x['source_id']);result.append(dict(x,stratum='random'))
        for up in [True,False]:
            xs=[x for x in pool if x['up']==up and x['y'] and x['source_id'] not in used]
            if not xs:xs=[x for x in pool if x['y'] and x['source_id'] not in used]
            if not xs:continue
            x=rng.choice(xs);used.add(x['source_id']);result.append(dict(x,stratum='enriched'))
    rng.shuffle(result);return result
if __name__=='__main__':
    tr,dv,te=load();sel=sample(te)
    print('COHORTS',[(len(s),len({x['game'] for x in s})) for s in (tr,dv,te)],'SAMPLE',len(sel),flush=True)
    print('SAMPLE_DIGEST',hashlib.sha256(json.dumps([(x['t'],x['game'],x['up'],x['stratum']) for x in sel],ensure_ascii=False).encode()).hexdigest())
    for i,x in enumerate(sel):print(f'{i:02} {x["t"]}')
