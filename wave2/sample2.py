import sys,random,json,hashlib,re
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from data import load,sample,norm,ROOT,FILES,digest
SEED=2612262314
def identity(rows):return hashlib.sha256(json.dumps([(x['t'],x['game'],x['up'],x['stratum']) for x in rows],ensure_ascii=False).encode()).hexdigest()
def corpora():
    a=json.loads((P.parent/'audit.json').read_text(encoding='utf8'))
    assert all(digest(ROOT/f)==a['source_after'][f] for f in FILES)
    tr,dv,te=load()
    old=sample(te);assert len(old)==76 and identity(old)==a['sample_hash']
    assert digest(P.parent/'gold-local.json')==a['label_hash']
    ids={x['source_id'] for x in old};ts={norm(x['t']) for x in old};rng=random.Random(SEED)
    pool=[x for x in te if x['source_id'] not in ids and norm(x['t']) not in ts and 20<=len(x['t'])<=200 and re.search('[가-힣]',x['t'])]
    out=[]
    for game in sorted({x['game'] for x in te}):
        for up in (True,False):
            xs=[x for x in pool if x['game']==game and x['up']==up]
            out.extend(dict(x,stratum='fresh') for x in rng.sample(xs,min(2,len(xs))))
    rng.shuffle(out)
    assert len(out)<=80 and len({x['source_id'] for x in out})==len(out) and not ({x['source_id'] for x in out}&ids)
    return old,out
if __name__=='__main__':
    old,new=corpora()
    print('BLIND SAMPLE',len(new),identity(new),flush=True)
    for i,x in enumerate(new):print(f'{i:02} {x["t"]}')
