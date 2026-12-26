"""Second wave: frozen adapter CPU inference, calibration manifest frozen before new review prediction.
Read only local corpus and weights; no raw output except blinded evidence sample via local console."""
import sys,hashlib,json,time,random,collections,math,csv
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
import numpy as np
from sample2 import corpora,identity
from data import ROOT,FILES,digest,ASPECTS
from experiment import rule,segments,ASSETS
from analyze_review import load_cpu
from sklearn.metrics import average_precision_score
BETA=[0.,.5,1.,1.5];TH=[.30,.40,.50,.60,.70,.80,.90];BANDS=[.10,.15,.20]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def yy(labels):return np.array([[int(i in x) for i in range(6)] for x in labels],np.int8)
def get_scores(pred,rs):
    docs=[r['t'] for r in rs];cs=[segments(t) for t in docs]
    terms=docs+[s for x in cs for s in x]
    out=[]
    for i in range(0,len(terms),16):out.extend(pred(terms[i:i+16]))
    z=np.asarray(out);pp=z[:len(docs)];j=len(docs);cl=[]
    for x in cs:cl.append(z[j:j+len(x)]);j+=len(x)
    assert j==len(z) and pp.shape==(len(rs),6)
    rr=np.stack([rule(t) for t in docs]);return pp,rr,cs,cl
def fuse(p,r,beta):
    q=np.clip(p,1e-4,1-1e-4)
    return 1/(1+np.exp(-(np.log(q/(1-q))+beta*r)))
def counts(y,z):
    y=np.asarray(y,dtype=bool);z=np.asarray(z,dtype=bool)
    return np.stack([(y&z).sum(0),(~y&z).sum(0),(y&~z).sum(0),(~y&~z).sum(0)],axis=-1)
def agg(c):
    c=np.asarray(c);t,f,n,tn=c.sum(0);pr=t/max(1,t+f);re=t/max(1,t+n)
    return dict(tp=int(t),fp=int(f),fn=int(n),tn=int(tn),precision=float(pr),recall=float(re),f1=float(2*t/max(1,2*t+f+n)),f05=float(1.25*t/max(1,1.25*t+.25*n+f)),cells=int(t+f+n+tn))
def met(y,z,rs):
    c=counts(y,z);a=agg(c);a.update(per_aspect=c.tolist(),support=y.sum(0).tolist(),exact=float(np.all(y==z,axis=1).mean()),n=len(y))
    a['games_positive_per_aspect']=[len({r['game'] for r,b in zip(rs,y[:,i]) if b}) for i in range(6)]
    for u in (True,False):
        m=np.array([x['up']==u for x in rs]);a['recommended' if u else 'not_recommended']={**agg(counts(y[m],z[m])),'n':int(m.sum())}
    return a
def stratum_balanced(y,z,rows):
    # Same weight to both previous sampling strata; not population prevalence.
    a=[]
    for s in ('random','enriched'):
        m=np.array([r['stratum']==s for r in rows])
        if m.any():a.append(agg(counts(y[m],z[m]))['f05'])
    return float(np.mean(a))
def select(p,r,y,rows):
    m=np.array([x['stratum']=='random' for x in rows]);e=~m
    def brier(s,mask):return float(np.mean((s[mask]-y[mask])**2))
    base=fuse(p,r,0);base_m=brier(base,m);base_bal=(base_m+brier(base,e))/2
    grid=[]
    for b in BETA:
        s=fuse(p,r,b);br=(brier(s,m)+brier(s,e))/2;rm=brier(s,m)
        eligible=b==0 or (br<=base_bal-.002 and rm<=base_m)
        grid.append(dict(beta=b,brier_bal=br,brier_random=rm,eligible=bool(eligible)))
    b=min((x for x in grid if x['eligible']),key=lambda x:(x['brier_bal'],x['beta']))['beta']
    s=fuse(p,r,b)
    def choose(x):
        z=[(stratum_balanced(y,x>=t,rows),-abs(t-.5),-t,t) for t in TH]
        return max(z)[-1]
    return dict(beta=b,t_fusion=choose(s),t_lora=choose(p),brier_grid=grid,objective='Brier balanced-stratum, random nondegradation and >=0.002 gain; forced thresholds equal-stratum F0.5, ties nearest .5 then lower',strata={'random':int(m.sum()),'enriched':int(e.sum())})
def decision(s,r,t,delta):
    if delta==0:return (s>=t).astype(np.int8)
    lo=max(.05,t-delta);hi=min(.95,t+delta)
    return np.where(s>=hi,1,np.where((s<=lo)&(r==0),0,-1)).astype(np.int8)
def selective(y,z,forced):
    decided=z!=-1;unc=~decided;pr=z==1;gold=y.astype(bool);neg=z==0
    tp=int((pr&gold).sum());fp=int((pr&~gold).sum())
    tn=int((neg&~gold).sum());fn=int((neg&gold).sum())
    error= int((decided&(z!=y)).sum());uerr=int((unc&(forced!=y)).sum());n=int(y.size)
    fullzero=np.all(z==0,axis=1);reviewunc=(~pr.any(1))&unc.any(1);fullpos=pr.any(1)&~unc.any(1);partial=pr.any(1)&unc.any(1)
    return dict(coverage=float(decided.mean()),n_cells=n,decided=int(decided.sum()),abstained=int(unc.sum()),tp=tp,fp=fp,fn=fn,tn=tn,decided_error_rate=error/max(1,int(decided.sum())),abstained_forced_error_rate=uerr/max(1,int(unc.sum())),forced_error_in_abstained=uerr,abstained_positive=int((unc&gold).sum()),accepted_precision=tp/max(1,tp+fp),accepted_recall_all=tp/max(1,int(gold.sum())),utility=float(1-(2*fp+fn+.25*unc.sum())/n),all_absent=int(fullzero.sum()),all_absent_with_gold_aspect=int((fullzero&gold.any(1)).sum()),unresolved_zero=int(reviewunc.sum()),fully_resolved_positive=int(fullpos.sum()),partially_resolved_positive=int(partial.sum()))
def select_band(y,s,r,t):
    q=s>=t;base=selective(y,decision(s,r,t,0),q);opts=[{'delta':0.,'eligible':True,**base}]
    for delta in BANDS:
        z=decision(s,r,t,delta);a=selective(y,z,q)
        ok=a['coverage']>=.85 and a['unresolved_zero']/len(y)<=.25 and a['abstained']>0 and a['abstained_forced_error_rate']>=2*a['decided_error_rate'] and a['utility']>base['utility']
        opts.append({'delta':delta,'eligible':bool(ok),**a})
    return max((x for x in opts if x['eligible']),key=lambda x:(x['utility'],-x['delta']))['delta'],opts
def policies(p,r,cal):
    s=fuse(p,r,cal['beta']);return {'rule':r.astype(bool),'lora_05':p>=.5,'union_05':(p>=.5)|(r==1),'intersection_05':(p>=.5)&(r==1),'lora_calibrated':p>=cal['t_lora'],'fusion':s>=cal['t_fusion']},s
def paired_bootstrap(y,z,rows):
    keys=sorted({r['game'] for r in rows})
    per={m:np.array([counts(y[np.array([r['game']==g for r in rows])],v[np.array([r['game']==g for r in rows])]) for g in keys]) for m,v in z.items()}
    rng=np.random.default_rng(2612262317);idx=rng.integers(0,len(keys),size=(5000,len(keys)))
    draws={}
    for m,arr in per.items():
        x=arr[idx].sum((1,2));tp,fp,fn,tn=x.T
        draws[m]=np.stack([2*tp/np.maximum(1,2*tp+fp+fn),1.25*tp/np.maximum(1,1.25*tp+.25*fn+fp)],axis=1)
    def ci(v):return [float(x) for x in np.quantile(v,[.025,.975])]
    return {'replicates':5000,'games':len(keys),'paired_fusion_minus':{k:{'f1':ci(draws['fusion'][:,0]-draws[k][:,0]),'f05':ci(draws['fusion'][:,1]-draws[k][:,1])} for k in ('rule','lora_05','lora_calibrated')},'intervals':{k:{'f1':ci(v[:,0]),'f05':ci(v[:,1])} for k,v in draws.items()}}
def fixture():
    pairs=[
    (0,'최적화가 안 돼서 프레임이 계속 떨어진다.','최적화가 잘 돼서 프레임이 안정적으로 유지된다.'),
    (0,'게임 중 스터터링이 너무 심해서 화면이 계속 끊긴다.','게임 중 스터터링이 전혀 없어서 화면이 부드럽다.'),
    (1,'버그 때문에 저장 파일이 날아갔다.','버그가 없고 저장 파일에도 문제가 없다.'),
    (1,'실행하면 계속 튕겨서 시작을 못한다.','이전에는 튕겼지만 최신 업데이트 이후 정상 실행된다.'),
    (2,'서버 연결이 자꾸 끊겨서 멀티를 못한다.','서버 연결이 안정적이라서 멀티가 잘된다.'),
    (2,'매칭이 매번 십 분이나 걸려 게임을 못하겠다.','매칭이 금방 잡혀서 기다릴 필요가 없다.'),
    (3,'적의 체력이 너무 높아서 밸런스가 망가졌다.','적의 체력과 공격력 밸런스가 적절하다.'),
    (3,'조작감이 너무 둔해서 피하기가 어렵다.','조작감이 좋아서 공격을 피하기 편하다.'),
    (4,'DLC 가격이 터무니없이 비싸다.','DLC 가격이 합리적이고 부담스럽지 않다.'),
    (4,'현금 과금을 강요하는 구조라서 돈이 아깝다.','현금 과금 강요가 없어서 부담 없이 즐길 수 있다.'),
    (5,'스토리 전개가 단조롭고 후반이 지루하다.','스토리 전개가 다채롭고 후반도 지루하지 않다.'),
    (5,'UI가 불편해서 필요한 메뉴를 찾기 힘들다.','UI가 직관적이라 필요한 메뉴를 쉽게 찾는다.')]
    rs=[];labels=[]
    for i,a,b in pairs:
        rs.extend([dict(t=a,up=False,game=len(rs)//2),dict(t=b,up=True,game=len(rs)//2)]);labels.extend([[i],[]])
    return rs,yy(labels)
def evidence_samples(new,y,z,rr,cs,cl):
    # Deduplicated candidates from rule or selected fusion; blind model provenance in printed audit.
    rows=[]
    for i,r in enumerate(new):
        for k in range(6):
            if not (z['rule'][i,k] or z['fusion'][i,k]):continue
            ss=cs[i];opts=[j for j,s in enumerate(ss) if rule(s)[k]]
            # use rule evidence when available; otherwise top clause score
            ci=opts[0] if opts else int(np.argmax(cl[i][:,k]));quote=ss[ci];assert quote in r['t']
            rows.append(dict(i=i,k=k,ci=ci,rule=bool(z['rule'][i,k]),fusion=bool(z['fusion'][i,k]),gold=bool(y[i,k])))
    rng=random.Random(2612262318);rng.shuffle(rows);picked=rows[:min(24,len(rows))]
    key=[{**x,'audit_id':j} for j,x in enumerate(picked)];write(P/'evidence-key-local.json',key)
    print('EVIDENCE AUDIT',len(key),flush=True)
    for j,x in enumerate(picked):
        print(f'{j:02} {ASPECTS[x["k"]]} | EXCERPT: {cs[x["i"]][x["ci"]]} | CONTEXT: {new[x["i"]]["t"]}',flush=True)
    return {'available_unique_candidates':len(rows),'audit_sample':len(key),'verbatim':len(rows),'audit_pending':True}
def main():
    old,new=corpora();g1=read(P.parent/'gold-local.json');g2=read(P/'gold2-local.json')
    assert identity(old)==g1['sample_digest'] and identity(new)==g2['sample_digest'] and len(new)==78
    assert len(g1['labels'])==len(old) and len(g2['labels'])==len(new)
    y1=yy(g1['labels']);y2=yy(g2['labels'])
    source_before={f:digest(ROOT/f) for f in FILES};adapter=digest(P.parent/'lora-adapter-local.safetensors')
    verified=read(ASSETS/'model-verified.json');assert all(digest(ASSETS/'model'/r['file'])==r['sha256'] for r in verified)
    start=time.perf_counter();pred=load_cpu();print('frozen CPU model loaded',flush=True)
    t=time.perf_counter();pp,rr,_,_=get_scores(pred,old);cal_s=time.perf_counter()-t
    cal=select(pp,rr,y1,old);s=fuse(pp,rr,cal['beta']);cal['delta'],cal['band_grid']=select_band(y1,s,rr,cal['t_fusion'])
    # Game-held-out sensitivity of selection among old rows, no tuning on fresh rows.
    oof={k:np.zeros_like(y1,dtype=bool) for k in ('lora_calibrated','fusion')};picked=collections.Counter()
    for g in sorted({r['game'] for r in old}):
        m=np.array([r['game']==g for r in old]);cc=select(pp[~m],rr[~m],y1[~m],[v for v,b in zip(old,~m) if b]);preds,_=policies(pp[m],rr[m],cc)
        for k in oof:oof[k][m]=preds[k]
        picked[str((cc['beta'],cc['t_fusion'],cc['t_lora']))]+=1
    cal['old_grouped_oof']={k:agg(counts(y1,v)) for k,v in oof.items()};cal['fold_parameter_frequency']=dict(picked)
    cal.update(calibration_digest=identity(old),calibration_labels_sha=digest(P.parent/'gold-local.json'),test_digest=identity(new),test_labels_sha=digest(P/'gold2-local.json'),adapter_sha=adapter,new_n=len(new),source_hash=source_before)
    write(P/'locked-policy.json',cal);lock_hash=digest(P/'locked-policy.json');print('LOCKED',cal['beta'],cal['t_fusion'],cal['t_lora'],cal['delta'],lock_hash,flush=True)
    oldp,_=policies(pp,rr,cal);calmetrics={k:met(y1,v,old) for k,v in oldp.items()}
    # Fresh review predictions strictly after frozen policy file.
    t=time.perf_counter();p,r,cs,cl=get_scores(pred,new);test_s=time.perf_counter()-t;z,s=policies(p,r,cal)
    result={k:met(y2,v,new) for k,v in z.items()}
    diag={'lora_brier':float(np.mean((p-y2)**2)),'fusion_brier':float(np.mean((s-y2)**2)),'lora_ap':float(average_precision_score(y2.reshape(-1),p.reshape(-1))),'fusion_ap':float(average_precision_score(y2.reshape(-1),s.reshape(-1)))}
    sel=selective(y2,decision(s,r,cal['t_fusion'],cal['delta']),z['fusion'])
    fresh=paired_bootstrap(y2,z,new)
    syn,sy=fixture();sp,sr,_,_=get_scores(pred,syn);sz,_=policies(sp,sr,cal)
    synth={k:{**met(sy,v,syn),'positive_target_found':int((v&sy).sum()),'negative_any_fp':int(v[1::2].any(1).sum()),'exact_both_of_12':int(np.all((v==sy).all(1).reshape(12,2),axis=1).sum())} for k,v in sz.items()}
    ev=evidence_samples(new,y2,z,r,cs,cl)
    # Human pilot stays local; intentionally no label/prediction/metadata. Existing gold remains separate.
    gg=sorted({r['game'] for r in new});rng=random.Random(2612262319);selg=rng.sample(gg,6);human=[]
    for g in selg:
        cand=[i for i,x in enumerate(new) if x['game']==g]
        ix=rng.sample(cand,min(2,len(cand)));human.extend(ix)
    rng.shuffle(human);write(P/'human-pilot-key-local.json',{'indices':human,'sample_digest':identity(new)})
    with (P/'human-pilot-private.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['row_id','review_text','aspects','minimal_exact_quotes','none_or_ambiguous','note'])
        for j,i in enumerate(human):
            t=new[i]['t'];assert t
            # Prevent spreadsheet formula interpretation for untrusted text.
            if t.startswith(('=','+','-','@')):t="'"+t
            w.writerow([f'R{j+1:02}',t,'','','',''])
    assert digest(P/'locked-policy.json')==lock_hash and adapter==digest(P.parent/'lora-adapter-local.safetensors') and all(digest(ROOT/f)==h for f,h in source_before.items())
    out={'n':len(new),'games':len({r['game'] for r in new}),'vote_counts':{str(u):sum(r['up']==u for r in new) for u in (True,False)},'new_gold_support':y2.sum(0).tolist(),'new_other':sum(6 in x for x in g2['labels']),'new_with_aspect':int(y2.any(1).sum()),'gold_recommended_with_aspect':sum(bool(x['up'] and yy.any()) for x,yy in zip(new,y2)),'sample_digest':identity(new),'source_hash':source_before,'adapter_sha':adapter,'locked_policy_sha':lock_hash,'calibration':calmetrics,'fresh':result,'selective':sel,'calibration_sec':cal_s,'fresh_sec':test_s,'wall_sec':time.perf_counter()-start,'score_diagnostics':diag,'bootstrap':fresh,'synthetic':synth,'evidence':ev,'human_pilot_rows':len(human),'limits':'Single GPT reference, no human gold, same 20 games as calibration; new distinct reviews sampled independent of rules but balanced vote strata. Scores are not calibrated probabilities. Evidence exact copy not semantics; reviewer pilot not completed.'}
    write(P/'aggregate.json',out)
    print('COMPLETE fresh',[(k,round(v['f1'],3),round(v['f05'],3),v['tp'],v['fp'],v['fn']) for k,v in result.items()],flush=True)
if __name__=='__main__':main()
