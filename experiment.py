"""Local-only weak-supervision experiment. No review content, IDs or individual scores exported."""
import os,sys,math,json,time,random,hashlib,re,collections
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from threadpoolctl import threadpool_limits
from data import *
P=Path(__file__).resolve().parent
ASSETS=Path(os.environ.get('QWEN_ASSETS',str(P/'assets')))
sys.path.insert(0,str(ROOT))
from complaints import detect
sys.path.insert(0,str(ASSETS/'deps'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModel
from safetensors.torch import save_file,load_file
SEED=26122622; R=8; ALPHA=16; MAX=192
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def rule(s):
    y=np.zeros(6,dtype=np.int8)
    for k in detect(s):
        if k in MAP:y[MAP[k]]=1
    return y
def matrix(rows):return np.array([rule(r['t']) for r in rows])
def select(rows,limit,seed):
    rng=random.Random(seed); rows=[r for r in rows if 20<=len(r['t'])<=200]
    # weak positive pool and same number of unlabelled reviews, irrespective of recommendation.
    pools=[[],[]]
    for r in rows:
        v=rule(r['t']);pools[int(v.any())].append((r,v))
    pos=pools[1];rng.shuffle(pos);pos=pos[:limit];neg=rng.sample(pools[0],min(len(pools[0]),len(pos)))
    v=pos+neg;rng.shuffle(v);return [x[0] for x in v],np.stack([x[1] for x in v]),[len(x) for x in pools]
def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    tp=(y&p).sum(0);fp=((1-y)&p).sum(0);fn=(y&(1-p)).sum(0)
    den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(6,float),where=den>0)
    return dict(n=len(y),support=y.sum(0).tolist(),predicted=p.sum(0).tolist(),tp=tp.tolist(),fp=fp.tolist(),fn=fn.tolist(),f1=f.tolist(),macro_supported_f1=float(f[y.sum(0)>0].mean()) if (y.sum(0)>0).any() else None,micro_f1=float(2*tp.sum()/max(1,den.sum())),exact=float(np.all(y==p,axis=1).mean()),any_precision=float((y.any(1)&p.any(1)).sum()/max(1,p.any(1).sum())),any_recall=float((y.any(1)&p.any(1)).sum()/max(1,y.any(1).sum())))
def scores(cf,Y,rows,gold,extra):
    out={}
    for s in ('all','random','enriched'):
        m=np.array([s=='all' or r['stratum']==s for r in rows])
        out[s]=metrics(Y[m],cf[m])
        up=np.array([r['up'] for r in rows])[m];has=Y[m].any(1);anyp=cf[m].any(1)
        out[s]['recommendation_vs_actionable_gold']={'up_with_aspect':int((up&has).sum()),'up_without_aspect':int((up&~has).sum()),'down_with_aspect':int((~up&has).sum()),'down_without_aspect':int((~up&~has).sum())}
        out[s]['up_actionable_recall']=float((up&has&anyp).sum()/max(1,(up&has).sum()))
        out[s]['down_without_aspect_false_positives']=int((~up&~has&anyp).sum())
        out[s]['other_only']=int(sum(6 in g and not any(i<6 for i in g) for g,ok in zip(gold,m) if ok))
    return dict(out,**extra)
def segments(t):
    # Exact contiguous spans; avoid fabricating a quote. Entire review is fallback when no split.
    s=[x.strip() for x in re.split(r'[.!?;\n]+|(?=하지만|다만|그러나|그런데|근데|반면)',t) if x.strip()]
    return [x for x in s if len(x)>=3] or [t]
def evidence_gate(proba,pred,rows,predict,thr=.5):
    clauses=[segments(r['t']) for r in rows];flat=[s for ss in clauses for s in ss]
    vals=predict(flat);assert vals.shape==(len(flat),6);guard=np.zeros_like(pred);j=0;stats=collections.Counter()
    for i,ss in enumerate(clauses):
        for k in np.flatnonzero(pred[i]):
            cand=int(np.argmax(vals[j:j+len(ss),k]));span=ss[cand]
            assert span in rows[i]['t'];stats['exact_spans']+=1
            if vals[j+cand,k]>=thr:guard[i,k]=1;stats['retained']+=1
            else:stats['deferred_aspects']+=1
        j+=len(ss)
    return guard,dict(stats,**{'deferred_reviews':int((pred.any(1)&~guard.any(1)).sum()),'no_aspect_predicted':int((~pred.any(1)).sum()),'note':'Exact substring and local confidence, NOT semantic proof. Deferred differs from predicted no aspect.'})
def thresholds(v,y):
    # Weak dev only; no test tuning; fixed .5 is primary, this is diagnostic weak-label calibration.
    result=[]
    for k in range(6):
        opts=[]
        for t in [.30,.40,.50,.60,.70,.80]:
            p=v[:,k]>=t;g=y[:,k].astype(bool);tp=(p&g).sum();opts.append((2*tp/max(1,p.sum()+g.sum()),-abs(t-.5),t))
        result.append(max(opts)[2])
    return np.array(result)
def safety(idle=False):
    import subprocess
    a,b,c=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(','))
    if a>14500 or c>82 or idle and (a>1800 or b>7):raise RuntimeError(f'GPU guard {a}/{b}/{c}')
    return [a,b,c]
class LoRA(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base;w=base.weight
        self.A=nn.Parameter(torch.empty(R,w.shape[1],device=w.device,dtype=torch.float32));self.B=nn.Parameter(torch.zeros(w.shape[0],R,device=w.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5));self.drop=nn.Dropout(.05)
    def forward(self,x):return self.base(x)+F.linear(F.linear(self.drop(x),self.A.to(x.dtype)),self.B.to(x.dtype))*(ALPHA/R)
def inject(m):
    names=[]
    for k,v in list(m.named_modules()):
        if k.split('.')[-1] in ('q_proj','v_proj','o_proj') and isinstance(v,nn.Linear):
            a,b=k.rsplit('.',1);setattr(m.get_submodule(a),b,LoRA(v));names.append(k)
    assert len(names)==72
    return names
def basehash(m):
    h=hashlib.sha256();n=0
    for k,p in m.named_parameters():
        if not p.requires_grad:
            h.update(k.replace('.base.','.').encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes());n+=p.numel()
    return h.hexdigest(),n
def run_gpu(kind,tr,yt,dv,yd,te,Y,gold):
    safety(True);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.cuda.manual_seed_all(SEED);torch.backends.cuda.matmul.allow_tf32=False
    t=AutoTokenizer.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False);t.padding_side='right'
    m=AutoModel.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16).to('cuda');m.config.use_cache=False
    for p in m.parameters():p.requires_grad_(False)
    # Head identical seed/init; same data/order, loss, epoch count, threshold.
    torch.manual_seed(SEED+1);head=nn.Linear(m.config.hidden_size,6).cuda()
    names=inject(m) if kind=='lora' else []
    h0=basehash(m)
    pars=list(head.parameters())+[p for p in m.parameters() if p.requires_grad]
    assert all(p.dtype==torch.float32 for p in pars)
    def enc(text):
        return t(text,return_tensors='pt',padding=True,truncation=True,max_length=MAX,add_special_tokens=True).to('cuda')
    def forward(text):
        b=enc(text);last=b['attention_mask'].sum(1)-1
        h=m(**b,use_cache=False).last_hidden_state[torch.arange(len(text),device='cuda'),last].float()
        return head(h)
    def pred(text):
        m.eval();head.eval();out=[]
        with torch.inference_mode():
            for i in range(0,len(text),16):out.extend(forward(text[i:i+16]).sigmoid().cpu().numpy())
        torch.cuda.synchronize();return np.array(out)
    opt=torch.optim.AdamW(pars,lr=1e-3 if kind=='frozen' else 2e-4,weight_decay=.01)
    # Fixed predefined learning rates per method; not a strictly isolated LoRA-only causal comparison.
    # Per-label positive weights computed on training labels only, capped to limit noisy rare classes.
    w=torch.tensor(np.clip((len(yt)-yt.sum(0))/np.maximum(1,yt.sum(0)),1,8),dtype=torch.float32,device='cuda')
    rng=np.random.default_rng(SEED);loss=[];board=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats();steps=0
    for ep in range(2):
        m.train(kind=='lora');head.train()
        for j,idx in enumerate(np.array_split(rng.permutation(len(tr)),math.ceil(len(tr)/8))):
            opt.zero_grad(set_to_none=True);z=forward([tr[int(k)]['t'] for k in idx]);y=torch.as_tensor(yt[idx],device='cuda',dtype=torch.float32)
            ll=F.binary_cross_entropy_with_logits(z,y,pos_weight=w);assert torch.isfinite(ll);ll.backward();torch.nn.utils.clip_grad_norm_(pars,1.);opt.step();loss.append(float(ll.detach()));steps+=1
            if steps%25==0:
                board.append(safety());print(kind,'step',steps,'loss',round(float(np.mean(loss[-25:])),4),flush=True)
    torch.cuda.synchronize();train_time=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/2**20
    h1=basehash(m);assert h0==h1
    local={f'head.{k}':v.detach().cpu().contiguous() for k,v in head.state_dict().items()}
    local.update({f'base.{k}':v.detach().cpu().contiguous() for k,v in m.named_parameters() if v.requires_grad})
    save_file(local,P/(kind+'-adapter-local.safetensors'))
    # Verify stored parameters exactly match, then same logits after reloading the small head/adapter.
    before=pred([r['t'] for r in te[:8]]);sd=load_file(P/(kind+'-adapter-local.safetensors'))
    assert set(sd)==set(local) and all(torch.equal(sd[k],v) for k,v in local.items())
    head.load_state_dict({k[5:]:v for k,v in sd.items() if k.startswith('head.')});m.load_state_dict({k[5:]:v for k,v in sd.items() if k.startswith('base.')},strict=False)
    assert np.array_equal(before,pred([r['t'] for r in te[:8]]))
    d=pred([r['t'] for r in dv]);ts=time.perf_counter();p=pred([r['t'] for r in te]);sec=time.perf_counter()-ts
    raw=(p>=.5).astype(np.int8);th=thresholds(d,yd);cal=(p>=th).astype(np.int8)
    gp,es=evidence_gate(p,raw,te,pred)
    result={'fixed':scores(raw,Y,te,gold,{}),'weak_dev_calibrated':scores(cal,Y,te,gold,{'thresholds':th.tolist()}),'guarded':scores(gp,Y,te,gold,{'evidence':es}),'weak_dev_fixed':metrics(yd,(d>=.5).astype(np.int8)),'n_train':len(tr),'trainable':sum(x.numel() for x in pars),'base_parameters':h0[1],'base_hash_before':h0[0],'base_hash_after':h1[0],'lora_modules':len(names),'time_train_s':train_time,'time_test_s':sec,'peak_allocated_mib':peak,'steps':steps,'loss_first25':float(np.mean(loss[:25])),'loss_last25':float(np.mean(loss[-25:])),'board_samples':board,'local_adapter_bytes':(P/(kind+'-adapter-local.safetensors')).stat().st_size,'reload_exact':True}
    write(P/(kind+'-aggregate.json'),result)
    del m,head,opt,pars;torch.cuda.empty_cache()
    return result
def main():
    tr0,dv0,te0=load();te=sample(te0);actual=hashlib.sha256(json.dumps([(x['t'],x['game'],x['up'],x['stratum']) for x in te],ensure_ascii=False).encode()).hexdigest()
    g=json.loads((P/'gold-local.json').read_text(encoding='utf-8-sig'));assert actual==g['sample_digest'];gold=g['labels'];assert len(gold)==len(te)==76
    Y=np.array([[int(k in a) for k in range(6)] for a in gold],dtype=np.int8)
    assert all(len(a)==len(set(a)) and all(0<=k<=6 for k in a) for a in gold)
    tr,yt,poolsT=select(tr0,850,SEED);dv,yd,poolsD=select(dv0,250,SEED+1)
    assert all(yt.sum(0)>0) and all(yd.sum(0)>0)
    print('fixed training/dev',len(tr),len(dv),'train labels',yt.sum(0).tolist(),'test n',len(te),flush=True)
    manifests={f:digest(ROOT/f) for f in FILES}
    verified=json.loads((ASSETS/'model-verified.json').read_text(encoding='utf8'));assert all(digest(ASSETS/'model'/r['file'])==r['sha256'] for r in verified)
    audit={'source_before':manifests,'cohorts':[[len(s),len({r['game'] for r in s})] for s in (tr0,dv0,te0)],'sample_n':len(te),'sample_hash':actual,'label_hash':digest(P/'gold-local.json'),'train_n':len(tr),'dev_n':len(dv),'train_weak_pool':[int(x) for x in poolsT],'dev_weak_pool':[int(x) for x in poolsD],'weak_train_support':yt.sum(0).tolist(),'weak_dev_support':yd.sum(0).tolist(),'test_gold_support':Y.sum(0).tolist(),'test_strata':dict(collections.Counter(r['stratum'] for r in te)), 'test_gold_other':sum(6 in a for a in gold),'non_overlap':True,'annotator':g['annotator']}
    write(P/'audit.json',audit)
    r=matrix(te);rule_result=scores(r,Y,te,gold,{})
    # Compare all weak-supervised methods on same training rows and review normalization.
    start=time.perf_counter()
    with threadpool_limits(limits=4):
        vect=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,sublinear_tf=True,max_features=100000)
        X=vect.fit_transform([a['t'] for a in tr]);models=[LogisticRegression(solver='liblinear',class_weight='balanced',max_iter=500,random_state=SEED).fit(X,yt[:,k]) for k in range(6)]
        def lr_predict(t): return np.stack([m.predict_proba(vect.transform(t))[:,1] for m in models],axis=1)
        trainsec=time.perf_counter()-start;d=lr_predict([a['t'] for a in dv]);s=time.perf_counter();p=lr_predict([a['t'] for a in te]);sec=time.perf_counter()-s
        rp=(p>=.5).astype(np.int8);th=thresholds(d,yd);guard,ev=evidence_gate(p,rp,te,lr_predict)
    lr={'fixed':scores(rp,Y,te,gold,{}),'weak_dev_calibrated':scores((p>=th).astype(np.int8),Y,te,gold,{'thresholds':th.tolist()}),'guarded':scores(guard,Y,te,gold,{'evidence':ev}),'weak_dev_fixed':metrics(yd,(d>=.5).astype(np.int8)),'time_train_s':trainsec,'time_test_s':sec}
    write(P/'cpu-aggregate.json',{'rule':rule_result,'lr':lr})
    print('CPU complete',rule_result['all']['micro_f1'],lr['fixed']['all']['micro_f1'],flush=True)
    for kind in ['frozen','lora']:
        print('start',kind,flush=True);z=run_gpu(kind,tr,yt,dv,yd,te,Y,gold);print('done',kind,z['fixed']['all']['micro_f1'],flush=True)
    audit['source_after']={f:digest(ROOT/f) for f in FILES};assert audit['source_before']==audit['source_after'];write(P/'audit.json',audit)
    print('ALL COMPLETE',flush=True)
if __name__=='__main__':main()
