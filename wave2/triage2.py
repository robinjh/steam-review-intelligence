"""Local review triage. High priority is not confirmed truth; all candidates require human review."""
import sys,json,argparse
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from fusion_wave2 import fuse,read
from analyze_review import load_cpu
from data import clean,ASPECTS,digest
from experiment import segments,rule
import numpy as np
def route(text,p,rr,ss,cp,cal):
    p=np.asarray(p);rr=np.asarray(rr);ss=list(ss);cp=np.asarray(cp)
    assert p.shape==(6,) and rr.shape==(6,) and cp.shape==(len(ss),6) and len(ss)>0
    assert all(x in text for x in ss)
    s=fuse(p,rr,cal['beta']);high=s>=cal['t_fusion'];broad=(p>=.5)|(rr==1)
    out=[]
    for k in range(6):
        if not (high[k] or broad[k]):continue
        matching=[i for i,x in enumerate(ss) if rule(x)[k]]
        ix=matching[0] if matching else int(np.argmax(cp[:,k]));span=ss[ix];assert span in text
        out.append({'aspect':ASPECTS[k],'tier':'priority_review' if high[k] else 'additional_review','rule_match':bool(rr[k]),'uncalibrated_score':round(float(s[k]),4),'verbatim_excerpt':span,'source_check':'exact_substring_only','requires_semantic_review':True})
    return {'status':'review_candidates' if out else 'no_candidate_not_proven_absent','findings':out,'warning':'Priority and verbatim match are not semantic truth. No-candidate is not proof of absence. Scores are not calibrated probabilities.'}
def analyze(text,predict,cal):
    t=clean(text)
    if not t or len(t)>200:raise ValueError('Use a nonempty excerpt of <=200 characters; pilot natural-data evaluation used 20-200.')
    ss=segments(t);pr=predict([t]+ss);return route(t,pr[0],rule(t),ss,pr[1:],cal)
def main():
    a=argparse.ArgumentParser();a.add_argument('--demo',action='store_true');args=a.parse_args()
    c=read(P/'locked-policy.json');assert digest(P.parent/'lora-adapter-local.safetensors')==c['adapter_sha']
    pred=load_cpu()
    if args.demo:
        texts=['최적화가 너무 안 돼서 프레임이 계속 떨어진다.','최적화가 잘 되고 프레임도 안정적이라 좋다.','재밌는데 매칭이 너무 오래 걸려요.','그냥 취향에 잘 안 맞네요.']
        rs=[analyze(t,pred,c) for t in texts]
        assert all(f['verbatim_excerpt'] in clean(t) for t,r in zip(texts,rs) for f in r['findings'])
        # Synthetic-only output; no actual source review or user text saved.
        (P/'synthetic-triage-demo.json').write_text(json.dumps({'examples':rs},ensure_ascii=False,indent=2),encoding='utf8')
        print('Synthetic CLI 4/4 exact provenance checks PASS')
    else:
        print(json.dumps(analyze(sys.stdin.read(),pred,c),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
