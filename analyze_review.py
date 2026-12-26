"""One-review local triage CLI. Never sends text over network, never executes review instructions."""
import sys,json, argparse
from experiment import *
LABELS=['performance','stability','network','gameplay','money','content_ux']
def compose(text,doc,clauses,cp):
    assert all(s in text for s in clauses)
    rr=rule(text);out=[]
    for j,label in enumerate(LABELS):
        # Fixed evidence policy: route agreement and disagreement to separate buckets.
        selected=[s for s in clauses if rule(s)[j]]
        ix=int(cp[:,j].argmax());candidate=clauses[ix]
        if rr[j] and doc[j]>=.5:
            src=selected[0] if selected else candidate;state='agreement_candidate'
        elif rr[j]:
            src=selected[0] if selected else text;state='rule_only_review'
        elif doc[j]>=.5 and cp[ix,j]>=.5:
            src=candidate;state='model_only_review'
        elif doc[j]>=.5:
            src=None;state='deferred_no_clause'
        else:continue
        assert src is None or src in text
        out.append({'aspect':label,'status':state,'score_uncalibrated':round(float(doc[j]),4),'source_excerpt':src})
    return {'status':'triage_candidates' if out else 'no_supported_candidate','findings':out,'warning':'Agreement and verbatim copy do not prove semantic correctness. No-candidate is not a proven absence of complaints. Human review before decisions.'}
def load_cpu():
    torch.set_num_threads(4)
    t=AutoTokenizer.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False);t.padding_side='right'
    m=AutoModel.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16);m.config.use_cache=False
    for v in m.parameters():v.requires_grad_(False)
    inject(m);head=nn.Linear(m.config.hidden_size,6)
    sd=load_file(P/'lora-adapter-local.safetensors')
    head.load_state_dict({k[5:]:v for k,v in sd.items() if k.startswith('head.')});assert set(k[5:] for k in sd if k.startswith('base.'))=={k for k,v in m.named_parameters() if v.requires_grad}
    m.load_state_dict({k[5:]:v for k,v in sd.items() if k.startswith('base.')},strict=False);m.eval();head.eval()
    @torch.inference_mode()
    def pred(text):
        b=t(text,return_tensors='pt',padding=True,truncation=True,max_length=MAX);last=b['attention_mask'].sum(1)-1
        h=m(**b,use_cache=False).last_hidden_state[torch.arange(len(text)),last].float()
        return head(h).sigmoid().cpu().numpy()
    return pred
def analyze(text,pred):
    text=clean(text)
    if not text or len(text)>200:raise ValueError('Pilot validated only 20-200 character reviews. Provide a short excerpt (<=200 chars).')
    cl=segments(text);p=pred([text]+cl)
    return compose(text,p[0],cl,p[1:])
def main():
    a=argparse.ArgumentParser();a.add_argument('--demo',action='store_true');args=a.parse_args();p=load_cpu()
    if args.demo:
        fixture=['프레임 드랍이 너무 심함. 그래도 스토리는 재미있어요.','서버가 안정적이고 버그도 없어서 재미있다.','업데이트 후 저장 파일이 초기화되어 진행할 수 없다.','재미있지만 가격이 비싸고 콘텐츠가 너무 적다.','그냥 별로다.']
        results=[analyze(x,p) for x in fixture]
        assert all(z['source_excerpt'] is None or z['source_excerpt'] in clean(x) for x,r in zip(fixture,results) for z in r['findings'])
        assert len(results)==len(fixture)
        print(json.dumps({'synthetic_demo':results},ensure_ascii=False,indent=2))
    else:
        text=sys.stdin.read();print(json.dumps(analyze(text,p),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
