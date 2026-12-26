"""Independent aggregate validation; no per-review predictions/text exported."""
import json,hashlib,math,sys,ast
from pathlib import Path
P=Path(__file__).resolve().parent
def read(f):return json.loads((P/f).read_text(encoding='utf-8-sig'))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_set(s,a):
    g=s['all'];assert g['n']==76 and s['random']['n']==40 and s['enriched']['n']==36
    for key in ('tp','fp','fn','support','predicted'):
        assert g[key]==[x+y for x,y in zip(s['random'][key],s['enriched'][key])]
    assert g['support']==a['test_gold_support']
    for v in (g,s['random'],s['enriched']):
        t,f,n=v['tp'],v['fp'],v['fn'];assert v['support']==[x+y for x,y in zip(t,n)] and v['predicted']==[x+y for x,y in zip(t,f)]
        assert math.isclose(v['micro_f1'],2*sum(t)/max(1,2*sum(t)+sum(f)+sum(n)),abs_tol=1e-12)
        assert all(math.isclose(z,2*x/max(1,2*x+y+w),abs_tol=1e-12) for z,x,y,w in zip(v['f1'],t,f,n))
        assert sum(v['recommendation_vs_actionable_gold'].values())==v['n']
        assert isinstance(v['exact'],float) and 0<=v['exact']<=1
def main():
    a=read('audit.json');assert a['source_before']==a['source_after'];root=Path(__import__('os').environ['STEAM_REVIEW_ROOT']);assert all(digest(root/f)==h for f,h in a['source_before'].items())
    assert digest(P/'gold-local.json')==a['label_hash'];g=read('gold-local.json')['labels'];assert len(g)==a['sample_n']==76
    assert [sum(i in x for x in g) for i in range(6)]==a['test_gold_support'] and a['non_overlap']
    c=read('cpu-aggregate.json');f=read('frozen-aggregate.json');l=read('lora-aggregate.json');gem=read('gemma-aggregate.json')
    cases=[c['rule']]+[m[k] for m in (c['lr'],f,l) for k in ('fixed','weak_dev_calibrated','guarded')]+[gem['raw'],gem['guarded']]
    for m in cases:check_set(m,a)
    for m,n in ((f,'frozen'),(l,'lora')):
        assert m['base_hash_before']==m['base_hash_after'] and m['reload_exact']
        assert (P/(n+'-adapter-local.safetensors')).stat().st_size==m['local_adapter_bytes']
        assert m['n_train']==a['train_n'] and m['steps']==426
    assert l['base_parameters']==f['base_parameters']==494032768 and l['trainable']==f['trainable']+884736 and l['lora_modules']==72
    s=gem['schema'];assert gem['n']==76 and gem['cache_zero'] and gem['valid']+s.get('format_or_length',0)==76
    assert s.get('issues',0)==s.get('exact_spans',0)+s.get('rejected',0)
    assert sum(gem['raw']['all']['predicted'])==s.get('issues',0) and sum(gem['guarded']['all']['predicted'])==s.get('exact_spans',0)
    # Exact match arithmetic and source integrity; not a human semantic-evidence audit.
    for name in ['data.py','experiment.py','resume_lora.py','gemma_zero_shot.py','analyze_review.py','validate.py']:ast.parse((P/name).read_text(encoding='utf-8-sig'))
    result={'status':'PASS','aggregate_conditions':len(cases),'strata_per_condition':3,'aspect_labels':6,'source_hashes_unchanged':3,'exact_reload_models':2,'gold_label_hash_verified':True,'gemma_exact_copy_reconciled':True,'limit':'Aggregate arithmetic and provenance, not re-inference nor independent human annotation.'}
    (P/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
