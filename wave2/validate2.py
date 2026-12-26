"""Independent aggregate & protocol audit, no actual review text in outputs."""
import json,hashlib,math,csv,sys
from pathlib import Path
P=Path(__file__).resolve().parent
def read(f):return json.loads((P/f).read_text(encoding='utf-8-sig'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(v):
    c=v['per_aspect'];assert len(c)==6
    assert all(sum(x)==v['n'] and x[0]+x[2]==s for x,s in zip(c,v['support']))
    t,f,n,tn=map(sum,zip(*c));assert (t,f,n,tn)==tuple(v[k] for k in ['tp','fp','fn','tn']) and v['cells']==6*v['n']
    assert math.isclose(v['f1'],2*t/max(1,2*t+f+n),abs_tol=1e-12)
    assert math.isclose(v['f05'],1.25*t/max(1,1.25*t+.25*n+f),abs_tol=1e-12)
    assert math.isclose(v['precision'],t/max(1,t+f),abs_tol=1e-12) and math.isclose(v['recall'],t/max(1,t+n),abs_tol=1e-12)
    for k in ['tp','fp','fn','tn','n']:assert v[k]==v['recommended'][k]+v['not_recommended'][k]
def main():
    a=read('aggregate.json');p=read('locked-policy.json');g=read('gold2-local.json');old=read('../audit.json')
    assert sha(P/'locked-policy.json')==a['locked_policy_sha'] and sha(P/'gold2-local.json')==p['test_labels_sha']
    assert sha(P.parent/'gold-local.json')==p['calibration_labels_sha'] and p['calibration_digest']==old['sample_hash']
    assert len(g['labels'])==a['n']==78 and g['sample_digest']==a['sample_digest']==p['test_digest']!=p['calibration_digest']
    assert [sum(j in q for q in g['labels']) for j in range(6)]==a['new_gold_support']
    assert a['source_hash']==p['source_hash']==old['source_after']
    root=Path(__import__('os').environ['STEAM_REVIEW_ROOT']);assert all(sha(root/f)==d for f,d in a['source_hash'].items())
    assert a['adapter_sha']==p['adapter_sha']==sha(P.parent/'lora-adapter-local.safetensors')
    assert sum(a['vote_counts'].values())==78 and max(a['vote_counts'].values())<=40 and a['games']==20
    for phase in ('calibration','fresh','synthetic'):
        for m,v in a[phase].items():check(v)
    for v in a['fresh'].values():assert v['support']==a['new_gold_support']
    s=a['selective'];assert s['decided']+s['abstained']==s['n_cells']==6*78 and s['tp']+s['fp']+s['tn']+s['fn']==s['decided']
    assert s['all_absent']+s['unresolved_zero']+s['fully_resolved_positive']+s['partially_resolved_positive']==78
    assert a['bootstrap']['games']==20 and a['bootstrap']['replicates']==5000
    key=read('human-pilot-key-local.json');assert 10<=len(key['indices'])==a['human_pilot_rows']<=12 and len(set(key['indices']))==len(key['indices'])
    with (P/'human-pilot-private.csv').open(encoding='utf-8-sig',newline='') as f:
        rs=list(csv.DictReader(f));assert len(rs)==len(key['indices']) and list(rs[0])==['row_id','review_text','aspects','minimal_exact_quotes','none_or_ambiguous','note']
        assert all(r['review_text'] and not r['aspects'] and not r['minimal_exact_quotes'] for r in rs)
    ev=read('evidence-key-local.json');assert len(ev)==a['evidence']['audit_sample'] and len({(r['i'],r['k']) for r in ev})==len(ev)
    e=read('evidence-judgment-local.json');assert len(e['judgments'])==len(ev);assert all(x in ['supports','does_not_support','ambiguous'] for x in e['judgments'])
    table={}
    for label in ['all','rule','fusion']:
        idx=[i for i,r in enumerate(ev) if label=='all' or r[label]]
        table[label]={'n':len(idx),**{v:sum(e['judgments'][i]==v for i in idx) for v in ['supports','does_not_support','ambiguous']}}
    # No per-review data or raw evidence in exported summary.
    out={'status':'PASS','aggregate_conditions':sum(len(a[k]) for k in ('calibration','fresh','synthetic')),'original_sources_unchanged':3,'adapter_unchanged':True,'test_n':len(g['labels']),'gold_support':a['new_gold_support'],'evidence_audit':table,'evidence_limit':'Same GPT annotator, blinded to method; selected candidate spans, not human truth or independent annotator; method subsets overlap. Verbatim is separate from semantic support.','human_pilot':'Prepared private blank 12-row worksheet. No human judgments performed.'}
    (P/'validation.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(out)
if __name__=='__main__':main()
