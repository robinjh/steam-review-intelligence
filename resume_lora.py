from experiment import *
def main():
    audit=json.loads((P/'audit.json').read_text(encoding='utf8'));assert all(digest(ROOT/f)==h for f,h in audit['source_before'].items())
    assert not (P/'lora-aggregate.json').exists() and not (P/'lora-adapter-local.safetensors').exists()
    assert digest(P/'gold-local.json')==audit['label_hash']
    tr0,dv0,te0=load();te=sample(te0);assert hashlib.sha256(json.dumps([(x['t'],x['game'],x['up'],x['stratum']) for x in te],ensure_ascii=False).encode()).hexdigest()==audit['sample_hash']
    g=json.loads((P/'gold-local.json').read_text(encoding='utf-8-sig'));gold=g['labels'];Y=np.array([[int(k in a) for k in range(6)] for a in gold],dtype=np.int8)
    tr,yt,_=select(tr0,850,SEED);dv,yd,_=select(dv0,250,SEED+1)
    assert len(tr)==audit['train_n'] and len(dv)==audit['dev_n'] and yt.sum(0).tolist()==audit['weak_train_support'] and yd.sum(0).tolist()==audit['weak_dev_support']
    result=run_gpu('lora',tr,yt,dv,yd,te,Y,gold)
    audit['source_after']={f:digest(ROOT/f) for f in FILES};assert audit['source_before']==audit['source_after'];write(P/'audit.json',audit)
    print('LORA COMPLETE',result['fixed']['all']['micro_f1'],flush=True)
if __name__=='__main__':main()
