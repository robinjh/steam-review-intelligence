import json,math
from pathlib import Path
p=Path(__file__).resolve().parent
a=json.loads((p/'wave2'/'aggregate.json').read_text(encoding='utf-8'))
for phase in ('calibration','fresh','synthetic'):
    for name,v in a[phase].items():
        t,f,n,tn=map(sum,zip(*v['per_aspect']))
        assert (t,f,n,tn)==(v['tp'],v['fp'],v['fn'],v['tn'])
        assert t+f+n+tn==v['n']*6
        assert math.isclose(v['f1'],2*t/max(1,2*t+f+n))
        assert math.isclose(v['precision'],t/max(1,t+f))
        assert math.isclose(v['recall'],t/max(1,t+n))
print('PASS 18 aggregate conditions; independent human labels not supplied')
