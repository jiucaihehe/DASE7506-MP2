"""Fit Bernoulli SQL-shape predictors, using only official training memory."""
import collections
import importlib.util
import json
import math
import sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('agent',Path(__file__).with_name('submission.py'))
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)
rows=[json.loads(row) for row in Path(sys.argv[1]).read_text().splitlines()]
samples=[]
for r in rows:
    ast=agent.query_tree(r['gold_sql'])
    if ast is not None:
        samples.append((agent.features(r['question']),agent.shape(ast)))
counts=collections.Counter(f for fs,_ in samples for f in fs)
terms=sorted(f for f in counts if counts[f]>=3)
weights={}
for name in samples[0][1]:
    w={k:0.0 for k in terms}
    bias=0.0
    for epoch in range(40):
        gradient=collections.Counter()
        db=0
        for fs,target in samples:
            z=bias+sum(w.get(f,0) for f in fs)
            err=target[name]-1/(1+math.exp(-max(-30,min(z,30))))
            db+=err
            for f in fs:
                if f in w:
                    gradient[f]+=err
        step=0.035
        bias+=0.008*db
        for f in terms:
            w[f]+=step*(gradient[f]-2*w[f])/(1+counts[f]**0.5)
    weights[name]={k:round(v,5) for k,v in w.items() if abs(v)>0.035}
    weights[name]['__bias__']=round(bias,5)
Path(sys.argv[2]).write_text(json.dumps(weights,sort_keys=True,separators=(',',':'))+'\n')
