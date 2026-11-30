"""Learn a regularized pairwise SQL ranker exclusively from official training examples."""
from pathlib import Path
import json
import math
import sys
import submission as agent

data=Path(sys.argv[1])
rows=[json.loads(x) for x in (data/'train_memory.jsonl').read_text().splitlines()]
pairs=[]
for row in rows:
    q=row['question']
    gold=agent.query_tree(row['gold_sql'])
    draft=agent.query_tree(row['issue_sql'])
    if gold is None or draft is None:
        continue
    target=agent.signals(gold,q)
    observed=agent.signals(draft,q)
    delta={k:v-observed.get(k,0) for k,v in target.items()}
    if any(delta.values()):
        pairs.append(delta)
weights={k:0.0 for k in pairs[0]}
for epoch in range(200):
    grad={k:0.0 for k in weights}
    for delta in pairs:
        margin=sum(v*weights[k] for k,v in delta.items())
        err=1/(1+math.exp(max(-40,min(40,margin))))
        for k,v in delta.items():
            grad[k]+=v*err
    for k in weights:
        weights[k]+=0.001*(grad[k]-12*weights[k])
Path(sys.argv[2]).write_text(json.dumps(weights,indent=2,sort_keys=True)+'\n')
