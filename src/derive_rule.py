"""Derive the zero-run rule parameters from the competition TRAIN labels only (coordinate search).
Objective: maximise correctly flagged anomalies with zero false positives (TP - 100*FP).
Result: L=48, A=3000, B=7500 are the only maximisers on the grids.  J (250..1000) and D (8150..8783) cannot be
identified from TRAIN (same score), so configs/rule_params.json keeps the public method's J=500, D=8283
(the tie-break below prints J=250, D=8783; the two choices differ on 8 test chilled-water series)."""
import sys, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv=[sys.argv[0]]
import numpy as np
from rule_check import evaluate
def score(p):
    o,_=evaluate(p); return o['all']['tp']-100*o['all']['fp'], o['all']['tp'], o['all']['fp']
p=dict(L=24,A=1500,B=8000,J=0,D=8783)          # uninformed start
grids=dict(L=list(range(6,121,1)),A=list(range(0,5001,50)),B=list(range(5000,8784,50)),J=list(range(0,2001,50)),D=list(range(6800,8784,50))+[8783])
for it in range(3):
    for k in ['L','A','B','J','D']:
        res=[(score({**p,k:v}),v) for v in grids[k]]
        best=max(r[0][0] for r in res); plateau=[v for r,v in res if r[0]==best]
        # tie-break: most conservative end of the plateau (fewest flagged rows on unseen data)
        p[k]={'L':max,'A':min,'B':max,'J':min,'D':max}[k](plateau)
        print(it,k,'plateau',plateau[0],'..',plateau[-1],'->',p[k],'score',best,flush=True)
print('FINAL',p,score(p)); json.dump(p,open(os.path.join(os.environ.get("CACHE_DIR", "cache"), "rule_params_train.json"),'w'))
