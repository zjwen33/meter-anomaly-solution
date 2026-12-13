"""Build a submission from training-data-derived components only.
Usage: make_final.py OUT.csv --blend run1:w1,run2:w2 [--logit] [--thr X] [--contam]
  blend -> median smoothing over constant runs (rl>=24; first row of non-zero runs keeps its raw probability)
  -> electricity zero = 1 -> zero-run rule (params searched on train) = 1 -> chilled-water winter pair (zf<=0.95) = 0
  -> extreme readings (>10x train max per-sqft of the meter type) = 1
  --contam: exempt long zero runs whose same-site non-rule label rate <=0.05 but rule-inclusive rate in [0.1,0.3), series zf<=0.95 -> 0"""
import sys, json, os, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
out=sys.argv[1]; args=sys.argv[2:]
spec=[(a.split(':')[0],float(a.split(':')[1])) for a in args[args.index('--blend')+1].split(',')]
logit='--logit' in args; contam='--contam' in args
rows,ser,names=load_meta(); ntr=int(rows['n_tr_rows']); s=rows['s']; h=rows['h']; y=rows['y'][:ntr]==1
V=np.load(f'{C}/grid.npz')['V']; G=np.load(f'{C}/rule_grid.npy')==1; W=np.load(f'{C}/winter_grid.npy')
rid=np.load(f'{C}/rid_grid.npy')[s,h]
Fm=np.load(f'{C}/feat.npy',mmap_mode='r'); rl=np.asarray(Fm[:,names.index('rl')]); pos=np.asarray(Fm[:,names.index('pos')]); iz=np.asarray(Fm[:,names.index('is_zero')]); mt=np.asarray(Fm[:,names.index('meter')])
def lg(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
ws=sum(w for _,w in spec); acc=0
for r,w in spec:
    p=np.r_[np.load(f'{C}/runs/{r}/oof.npy'),np.load(f'{C}/runs/{r}/test_pred.npy')].astype(np.float64)
    acc=acc+(lg(p) if logit else p)*w/ws
p=1/(1+np.exp(-acc)) if logit else acc
med=pd.Series(p).groupby(rid).transform('median').values
q=np.where(rl>=24,med,p); first=(pos==0)&(iz==0)&(rl>=24); q[first]=p[first]; q[(mt==0)&(iz==1)]=1.0
g=G[s,h]; w_=W[s,h]
# extreme readings
E=np.zeros(V.shape,bool)
for m in range(4):
    tr=ser[(ser.meter==m)&(ser.src==0)]; mx=max(np.nanmax(V[int(a)])/sq for a,sq in zip(tr.s,tr.square_feet))
    for _,r in ser[ser.meter==m].iterrows():
        vv=V[int(r.s)]; E[int(r.s)]=np.isfinite(vv)&(vv/r.square_feet>10*mx)
e=E[s,h]
cm=np.zeros(len(s),bool)
if '--shortzero' in args:   # short zero runs whose only same-site support is rule labels -> 0
    _c=np.load(f'{C}/contam_level.npy'); _r=np.load(f'{C}/resid_level.npy'); _z=np.load(f'{C}/zrl_rows.npy')
    cm|=(V[s,h]==0)&~G[s,h]&~W[s,h]&(_z<48)&(_r<=0.05)&(_c>=0.05)
if contam:
    full=np.nan_to_num(np.load(f'{C}/evt_full_rm.npy')[s,h]); rr=np.nan_to_num(np.load(f'{C}/evt_rm.npy')[s,h])
    zrl=np.load(f'{C}/zrl_rows.npy'); zf=np.array([np.mean(V[i][np.isfinite(V[i])]==0) if np.isfinite(V[i]).any() else 0 for i in range(V.shape[0])])
    cm|=(V[s,h]==0)&~g&~w_&(zrl>=48)&(rr<=0.05)&(full>=0.1)&(full<0.3)&(zf[s]<=0.95)
# threshold on OOF
qq=q[:ntr].copy(); qq[g[:ntr]]=2; qq[w_[:ntr]|cm[:ntr]]=-1
if '--thr' in args: thr=float(args[args.index('--thr')+1])
else:
    o=np.argsort(-qq,kind='stable'); tp=np.cumsum(y[o]); k=np.arange(1,ntr+1); f=2*tp/(k+y.sum())
    valid=np.r_[qq[o][1:]!=qq[o][:-1],True]; f=np.where(valid,f,-1); thr=qq[o][int(f.argmax())]
pr=qq>=thr; oof_f1=2*(pr&y).sum()/(pr.sum()+y.sum())
pt=((q[ntr:]>=thr)|g[ntr:]|e[ntr:])&~w_[ntr:]&~cm[ntr:]
print(f'blend {spec} logit={logit} contam={contam} shortzero={'--shortzero' in args} thr={thr:.4f} OOF F1={oof_f1:.5f} | test positives {int(pt.sum())} (rule {int(g[ntr:].sum())}, extreme {int((e[ntr:]&~g[ntr:]).sum())}, winter-off {int(w_[ntr:].sum())}, contam-off {int(cm[ntr:].sum())})')
rid_te=rows['rid'][ntr:]
sub=pd.DataFrame({'row_id':rid_te,'anomaly':pt.astype(int)}).sort_values('row_id').reset_index(drop=True)
DATA_DIR=os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset'))
ref=pd.read_csv(os.path.join(DATA_DIR,'sample_submission.csv'))   # only used for the row order / row set check
assert len(sub)==len(ref)==3999646 and sub.row_id.is_unique and set(sub.row_id)==set(ref.row_id) and sub.anomaly.isin([0,1]).all()
sub=sub.set_index('row_id').loc[ref.row_id.values].reset_index()
if out!='-':
    sub.to_csv(out,index=False)
    # post-processed probability per row (submission order), kept only to explain rows that differ in a re-run
    np.save(out.replace('.csv','_score.npy'),pd.Series(q[ntr:],index=rid_te).loc[ref.row_id.values].values)
    with zipfile.ZipFile(out.replace('.csv','.zip'),'w',zipfile.ZIP_DEFLATED) as zf_: zf_.write(out,arcname=os.path.basename(out))
    print('wrote',out)
