import numpy as np, pandas as pd, pickle, time, wsn_experiments as W
from pathlib import Path
X,y,_,_=W.load_wsnds('WSN-DS.csv'); Xa=np.asarray(X,float)
params=W.load_params(Path('results')); cfg=params['HCSE']
tr,te=W.outer_splits(y,True)[0]
m=W.HCSE(params=params,random_state=W.SEED,**cfg).fit(Xa[tr],y[tr])
rows=[]
for r in [0.999,0.995,0.99]:
    mm=m if r==cfg['target_recall'] else m.derive(Xa[tr],y[tr],target_recall=r)
    P=mm.predict_proba(Xa[te]); pred=mm.classes_[P.argmax(1)]; e=W.evaluate(y[te],pred,P)
    flag=mm.tier1_flag(Xa[te]); att=y[te]!=W.NORMAL
    lat=[]
    for i in te[:1000]:
        t0=time.perf_counter(); mm.tier1_.predict(Xa[i:i+1]); lat.append(time.perf_counter()-t0)
    rows.append({'target_recall':r,'macro_f1':e['macro_f1'],'accuracy':e['accuracy'],'false_alarm_rate':e['false_alarm_rate'],
      'detection_rate':e['detection_rate'],'forward_rate':flag.mean(),'tier1_attack_recall':flag[att].mean(),
      'tier1_normal_forwarded':flag[~att].mean(),'tier1_nodes':mm.tier1_.tree_.node_count,
      'tier1_size_kB':len(pickle.dumps(mm.tier1_))/1024,'tier1_latency_ms_median':1000*np.median(lat),
      **{k:e[k] for k in e if k.startswith('recall_')}})
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('results/E8b_operating_points_fold1.csv',index=False)
