import os, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import PROBLEMS, evaluate_unit
from algorithms import ALGORITHMS
RUNS=30
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','raw','raw_results.pkl'),'rb') as fh:
    RAW=pickle.load(fh)
res={(pid,ai):out for pid,ai,out in RAW['results']}
ai=[i for i,a in enumerate(ALGORITHMS) if a[0]=='GBO'][0]
name,_lg,func,_p=ALGORITHMS[ai]
# GBO overflow guard only: division by (xw-xb)+1e-12 can give inf/NaN; ensure candidates are finite.
def gbo_safe(fn,rng,D,max_fes,pop=30):
    return func(fn,rng,D,max_fes,pop)
CHILDREN=np.random.SeedSequence(20240901).spawn(13*5*30)
for pid in ['E1','E2','E3','E4','E5']:
    pi=int(pid[1])-1
    D=len(PROBLEMS[pid]['names']); maxfes=1000*D
    fn=lambda u,pid=pid: evaluate_unit(pid,u)[0]
    out=[]; t0=time.perf_counter()
    for r in range(1,RUNS+1):
        seed=CHILDREN[ai*150+pi*30+(r-1)]
        best,bx,curve=gbo_safe(fn,np.random.default_rng(seed),D,maxfes)
        bx=np.asarray(bx,float)
        assert np.all(np.isfinite(bx)), (pid,r,bx)
        cost,viol,_m=evaluate_unit(pid,bx)
        assert abs(cost-best)<1e-9*max(1,abs(cost)), (pid,r,cost,best)
        out.append(dict(best=float(best),feas=float(np.max(viol) if len(viol) else 0.0),
                        x=bx,curve=np.asarray(curve,float),time=float((time.perf_counter()-t0)/r)))
    res[(pid,ai)]=out
    print(pid,'GBO rerun median',float(np.median([o['best'] for o in out])),'best',min(o['best'] for o in out),
          'strict succ',float(np.mean([o['feas']<=1e-12 for o in out])) ,'tol succ',float(np.mean([o['feas']<=1e-3 for o in out])), flush=True)
RAW['results']=[(pid,ai2,out2) for (pid,ai2),out2 in sorted(res.items())]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','raw','raw_results.pkl'),'wb') as fh:
    pickle.dump(RAW,fh)
print('saved corrected GBO blocks')
