import csv,time,numpy as np
from pathlib import Path
from global_engine import Engine
from v3 import Engine as V3
from reference import dense_step
rows=[]
for n in (12,16,20,24,28,40):
 for family,depth in [('GHZ_T',1),('random',1),('random',4),('random',8)]:
  rng=np.random.default_rng(42);gs=[]
  if family=='GHZ_T':gs=[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)]+[('T',i) for i in range(n)]
  else:
   for layer in range(depth):
    for i in rng.permutation(n):gs.append(('H' if rng.random()<.5 else 'T',int(i)))
    p=rng.permutation(n);gs.extend(('CX',int(p[i]),int(p[i+1])) for i in range(0,n-1,2))
  for cls in (V3,Engine):
   e=cls(n);a=np.full(1<<n,2**(-n/2),complex) if n<=12 else None;peak=e.size();done=0;err=0.;elapsed=0.
   for g in gs:
    if len(e.d)>65536:break
    t=time.perf_counter();e.apply(g);elapsed+=time.perf_counter()-t;done+=1;peak=max(peak,e.size())
    if a is not None:a=dense_step(a,g,n);err=max(err,float(np.max(np.abs(e.vector()-a))))
   assert err<1e-12
   norm=abs(sum(abs(v)**2 for v in e.d.values())-1);assert norm<1e-10
   rows.append([n,family,depth,cls.__module__,done,len(gs),peak,elapsed,err if a is not None else '',norm]);print(rows[-1],flush=True)
with open(Path(__file__).with_name('results.csv'),'w') as f:
 w=csv.writer(f);w.writerow('n family depth engine done total peak_payload seconds error norm_error'.split());w.writerows(rows)