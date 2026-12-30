import csv,time,numpy as np
from global_engine import Engine as V4
from quotient import Engine as V5
from reference import dense_step
from pathlib import Path
rows=[]
for n in (12,16,28,40):
 for depth in (1,4,8):
  rng=np.random.default_rng(42);gs=[]
  for layer in range(depth):
   for i in rng.permutation(n):gs.append(('H' if rng.random()<.5 else 'T',int(i)))
   p=rng.permutation(n);gs.extend(('CX',int(p[i]),int(p[i+1])) for i in range(0,n-1,2))
  for cls in (V4,V5):
   e=cls(n);a=np.full(1<<n,2**(-n/2),complex) if n==12 else None;peak=e.size();done=0;err=0.;elapsed=0.;count=1
   for g in gs:
    if len(e.d)>65536:break
    t=time.perf_counter();e.apply(g);elapsed+=time.perf_counter()-t;done+=1;peak=max(peak,e.size());count=max(count,len(e.d))
    if a is not None:a=dense_step(a,g,n);err=max(err,float(np.max(np.abs(e.vector()-a))))
   norm=abs(sum(abs(v)**2 for v in e.d.values())*2**len(getattr(e,'h',[]))-1);assert norm<1e-10 and err<1e-12
   rows.append([n,depth,cls.__module__,done,len(gs),peak,count,getattr(e,'maxrank',0),elapsed,err if a is not None else '',norm]);print(rows[-1],flush=True)
with open(Path(__file__).with_name('results.csv'),'w') as f:
 w=csv.writer(f);w.writerow('n depth engine done total peak_payload peak_coeff rank seconds error norm_error'.split());w.writerows(rows)