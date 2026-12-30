import csv,time,numpy as np
from factor import Engine
from global_engine import Engine as V4
from reference import dense_step
rows=[]
for n in (12,16,28,40):
 for depth in (1,4,8):
  rng=np.random.default_rng(42);gs=[]
  for layer in range(depth):
   for i in rng.permutation(n):gs.append(('H' if rng.random()<.5 else 'T',int(i)))
   p=rng.permutation(n);gs.extend(('CX',int(p[i]),int(p[i+1])) for i in range(0,n-1,2))
  for cls in (V4,Engine):
   e=cls(n);a=np.full(1<<n,2**(-n/2),complex) if n==12 else None;peak=e.size();done=0;err=0.;elapsed=0.;count=0
   for g in gs:
    if (e.count() if cls==Engine else len(e.d))>65536:break
    t=time.perf_counter()
    try:e.apply(g)
    except MemoryError:break
    elapsed+=time.perf_counter()-t;done+=1;peak=max(peak,e.size());count=max(count,e.count() if cls==Engine else len(e.d))
    if a is not None:a=dense_step(a,g,n);err=max(err,float(np.max(np.abs(e.vector()-a))))
   norm=abs((e.norm() if cls==Engine else sum(abs(v)**2 for v in e.d.values()))-1);assert norm<1e-10 and err<1e-12,(n,depth,cls,err,norm)
   rows.append([n,depth,cls.__module__,done,len(gs),peak,count,elapsed,err if a is not None else '',norm]);print(rows[-1],flush=True)
with open('results.csv','w') as f:
 w=csv.writer(f);w.writerow('n depth engine done total peak_payload peak_coeff seconds error norm_error'.split());w.writerows(rows)