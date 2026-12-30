import csv,time,tracemalloc
import numpy as np
from engine import Engine
from reference import Engine as V2,dense_step
from pathlib import Path
exec(Path(__file__).with_name('circuits.py').read_text())
rows=[]
for n in (8,12,16):
 for name,gs in circuits(n).items():
  if n==16 and name in ("Grover","Ising"):continue
  a=np.full(1<<n,2**(-n/2),complex); es=[V2(n,True),Engine(n)]; peaks=[e.size() for e in es];times=[0.,0.];err=0.
  for g in gs:
   a=dense_step(a,g,n)
   for i,e in enumerate(es):
    t=time.perf_counter();e.apply(g);times[i]+=time.perf_counter()-t;peaks[i]=max(peaks[i],e.size());err=max(err,float(np.max(np.abs(e.vector()-a))))
  assert err<1e-12,(n,name,err)
  mem=[]
  for cls in (V2,Engine):
   tracemalloc.start();e=cls(n)
   for g in gs:e.apply(g)
   mem.append(tracemalloc.get_traced_memory()[1]);tracemalloc.stop()
  rows.append([n,name,16*(1<<n),*peaks,*times,*mem,err]);print(rows[-1],flush=True)
with open(Path(__file__).with_name('results.csv'),'w') as f:
 w=csv.writer(f);w.writerow(['n','circuit','dense_bytes','v2_payload','v3_payload','v2_seconds','v3_seconds','v2_traced_peak','v3_traced_peak','max_error']);w.writerows(rows)
