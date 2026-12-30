from engine import *
import csv,time
from pathlib import Path
def circuits(n):
 rng=np.random.default_rng(42); hs=[('H',i) for i in range(n)]
 return {'GHZ':[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)], # initial plus; H others -> zero
 'Clifford': [('CX',i,i+1) for i in range(n-1)]+[('H',i) for i in range(0,n,3)],
 'repetition_logique':[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)]+[('CX',0,i) for i in reversed(range(1,n))],
 'Grover':[('O',3),('D',0)]*3,
 'Ising':[('ZZ',i,i+1) for i in range(n-1)],
 'Clifford_T_aleatoire':[(('H' if i%2 else 'T'),int(rng.integers(n))) for i in range(3*n)]}
rows=[]
for n in (8,12,16):
 for name,gs in circuits(n).items():
  a=np.full(1<<n,2**(-n/2),complex); engines=[Engine(n,False),Engine(n,True)]; peaks=[24,24]; times=[0.,0.]; err=0.
  for g in gs:
   a=dense_step(a,g,n)
   for i,e in enumerate(engines):
    t=time.perf_counter(); e.apply(g); times[i]+=time.perf_counter()-t; peaks[i]=max(peaks[i],e.size()); err=max(err,float(np.max(np.abs(e.vector()-a))))
  assert err<1e-12,(n,name,err)
  rows.append([n,name,16*(1<<n),*peaks,*times,engines[1].switches,err]); print(rows[-1],flush=True)
with open(Path(__file__).with_name('results.csv'),'w') as f:
 w=csv.writer(f);w.writerow(['n','circuit','dense_bytes','v1_payload','v2_payload','v1_seconds','v2_seconds','switches','max_error']);w.writerows(rows)