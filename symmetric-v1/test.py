import numpy as np, time, csv, sys
from collections import defaultdict
from pathlib import Path
S=2**-.5
H=np.array([[S,S],[S,-S]],complex)
T=np.diag([1,np.exp(1j*np.pi/4)])
def fw(a):
 a=a.copy(); h=1
 while h<len(a):
  v=a.reshape(-1,2*h); x=v[:,:h].copy(); y=v[:,h:].copy(); v[:,:h]=(x+y)*S; v[:,h:]=(x-y)*S; h*=2
 return a
# Fourier characters of XOR translations, sparse amplitudes in X basis.
def step(d,g,n):
 op,q,*p=g; out=defaultdict(complex)
 if op=='CX':
  for x,v in d.items(): out[x^((1<<q) if x&(1<<p[0]) else 0)]+=v
 elif op=='O':
  z=sum(v*(-1 if (x&q).bit_count()%2 else 1) for x,v in d.items())*(-2/(1<<n))
  for x in range(1<<n): out[x]=d.get(x,0)+z*(-1 if (x&q).bit_count()%2 else 1)
 elif op=='D':
  out.update({x:v*(1 if x==0 else -1) for x,v in d.items()})
 elif op=='ZZ':
  for x,v in d.items(): out[x]+=np.cos(.2)*v; out[x^(1<<q)^(1<<p[0])]+=-1j*np.sin(.2)*v
 else:
  M=H if op=='H' else H@T@H
  for x,v in d.items():
   b=(x>>q)&1; y=x&~(1<<q)
   out[y]+=M[0,b]*v; out[y|(1<<q)]+=M[1,b]*v
 return {x:v for x,v in out.items() if v!=0}
def dense(a,g,n):
 op,q,*p=g; x=np.arange(len(a)); b=(x>>q)&1
 if op=='CX': return a[x^(((x>>q)&1)<<p[0])]
 if op=='O': a=a.copy(); a[q]*=-1; return a
 if op=='D': return 2*a.mean()-a
 if op=='ZZ': return a*np.exp(-.2j*(1-2*(b^((x>>p[0])&1))))
 M=H if op=='H' else T; y=x&~(1<<q); return M[b,0]*a[y]+M[b,1]*a[y|(1<<q)]
def circuits(n):
 rng=np.random.default_rng(42); hs=[('H',i) for i in range(n)]
 return {'GHZ':[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)], # initial plus; H others -> zero
 'Clifford': [('CX',i,i+1) for i in range(n-1)]+[('H',i) for i in range(0,n,3)],
 'repetition_logique':[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)]+[('CX',0,i) for i in reversed(range(1,n))],
 'Grover':[('O',3),('D',0)]*3,
 'Ising':[('ZZ',i,i+1) for i in range(n-1)],
 'Clifford_T_aleatoire':[(('H' if i%2 else 'T'),int(rng.integers(n))) for i in range(3*n)]}
rows=[]
for n in (8,12):
 for name,gs in circuits(n).items():
  d={0:1+0j}; a=np.full(1<<n,2**(-n/2),complex); peak=1; err=0; ts=td=0
  for g in gs:
   t=time.perf_counter(); d=step(d,g,n); ts+=time.perf_counter()-t
   t=time.perf_counter(); a=dense(a,g,n); td+=time.perf_counter()-t
   f=np.zeros(1<<n,complex)
   for x,v in d.items(): f[x]=v
   err=max(err,float(np.max(np.abs(fw(f)-a)))); peak=max(peak,len(d))
  assert err<1e-12,(name,err)
  rows.append([n,name,len(gs),len(d),peak,16*(1<<n),24*peak,ts,td,err])
with open(Path(__file__).with_name('results.csv'),'w') as f:
 w=csv.writer(f); w.writerow(['n','circuit','gates','final_support','peak_support','dense_bytes','sparse_payload_estimate','sparse_seconds','dense_seconds','max_error']); w.writerows(rows)
for r in rows: print(r)