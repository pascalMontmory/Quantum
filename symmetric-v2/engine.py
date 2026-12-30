import numpy as np
from collections import defaultdict
S=2**-.5
H=np.array([[S,S],[S,-S]],complex)
T=np.diag([1,np.exp(1j*np.pi/4)])
def fw(a):
 a=a.copy(); h=1
 while h<len(a):
  v=a.reshape(-1,2*h); x=v[:,:h].copy(); y=v[:,h:].copy(); v[:,:h]=(x+y)*S; v[:,h:]=(x-y)*S; h*=2
 return a

def step(d,g,n,basis):
 op,q,*p=g; out=defaultdict(complex)
 if op=='CX':
  c,t=(q,p[0]) if basis==0 else (p[0],q)
  return {x^(((x>>c)&1)<<t):v for x,v in d.items()}
 if op in ('O','D'):
  diagonal=(op=='O' and basis==0) or (op=='D' and basis==1)
  if diagonal: return {x:v*( (-1 if x==q else 1) if op=='O' else (1 if x==0 else -1)) for x,v in d.items()}
  if op=='O':
   z=-2*sum(v*(-1)**((x&q).bit_count()%2) for x,v in d.items())/(1<<n)
   return {x:d.get(x,0)+z*(-1)**((x&q).bit_count()%2) for x in range(1<<n)}
  z=2*sum(d.values())/(1<<n)
  return {x:z-d.get(x,0) for x in range(1<<n)}
 if op=='ZZ':
  for x,v in d.items():
   if basis==0: out[x]+=v*np.exp(-.2j*(-1)**(((x>>q)^(x>>p[0]))&1))
   else: out[x]+=np.cos(.2)*v; out[x^(1<<q)^(1<<p[0])]+=-1j*np.sin(.2)*v
 else:
  M=H if op=='H' else (T if basis==0 else H@T@H)
  for x,v in d.items():
   b=(x>>q)&1; y=x&~(1<<q)
   for j in (0,1): out[y|(j<<q)]+=M[j,b]*v
 return {x:v for x,v in out.items() if v!=0}

def dense_step(a,g,n):
 op,q,*p=g; x=np.arange(len(a)); b=(x>>q)&1
 if op=='CX': return a[x^(((x>>q)&1)<<p[0])]
 if op=='O': a=a.copy(); a[q]*=-1; return a
 if op=='D': return 2*a.mean()-a
 if op=='ZZ': return a*np.exp(-.2j*(1-2*(b^((x>>p[0])&1))))
 M=H if op=='H' else T; y=x&~(1<<q); return M[b,0]*a[y]+M[b,1]*a[y|(1<<q)]

class Engine:
 def __init__(self,n,adaptive=True): self.n=n; self.basis=1; self.d={0:1+0j}; self.adaptive=adaptive; self.switches=0
 def vector(self):
  if isinstance(self.d,np.ndarray): return self.d.copy()
  a=np.zeros(1<<self.n,complex)
  for x,v in self.d.items(): a[x]=v
  return fw(a) if self.basis else a
 def size(self): return self.d.nbytes if isinstance(self.d,np.ndarray) else 24*len(self.d)
 def apply(self,g):
  if isinstance(self.d,np.ndarray): self.d=dense_step(self.d,g,self.n); return
  # Predict expansion before applying gates; switch only when a cheap alternative exists.
  op=g[0]; N=1<<self.n
  if self.adaptive and ((op=='O' and self.basis==1) or (op=='D' and self.basis==0) or (op=='T' and self.basis==1 and len(self.d)>N//8)):
   a=self.vector(); target=0 if op in ('O','T') else 1
   if target: a=fw(a)
   self.d={int(i):a[i] for i in np.flatnonzero(a)}; self.basis=target; self.switches+=1
  self.d=step(self.d,g,self.n,self.basis)
  if self.adaptive and self.size()>=16*N:
   a=self.vector(); self.d=a; self.basis=0; self.switches+=1