"""Local Walsh quotient: psi = H_mask c, sparse c. No dense conversion in apply."""
from collections import defaultdict
import numpy as np
from reference import S, H, T
class Engine:
 def __init__(self,n): self.n=n; self.mask=(1<<n)-1; self.d={0:1+0j}
 def size(self): return 24*len(self.d)+8
 def transform(self,q):
  out=defaultdict(complex); b=1<<q
  for x,v in self.d.items():
   out[x&~b]+=S*v; out[(x&~b)|b]+=S*v*(-1 if x&b else 1)
  self.d={x:v for x,v in out.items() if v!=0}; self.mask^=b
 def standard(self,q):
  if self.mask>>q&1:self.transform(q)
 def apply(self,g):
  op,q,*p=g
  if op=='H':self.mask^=1<<q;return
  if op=='T':
   self.standard(q); self.d={x:v*(T[1,1] if x>>q&1 else 1) for x,v in self.d.items()};return
  if op=='CX':
   t=p[0]; a=self.mask>>q&1;b=self.mask>>t&1
   if a!=b:
    # Prefer the cheaper local basis conversion, estimated by paired support.
    def cost(i):return 2*len({x&~(1<<i) for x in self.d})
    self.transform(min((q,t),key=cost));a=self.mask>>q&1
   if a:q,t=t,q
   self.d={x^(((x>>q)&1)<<t):v for x,v in self.d.items()};return
  if op=='ZZ':
   t=p[0];self.standard(q);self.standard(t)
   self.d={x:v*np.exp(-.2j*(-1)**(((x>>q)^(x>>t))&1)) for x,v in self.d.items()};return
  if op in ('O','D'):
   target=0 if op=='O' else (1<<self.n)-1
   for i in range(self.n):
    if (self.mask^target)>>i&1:self.transform(i)
   self.d={x:v*((-1 if x==q else 1) if op=='O' else (1 if x==0 else -1)) for x,v in self.d.items()};return
  raise ValueError(g)
 def vector(self):
  a=np.zeros(1<<self.n,complex)
  for x,v in self.d.items():a[x]=v
  for i in range(self.n):
   if self.mask>>i&1:
    b=1<<i;v=a.reshape(-1,2*b);x=v[:,:b].copy();y=v[:,b:].copy();v[:,:b]=(x+y)*S;v[:,b:]=(x-y)*S
  return a
