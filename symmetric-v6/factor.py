import numpy as np
from global_engine import Engine as V4
class Engine(V4):
 def __init__(self,n):
  super().__init__(n); self.basis=[]; self.blocks=[]
 def coordinates(self,x):
  c=0
  for j,(v,p) in reversed(list(enumerate(self.basis))):
   if x>>p&1:x^=v;c^=1<<j
  return x,c
 def apply(self,g):
  if g[0]!='T':return super().apply(g)
  x,z,p=self.z[g[1]]; rem,c=self.coordinates(x)
  if rem:
   j=len(self.basis);self.basis.append((rem,rem.bit_length()-1));c^=1<<j;self.blocks.append(([j],np.array([1,0],complex)))
  # z character on basis; all unaffected factors remain untouched
  mask=c|sum(((v&z).bit_count()%2)<<j for j,(v,_) in enumerate(self.basis))
  # union must be bitwise OR, not arithmetic addition between overlapping masks
  mask=c|sum(((v&z).bit_count()%2)<<j for j,(v,_) in enumerate(self.basis))
  selected=[];rest=[]
  for ids,a in self.blocks:
   (selected if any(mask>>j&1 for j in ids) else rest).append((ids,a))
  ids=[];a=np.array([1+0j])
  for js,b in selected:
   if len(a)*len(b)>262144:raise MemoryError("block limit")
   a=np.kron(b,a);ids+=js
  if len(a)>262144:raise MemoryError('block limit')
  u=sum(((c>>j)&1)<<i for i,j in enumerate(ids));v=sum(((self.basis[j][0]&z).bit_count()%2)<<i for i,j in enumerate(ids))
  t=np.exp(1j*np.pi/4); ix=np.arange(len(a));sg=np.array([(-1)**((int(k)&v).bit_count()%2) for k in ix]);a=(1+t)/2*a+(1-t)/2*(1j**p)*(a*sg)[ix^u]
  self.blocks=rest+[(ids,a)]
 def count(self):return sum(len(a) for _,a in self.blocks)
 def size(self):return super().size()- (16+(self.n+7)//8)+sum(a.nbytes+4*len(js) for js,a in self.blocks)+len(self.basis)*((self.n+7)//8+4)
 def norm(self):return float(np.prod([np.vdot(a,a).real for _,a in self.blocks]))
 def vector(self):
  d={0:1+0j}
  for ids,a in self.blocks:
   out={}
   for k,v in enumerate(a):
    if v==0:continue
    x=0
    for i,j in enumerate(ids):
     if k>>i&1:x^=self.basis[j][0]
    for y,w in d.items():out[x^y]=v*w
   d=out
  old=self.d;self.d=d
  try:return super().vector()
  finally:self.d=old