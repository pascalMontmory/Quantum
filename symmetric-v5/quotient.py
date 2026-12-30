import cmath,math
from collections import defaultdict
from global_engine import Engine as V4
class Engine(V4):
 def __init__(self,n):
  super().__init__(n);self.h=[];self.maxrank=0
 def reduce(self,k):
  sign=1
  for h,s in self.h:
   if k & (1<<(h.bit_length()-1)): k^=h;sign*=s
  return k,sign
 def discover(self):
  # bounded exact candidate search; no tolerance or discarded coefficients
  while 1<len(self.d)<=65536:
   k,v=next(iter(self.d.items())); found=False
   for j,w in list(self.d.items())[:32]:
    h=k^j
    if not h or w not in (v,-v):continue
    s=1 if w==v else -1
    if all(self.d.get(x^h)==s*c for x,c in self.d.items()):
     self.h.append((h,s));self.h.sort(reverse=True)
     self.d={x:c for x,c in self.d.items() if not x&(1<<(h.bit_length()-1))};self.maxrank=max(self.maxrank,len(self.h));found=True;break
   if not found:break
 def apply(self,g):
  if g[0]!='T':return super().apply(g)
  x,z,p=self.z[g[1]]
  # retain kernel of h -> z.h, expand only one broken symmetry
  bad=next(((h,s) for h,s in self.h if (h&z).bit_count()%2),None)
  if bad:
   h,s=bad; new=[]
   for k,t in self.h:
    if k==h:continue
    new.append((k^h,t*s) if (k&z).bit_count()%2 else (k,t))
   # canonicalize basis by elimination, preserving character
   self.h=[]
   for k,t in new:
    k,u=self.reduce(k);self.h.append((k,t*u));self.h.sort(reverse=True)
   out={}
   for k,v in self.d.items():
    for j,w in ((k,v),(k^h,s*v)):
     j,u=self.reduce(j);out[j]=w*u
   self.d=out
  t=cmath.exp(1j*math.pi/4);a=(1+t)/2;b=(1-t)/2*(1j**p);out=defaultdict(complex)
  for k,v in self.d.items():
   out[k]+=a*v;j,s=self.reduce(k^x);out[j]+=b*v*s*(-1 if (k&z).bit_count()%2 else 1)
  self.d={k:v for k,v in out.items() if v!=0};self.discover()
 def size(self):return super().size()+len(self.h)*((self.n+7)//8+1)
 def expanded(self):
  d=self.d.copy()
  for h,s in self.h:d.update({k^h:s*v for k,v in list(d.items())})
  return d
 def vector(self):
  old=self.d;self.d=self.expanded()
  try:return super().vector()
  finally:self.d=old