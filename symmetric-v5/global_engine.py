import cmath, math
from collections import defaultdict
class Engine:
 def __init__(self,n):
  self.n=n; self.x=[(0,1<<i,0) for i in range(n)]; self.z=[(1<<i,0,0) for i in range(n)]; self.d={0:1+0j}; self.frame=[('H',i) for i in range(n)]
 @staticmethod
 def mul(a,b):
  x,z,p=a; y,w,q=b
  return x^y,z^w,(p+q+2*((z&y).bit_count()%2))%4
 def apply(self,g):
  op,i,*p=g
  if op=='H': self.x[i],self.z[i]=self.z[i],self.x[i];self.frame.append(g);return
  if op=='CX':
   j=p[0];self.x[i]=self.mul(self.x[i],self.x[j]);self.z[j]=self.mul(self.z[i],self.z[j]);self.frame.append(g);return
  if op=='T':
   x,z,p=self.z[i]; t=cmath.exp(1j*math.pi/4); a=(1+t)/2;b=(1-t)/2*(1j**p);out=defaultdict(complex)
   for k,v in self.d.items():out[k]+=a*v;out[k^x]+=b*v*(-1 if (k&z).bit_count()%2 else 1)
   self.d={k:v for k,v in out.items() if v!=0};return
  raise ValueError(g)
 def size(self):
  w=(self.n+7)//8
  return (16+w)*len(self.d)+2*self.n*(2*w+1)+12*len(self.frame)
 def vector(self):
  import numpy as np
  a=np.zeros(1<<self.n,complex)
  for k,v in self.d.items():a[k]=v
  x=np.arange(len(a))
  for op,i,*p in self.frame:
   if op=='H':
    y=x&~(1<<i);a=(a[y]+np.where(x&(1<<i),-1,1)*a[y|(1<<i)])/math.sqrt(2)
   else:a=a[x^(((x>>i)&1)<<p[0])]
  return a