"""V7.1: exact adaptive modular products. Not a quantum simulator."""
from collections import Counter
from random import Random
from time import perf_counter
from statistics import median
from benchmark import direct

def adaptive(a,b,T):
    mod=1<<T
    A,B=Counter(a),Counter(b)
    # Count even factors from parity classes; each contributes at least one bit.
    pa=Counter(); pb=Counter()
    for (x,y),m in A.items(): pa[x%2,y%2]+=m
    for (x,y),m in B.items(): pb[x%2,y%2]+=m
    if sum(m*n for (x,y),m in pa.items() for (u,v),n in pb.items() if (x*u+y*v)%2==0)>=T:
        return 0
    if len(A)*len(B)*2>len(a)*len(b):
        return direct_early(a,b,T)
    counts=Counter()
    for (x,y),m in A.items():
        for (u,v),n in B.items():
            counts[(x*u+y*v)%mod]+=m*n
    z=1
    for f,e in counts.items():
        z=z*pow(f,e,mod)%mod
        if not z: break
    return z

def direct_early(a,b,T):
    mask=(1<<T)-1
    z=1
    for x,y in a:
        for u,v in b:
            z=z*(x*u+y*v)&mask
            if not z:return 0
    return z

def timed(fn,a,b,T):
    times=[]
    for _ in range(5):
        t=perf_counter(); z=fn(a,b,T);times.append(perf_counter()-t)
    return z,median(times)

def main():
    rng=Random(71)
    for _ in range(2000):
        a=[(rng.randrange(-5,6),rng.randrange(-5,6)) for _ in range(rng.randrange(1,12))]
        b=[(rng.randrange(-5,6),rng.randrange(-5,6)) for _ in range(rng.randrange(1,12))]
        T=rng.randrange(1,65)
        assert adaptive(a,b,T)==direct(a,b,T)==direct_early(a,b,T)
    print("Random exact checks: 2000")
    for n in (64,256,1024):
        for kind in ("odd_repeated","odd_distinct","mixed"):
            if kind=="odd_repeated":
                a=[(2*rng.randrange(8)+1,2*rng.randrange(8)) for _ in range(n)]
                b=[(2*rng.randrange(8)+1,2*rng.randrange(8)) for _ in range(n)]
            elif kind=="odd_distinct":
                a=b=[(2*i+1,2*i) for i in range(n)]
            else:
                a=b=[(rng.randrange(-7,8),rng.randrange(-7,8)) for _ in range(n)]
            x,t=timed(direct_early,a,b,n);y,u=timed(adaptive,a,b,n)
            assert x==y==direct(a,b,n)
            print(dict(n=n,kind=kind,zero=x==0,baseline_s=t,adaptive_s=u,speedup=t/u))
if __name__=="__main__":main()
