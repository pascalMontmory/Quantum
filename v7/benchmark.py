"""V7 pilot: exact signed rank-two product, not a general quantum simulator.
Computes a scaled amplitude numerator modulo 2**T; compares direct and
multipoint-free grouped evaluation for repeated endpoint types.
"""
from collections import Counter
from itertools import product
from random import Random
from time import perf_counter

def direct(a,b,T):
    mod=1<<T
    z=1
    for x,y in a:
        for u,v in b:
            z=z*(x*u+y*v)%mod
    return z

def compressed(a,b,T):
    mod=1<<T
    z=1
    for (x,y),m in Counter(a).items():
        for (u,v),n in Counter(b).items():
            z=z*pow(x*u+y*v,m*n,mod)%mod
    return z

def main():
    types=list(product(range(-1,2),repeat=2))
    pairs=list(product(types,repeat=2))
    count=0
    for a in pairs:
        for b in pairs:
            for T in (1,3,8):
                assert direct(a,b,T)==compressed(a,b,T)
                count+=1
    rng=Random(7)
    for n in (16,64,256,1024):
        for diverse in (False,True):
            a=[(rng.randrange(-7,8),rng.randrange(-7,8)) if not diverse else (2*i+1,2*i) for i in range(n)]
            b=[(rng.randrange(-7,8),rng.randrange(-7,8)) if not diverse else (2*i+1,2*i) for i in range(n)]
            T=n
            start=perf_counter(); x=direct(a,b,T); td=perf_counter()-start
            start=perf_counter(); y=compressed(a,b,T); tc=perf_counter()-start
            assert x==y
            print(dict(n=n,diverse=diverse,T=T,direct_seconds=td,compressed_seconds=tc,types_a=len(set(a)),types_b=len(set(b)),zero=x==0))
            count+=1
    print("Exact checks:",count)
if __name__=="__main__":
    main()
