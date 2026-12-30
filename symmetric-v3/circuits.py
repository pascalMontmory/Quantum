def circuits(n):
 rng=np.random.default_rng(42); hs=[('H',i) for i in range(n)]
 return {'GHZ':[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)],
 'Clifford': [('CX',i,i+1) for i in range(n-1)]+[('H',i) for i in range(0,n,3)],
 'repetition_logique':[('H',i) for i in range(1,n)]+[('CX',0,i) for i in range(1,n)]+[('CX',0,i) for i in reversed(range(1,n))],
 'Grover':[('O',3),('D',0)]*3,
 'Ising':[('ZZ',i,i+1) for i in range(n-1)],
 'Clifford_T_aleatoire':[(('H' if i%2 else 'T'),int(rng.integers(n))) for i in range(3*n)]}
