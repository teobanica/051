"""Independent exact checks on the three-generator example. No packages required.
Identify L with the based edge loops of the transposition Cayley graph of S3.
A reduced word lies in [L,L] iff it returns to the identity and its signed edge
counts vanish, since H_1 of a graph is the abelianization of its fundamental group.
"""
from itertools import permutations,product
from collections import Counter
S=list(permutations(range(3)))
one=(0,1,2)
def move(s,i):
    t=list(s)
    j,k=(i+1)%3,(i+2)%3
    t[j],t[k]=t[k],t[j]
    return tuple(t)
edges=sorted({(s,move(s,i)) for s in S for i in range(3) if s<move(s,i)})
def read(w,s=one):
    a=[0]*len(edges)
    out=[]
    for i in w:
        out.append(s[i])
        t=move(s,i)
        a[edges.index((min(s,t),max(s,t)))]+=1 if s<t else -1
        s=t
    return s,tuple(a),tuple(out)
def key(w):
    return read(w)[:2]
def reduced(n,w=()):
    if n==0:
        yield w
    else:
        for i in range(3):
            if not w or i!=w[-1]:
                yield from reduced(n-1,w+(i,))
def witness(w):
    assert key(w)==key(())
    for s in S:
        end,_,out=read(w[::-1],s)
        assert end==s and key(out[::-1])==key(())
a=(0,1)*3
b=(0,2)*3
witness(a+b+a[::-1]+b[::-1])
for n in range(1,13):
    words=[w for w in reduced(n) if key(w)==key(())]
    if words:
        print('shortest length',n,'oriented words',len(words))
        for w in words:
            witness(w)
            for p in product(range(3),repeat=3):
                assert key(tuple(p[i] for i in w))==key(())
        counts=Counter(w[:3] for w in words)
        print('A, B',counts[0,1,0],counts[0,1,2])
        break
else:
    raise ArithmeticError('no word found')
def U(i,j,s):
    return move(s,i) if s is not None and s[i]==j else None
for i,j,s in product(range(3),range(3),S):
    assert U(i,j,U(i,j,s))==(s if s[i]==j else None)
    for k in range(3):
        if k!=j:
            assert U(i,k,U(i,j,s)) is None
            assert U(k,i,U(j,i,s)) is None
assert U(0,0,U(0,0,U(1,1,one))) is None
assert U(1,1,U(0,0,U(0,0,one)))==move(one,1)
print('Cubic matrix, noncentral squares and sample relators verified.')
