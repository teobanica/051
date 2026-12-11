"""Exact rational computation for the intertwiner table. Standard Python 3."""
from itertools import product,permutations
from collections import defaultdict
from collections import deque
from math import gcd
graphs={'P3':'01 12','P4':'01 12 23','C5':'01 12 23 34 40','P5':'01 12 23 34',
        'bull':'01 12 20 13 24','house':'01 12 23 30 40 41','gem':'01 12 23 40 41 42 43','edge':'01'}
def check(name,edges):
    edges={tuple(map(int,e)) for e in edges.split()}
    E=edges|{(j,i) for i,j in edges}
    N=3 if name=='edge' else 1+max(i for i,j in E)
    V=range(N)
    def trivial(w):
        # Normal form in a graph product of order-two groups
        stk=[]
        for a in w:
            i=len(stk)-1
            while i>=0 and (a,stk[i]) in E: i-=1
            if i>=0 and a==stk[i]: stk.pop(i)
            else: stk.append(a)
        return not stk
    aut=[p for p in permutations(V) if all((p[i],p[j]) in E for i,j in E)]
    def counts(k):
        # Burnside on pairs of equal words
        s=0
        for p in aut:
            s+=sum(trivial(w) for w in product([i for i in V if p[i]==i],repeat=2*k))
        return s//len(aut)
    def reduce(a,base):
        while a:
            k=min(a)
            c=a[k]
            if k not in base:
                g=gcd(*a.values())
                if c<0: g=-g
                if g!=1: a={i:x//g for i,x in a.items()}
                return a
            d=base[k][k]
            if d!=1:
                h=gcd(d,c)
                c//=h
                d//=h
                if d!=1: a={i:x*d for i,x in a.items()}
            for i,x in base[k].items():
                v=a.get(i,0)-c*x
                if v: a[i]=v
                else: a.pop(i,None)
        return {}
    def table(a):
        D=defaultdict(list)
        for (i,j),c in a.items(): D[j].append((i,c))
        return D
    def multiply(g,a):
        b=defaultdict(int)
        for (i,j),c in a.items():
            for r,v in g.get(i,()): b[r,j]+=v*c
        return {i:x for i,x in b.items() if x}
    def algebra(gs,m):
        W=list(product(V,repeat=m))
        I={(w,w):1 for w in W}
        base={min(I):I}
        generators=[]
        for g in gs:
            if not reduce(g.copy(),base): continue
            # Enlarge an already closed algebra by one generator.
            h=table(g)
            generators.append(h)
            todo=deque(multiply(h,a) for a in base.values())
            while todo:
                v=reduce(todo.popleft(),base)
                if not v: continue
                base[min(v)]=v
                for f in generators: todo.append(multiply(f,v))
        return base
    def ptr(a,j):
        b=defaultdict(int)
        for (r,s),v in a.items():
            if r[j]==s[j]:
                b[r[:j]+r[j+1:],s[:j]+s[j+1:]]+=v
        return {i:v for i,v in b.items() if v}
    xis={}
    for m in range(1,4):
        W=list(product(V,repeat=m))
        xis[m]={(a,b):1 for a in W for b in W if trivial(a+b[::-1])}
    # All adjacent caps give N times the shorter xi, and rotations fix xi.
    A={}
    for it in range(2):
        for m in range(1,4):
            gs=[xis[m]]+list(A.get(m,{}).values())
            for b in A.get(m-1,{}).values():
                gs.append({(r+(z,),s+(z,)):v for (r,s),v in b.items() for z in V})
                gs.append({((z,)+r,(z,)+s):v for (r,s),v in b.items() for z in V})
            A[m]=algebra(gs,m)
        for m in (3,2):
            gs=list(A[m-1].values())+[ptr(a,j) for a in A[m].values() for j in (0,m-1)]
            A[m-1]=algebra(gs,m-1)
    D={((i,i),(i,i)):1 for i in V}
    eta={((a,b,b),(b,b,a)):1 for a in V for b in V}
    print(name,len(aut),[counts(m) for m in A],[len(A[m]) for m in A],
          'D,eta in rational span',not reduce(D,A[2]),not reduce(eta,A[3]),flush=True)
if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or graphs: check(name,graphs[name])
