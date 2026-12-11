# The path group D_*'[3]: generators a,b,c (coded 0,1,2), involutions, a word being
# trivial iff it is trivial in the 3 quotients Q_xy=(Z_2 x Z_2)*Z_2 where the pair x,y
# commutes, see paper 023. We compute the equal pairs of reduced words of length <= 15,
# the set H of halves of the relations of length 30, and check the facts used in the paper.
import itertools, sys

def normal(word, x, y):
    # normal form in Q_xy: alternating blocks, nonempty subsets of {x,y}, and 'z'
    st = []
    for g in word:
        if g in (x, y):
            if st and st[-1] != 'z':
                s = set(st.pop()) ^ {g}
                if s:
                    st.append(frozenset(s))
            else:
                st.append(frozenset({g}))
        else:
            if st and st[-1] == 'z':
                st.pop()
            else:
                st.append('z')
    return tuple(st)

def image(word):
    return (normal(word, 0, 1), normal(word, 1, 2), normal(word, 0, 2))

def reduced_words(n):
    return [w for w in itertools.product(range(3), repeat=n)
            if all(w[i] != w[i + 1] for i in range(n - 1))]

def word(s):
    return tuple('abc'.index(c) for c in s)

def text(w):
    return ''.join('abc'[i] for i in w)

if __name__ == '__main__':
    cls = {}
    for n in range(16):
        for w in reduced_words(n):
            cls.setdefault(image(w), []).append(w)
    pairs = [v for v in cls.values() if len(v) > 1]
    print('reduced words of length <= 15:', sum(len(v) for v in cls.values()))
    print('equal pairs:', len(pairs), 'sizes', {len(v) for v in pairs},
          'lengths', {len(x) for v in pairs for x in v})
    H = {text(x) for v in pairs for x in v}
    partner = {text(v[0]): text(v[1]) for v in pairs}
    partner.update({b: a for a, b in partner.items()})
    perms = list(itertools.permutations('abc'))
    reps = sorted({min(''.join(dict(zip('abc', p))[c] for c in h) for p in perms) for h in H})
    print('halves:', len(H), 'up to relabeling:', len(reps))
    for r in reps:
        print('  ', r)
    print('partners have distinct first letters:', all(h[0] != partner[h][0] for h in H))
    xyzx = any(h[i] == h[i + 3] and len({h[i], h[i + 1], h[i + 2]}) == 3
               for h in H for i in range(12))
    print('some half contains a factor xyzx:', xyzx)
    w = 'abacababcb' + 'cacbcacaba' + 'bcbabcbcac'
    print('w is a relation:', image(word(w)) == image(()))
    for h in ['abacabacacbcbab', 'abcbcacabacabab']:
        print(h, 'is a half:', h in H, 'partner', partner[h])
