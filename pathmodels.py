# Numerical search for matrix models of the quantum isometry group of the path cube,
# N=3, inside H_3^+, with noncentral squares.
# Model: Hilbert space = sum over sigma in S_3 of C^d, p_kl = sum of P_sigma with sigma(l)=k,
# u_kl = a self-adjoint unitary on the range of p_kl (a 2d-dimensional block).
# Level 15 conditions: [R,u^{(15)}]=0, with R swapping the halves of the 30 relation pairs.
# Squares are central iff all blocks are diagonal; we push the off-diagonal parts away from 0.
import sys, itertools, numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
from pathgroup import image, reduced_words
jax.config.update('jax_enable_x64', True)

def halves():
    cls = {}
    for w in reduced_words(15):
        cls.setdefault(image(w), []).append(w)
    pairs = [v for v in cls.values() if len(v) == 2]
    H = [w for p in pairs for w in p]
    R = {}
    for p in pairs:
        R[p[0]] = p[1]; R[p[1]] = p[0]
    return H, R

perms = list(itertools.permutations(range(3)))

def setup(d):
    H, R = halves()
    idx = {w: i for i, w in enumerate(H)}
    Hk = np.array(H)                       # 60 x 15
    Rk = np.array([idx[R[w]] for w in H])  # 60
    # block embedding: for (k,l), the 2 permutations with sigma(l)=k
    emb = np.zeros((3, 3, 6 * d, 2 * d))
    for k in range(3):
        for l in range(3):
            ss = [s for s in range(6) if perms[s][l] == k]
            for a, s in enumerate(ss):
                emb[k, l, s * d:(s + 1) * d, a * d:(a + 1) * d] = np.eye(d)
    return Hk, Rk, emb

def make(d, sig, seed):
    Hk, Rk, emb = setup(d)
    n = 2 * d
    D = 6 * d
    emb = jnp.array(emb)
    sigs = jnp.array(sig, dtype=float)    # 3 x 3 x 2d signs
    iu = np.triu_indices(n, 1)

    def blocks(x):
        x = x.reshape(3, 3, len(iu[0]))
        A = jnp.zeros((3, 3, n, n)).at[:, :, iu[0], iu[1]].set(x)
        A = A - jnp.swapaxes(A, 2, 3)
        O = jax.vmap(jax.vmap(jax.scipy.linalg.expm))(A)
        return jnp.einsum('klab,klb,klcb->klac', O, sigs, O)

    def us(x):
        S = blocks(x)
        return jnp.einsum('klia,klab,kljb->klij', emb, S, emb)

    def prods(U):
        # P[K,J] = u_{k1 j1} ... u_{k15 j15}, K,J in H
        M = U[Hk[:, None, 0], Hk[None, :, 0]]
        for t in range(1, 15):
            M = M @ U[Hk[:, None, t], Hk[None, :, t]]
        return M

    I = jnp.eye(D)
    def loss(x):
        U = us(x)
        P = prods(U)
        l1 = jnp.sum((jnp.einsum('KJab,KJcb->Kac', P, P) - I) ** 2)
        l2 = jnp.sum((jnp.einsum('KJba,KJbc->Jac', P, P) - I) ** 2)
        l3 = jnp.sum((P - P[Rk][:, Rk]) ** 2)
        return l1 + l2 + l3

    def offdiag(x):
        S = blocks(x)
        return jnp.sum(S[:, :, :d, d:] ** 2) * 2

    return loss, offdiag, 3 * 3 * len(iu[0]), us

def run(d, seed, c0=1.0, mu=10.0):
    rng = np.random.default_rng(seed)
    sig = rng.choice([-1.0, 1.0], size=(3, 3, 2 * d))
    loss, offd, m, us = make(d, sig, seed)
    f = jax.jit(lambda x: loss(x) + mu * jnp.maximum(0.0, c0 - offd(x)) ** 2)
    g = jax.jit(jax.grad(lambda x: loss(x) + mu * jnp.maximum(0.0, c0 - offd(x)) ** 2))
    x0 = rng.normal(size=m)
    r = minimize(lambda x: float(f(x)), x0, jac=lambda x: np.array(g(x)),
                 method='L-BFGS-B', options={'maxiter': 3000})
    return float(loss(r.x)), float(offd(r.x)), r

if __name__ == '__main__':
    d = int(sys.argv[1]); runs = int(sys.argv[2]); c0 = float(sys.argv[3])
    for s in range(runs):
        L, c, r = run(d, s, c0)
        print('d', d, 'seed', s, 'loss %.3e' % L, 'offdiag %.3f' % c, flush=True)
