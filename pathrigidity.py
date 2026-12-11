# First order rigidity test for the path cube at N=3.
# Base point: a representation of C(H_3^Gamma) = C*(Gamma) x C(S_3), given by representations
# pi_sigma of Gamma on C^d, one for each sigma in S_3, with u_kl P_sigma = pi_sigma(g_k) when sigma(l)=k.
# We perturb each block S_kl -> exp(iA) S_kl exp(-iA), compute the Hessian of the level 15 loss,
# and check that its kernel produces no first order off-diagonal (noncentral square) part.
import sys, itertools, numpy as np
import jax, jax.numpy as jnp
from pathmodels import setup, perms
jax.config.update('jax_enable_x64', True)

def symmetry(d, rng, diag=None):
    s = rng.choice([-1.0, 1.0], size=d) if diag is None else diag
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(Z)
    return Q @ np.diag(s) @ Q.conj().T

def gamma_rep(d, rng):
    # representation of Gamma through a quotient Q_xy: g_x, g_y commuting symmetries, g_z free symmetry
    x, y = rng.choice(3, size=2, replace=False)
    z = 3 - x - y
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(Z)
    g = [None] * 3
    g[x] = Q @ np.diag(rng.choice([-1.0, 1.0], size=d)) @ Q.conj().T
    g[y] = Q @ np.diag(rng.choice([-1.0, 1.0], size=d)) @ Q.conj().T
    g[z] = symmetry(d, rng)
    return g

def base(d, rng):
    reps = [gamma_rep(d, rng) for s in range(6)]
    S0 = np.zeros((3, 3, 2 * d, 2 * d), dtype=complex)
    for k in range(3):
        for l in range(3):
            ss = [s for s in range(6) if perms[s][l] == k]
            for a, s in enumerate(ss):
                S0[k, l, a * d:(a + 1) * d, a * d:(a + 1) * d] = reps[s][k]
    return S0

def test(d, seed):
    rng = np.random.default_rng(seed)
    Hk, Rk, emb = setup(d)
    n, D = 2 * d, 6 * d
    S0 = jnp.array(base(d, rng))
    emb = jnp.array(emb, dtype=complex)
    iu = np.triu_indices(n, 1)
    npar = n + 2 * len(iu[0])

    def herm(x):
        x = x.reshape(3, 3, npar)
        A = jnp.zeros((3, 3, n, n), dtype=complex)
        A = A.at[:, :, np.arange(n), np.arange(n)].set(x[:, :, :n])
        m = len(iu[0])
        A = A.at[:, :, iu[0], iu[1]].set(x[:, :, n:n + m] + 1j * x[:, :, n + m:])
        return A + jnp.conj(jnp.swapaxes(jnp.triu(A, 1), 2, 3))

    def blocks(x):
        E = jax.vmap(jax.vmap(jax.scipy.linalg.expm))(1j * herm(x))
        return E @ S0 @ jnp.conj(jnp.swapaxes(E, 2, 3))

    I = jnp.eye(D)
    def loss(x):
        U = jnp.einsum('klia,klab,kljb->klij', emb, blocks(x), emb)
        P = U[Hk[:, None, 0], Hk[None, :, 0]]
        for t in range(1, 15):
            P = P @ U[Hk[:, None, t], Hk[None, :, t]]
        Pc = jnp.conj(P)
        sq = lambda z: jnp.sum(z.real ** 2 + z.imag ** 2)
        l1 = sq(jnp.einsum('KJab,KJcb->Kac', P, Pc) - I)
        l2 = sq(jnp.einsum('KJba,KJbc->Jac', Pc, P) - I)
        l3 = sq(P - P[Rk][:, Rk])
        return l1 + l2 + l3

    x0 = jnp.zeros(9 * npar)
    assert float(loss(x0)) < 1e-20
    hvp = jax.jit(lambda v: jax.jvp(jax.grad(loss), (x0,), (v,))[1])
    Id = np.eye(9 * npar)
    Hs = np.array([np.array(hvp(jnp.array(Id[i]))) for i in range(9 * npar)])
    Hs = (Hs + Hs.T) / 2
    def off(x):
        dS = jax.jvp(blocks, (x0,), (x,))[1]
        return jnp.concatenate([dS[:, :, :d, d:].real.ravel(), dS[:, :, :d, d:].imag.ravel()])
    Joff = np.array(jax.jacfwd(off)(x0))
    w, V = np.linalg.eigh(Hs)
    ker = V[:, w < 1e-6 * max(1.0, w.max())]
    print('  smallest eigenvalues', np.round(w[:12], 6), 'max', round(w.max(), 2))
    # first order off-diagonal parts reachable inside the kernel
    sv = np.linalg.svd(Joff @ ker, compute_uv=False) if ker.shape[1] else np.zeros(1)
    # smallest Hessian eigenvalue on the directions which do move the off-diagonal part
    return ker.shape[1], float(sv.max()), float(np.linalg.matrix_rank(Joff))

if __name__ == '__main__':
    d = int(sys.argv[1])
    for seed in range(int(sys.argv[2])):
        k, s, r = test(d, seed)
        print('d', d, 'seed', seed, 'kernel dim', k, 'max offdiag in kernel %.2e' % s,
              'offdiag directions', r, flush=True)
