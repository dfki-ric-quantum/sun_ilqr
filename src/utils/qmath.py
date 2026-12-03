from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def multikron(matrices):
    """
    geodesic_design/gnd/src/utils.py multikron
    """
    product = matrices[0]
    for mat in matrices[1:]:
        product = jnp.kron(product, mat)
    return product


@jax.jit
def fidelity(U: jnp.ndarray, U_goal: jnp.ndarray) -> float:
    dim = int(jnp.shape(U_goal)[0])
    return jnp.real(jnp.linalg.norm(jnp.linalg.trace(U.conj().T @ U_goal)) / dim)


@jax.jit
def logm_unitary(U):
    """
    Principal logarithm of a unitary (normal) matrix via its complex Schur form.
    """
    T, Z = jax.scipy.linalg.schur(U.astype(jnp.complex128), output="complex")
    return (Z * jnp.log(jnp.diag(T))) @ Z.conj().T


@jax.jit
def eta_G(U_ref, U_new):
    return U_ref.T.conj() @ U_new


@jax.jit
def eta_g(U_ref, U_new):
    return -1j * logm_unitary(eta_G(U_ref, U_new))


@partial(jax.jit, static_argnames="n_dim_iso")
def iso_to_matrix(x: jnp.ndarray, n_dim_iso: int) -> jnp.ndarray:
    """iso vector [Re m, Im m] (each row-major, length d^2 each) <-> d x d matrix
    m, and the real 2d x 2d isomatrix [[Re, -Im], [Im, Re]]"""
    iso_dim_half = int(n_dim_iso / 2)
    mat_dim = int(np.sqrt(iso_dim_half))
    re = x[:iso_dim_half].reshape(mat_dim, mat_dim)
    im = x[iso_dim_half:n_dim_iso].reshape(mat_dim, mat_dim)
    return (re + 1.0j * im).astype(complex)


@partial(jax.jit, static_argnames="n_dim_iso")
def matrix_to_iso(m: jnp.ndarray, n_dim_iso: int) -> jnp.ndarray:
    return jnp.concatenate((jnp.real(m).ravel(), jnp.imag(m).ravel())).astype(float)


def pauli_coords(Y, xs, zs, gs, S):
    """Basis coordinates Re tr(sigma_c Y_j) / d of a stack Y (n, d, d) for a
    Pauli-string basis (structure from pauli_structure), shape
    (n_x, n): tr(sigma_c Y) = g_c sum_a S[z_c, a] Y[a ^ x_c, a], O(n d^3)
    instead of O(n d^4) (equal to ~1e-16, not bit-identical)."""
    d = Y.shape[-1]
    a = jnp.arange(d)
    flip = a[None, :] ^ a[:, None]  # flip[x, a] = a ^ x
    G = Y[:, flip, a[None, :]]  # G[j, x, a] = Y_j[a ^ x, a]
    T = jnp.einsum("za,jxa->xzj", S, G)
    return jnp.real(gs[:, None] * T[xs, zs]) / d


def pauli_mats(C, xs, zs, gs, S):
    """Inverse of pauli_coords O(n d^3)."""
    d = S.shape[0]
    a = jnp.arange(d)
    flip = a[None, :] ^ a[:, None]  # flip[x, a] = a ^ x
    grid = jnp.zeros((d, d, C.shape[1]), jnp.complex128).at[xs, zs].set(gs[:, None] * C)
    R = jnp.einsum("xzj,za->jxa", grid, S)  # R[j, x, a] = M_j[a, a ^ x]
    return jnp.zeros((C.shape[1], d, d), jnp.complex128).at[:, a[None, :], flip].set(R)


def ggm_coords(Y, groups):
    """Basis coordinates Re tr(B_c Y_j) / d of a stack Y (n, d, d) for a basis
    with ggm_structure, shape (n_x, n): tr(B_c Y) =
    sum_t v_ct Y[s_ct, r_ct], O(n d^2) instead of O(n d^4)."""
    d = Y.shape[-1]
    n_x = sum(g[0].shape[0] for g in groups)
    C = jnp.zeros((n_x, Y.shape[0]))
    for idx, v, r, s in groups:
        C = C.at[idx].set(jnp.real(jnp.einsum("ct,jct->cj", v, Y[:, s, r])) / d)
    return C


def ggm_mats(C, groups):
    """Inverse of ggm_coords O(n d^2)."""
    d = groups[-1][2].shape[1]  # the diagonal group has d entries
    M = jnp.zeros((C.shape[1], d, d), jnp.complex128)
    for idx, v, r, s in groups:
        vals = v[:, :, None] * C[idx][:, None, :]  # (n_g, m, n)
        M = M.at[:, r.reshape(-1), s.reshape(-1)].add(vals.reshape(-1, C.shape[1]).T)
    return M


def dexp_mats(X, control_mats):
    """phi(ad_X) applied to the control generators as d x d matrices (n_u, d, d)"""
    lam, V = jnp.linalg.eigh(X)
    Z = -1j * (lam[:, None] - lam[None, :])
    small = jnp.abs(Z) < 1e-12
    Z_safe = jnp.where(small, 1.0, Z)
    phi = jnp.where(small, 1.0, jnp.expm1(Z_safe) / Z_safe)
    Vh = V.conj().T
    return V @ (phi[None] * (Vh[None] @ control_mats @ V[None])) @ Vh


def dexpm_mats(X, C):
    """dE/du_j of E = expm(i X), X = dt H (Daleckii-Krein),
    shape (n_u, d, d)."""
    lam, V = jnp.linalg.eigh(X)
    Z = 1j * (lam[:, None] - lam[None, :])
    small = jnp.abs(Z) < 1e-12
    Z_safe = jnp.where(small, 1.0, Z)
    phi = jnp.where(small, 1.0, jnp.expm1(Z_safe) / Z_safe)
    G = jnp.exp(1j * lam)[None, :] * phi
    Vh = V.conj().T
    return V @ ((Vh[None] @ C @ V[None]) * G[None]) @ Vh


@jax.jit
def iso_v_jax(H, operator_basis):
    return jnp.real(jnp.einsum("ijk, kj->i", operator_basis, H)) / (len(H[0]))


@jax.jit
def Ad_U_m_dense(U, operator_basis):
    def _col(basis_b):
        return iso_v_jax(U @ basis_b @ U.conj().T, operator_basis)

    return jax.vmap(_col, out_axes=1)(operator_basis)


def pauli_structure(operator_basis):
    """Pauli-string structure of a basis."""
    B = np.asarray(operator_basis)
    d = B.shape[1]
    if d & (d - 1):
        return None
    a = np.arange(d)
    parity = np.array([[bin(i & j).count("1") % 2 for j in a] for i in a])
    S = 1.0 - 2.0 * parity  # S[z, a]
    xs, zs, gs = [], [], []
    for sigma in B:
        x = int(np.flatnonzero(np.abs(sigma[0]) > 1e-12)[0])
        p = sigma[a, a ^ x]
        g = p[0]
        rest = sigma.copy()
        rest[a, a ^ x] = 0.0
        z = sum(1 << k for k in range(d.bit_length() - 1) if np.real(p[1 << k] / g) < 0)
        if np.max(np.abs(rest)) > 1e-12 or np.max(np.abs(p - g * S[z])) > 1e-12:
            return None
        xs.append(x)
        zs.append(z)
        gs.append(g)
    return (
        jnp.asarray(xs),
        jnp.asarray(zs),
        jnp.asarray(np.array(gs, dtype=np.complex128)),
        jnp.asarray(S),
    )


@jax.jit
def Ad_U_m_pauli(U, xs, zs, gs, S):
    """f_x = Ad_U for a Pauli-string basis
    in O(N^5) instead of O(N^6) (equal to ~1e-16, not bit-identical).
    Not used in Riccati frame.
    """
    d = U.shape[0]
    a = jnp.arange(d)
    flip = a[None, :] ^ a[:, None]  # flip[x, a] = a ^ x
    A = U[flip]  # A[x_c, a, e] = U[a ^ x_c, e]
    Bc = jnp.conj(U)[:, flip].transpose(1, 0, 2)  # Bc[x_b, a, e] = conj U[a, e ^ x_b]
    T = jnp.einsum("za,xyae,we->xyzw", S, A[:, None] * Bc[None, :], S)
    T = T[xs[:, None], xs[None, :], zs[:, None], zs[None, :]]
    return jnp.real(gs[:, None] * gs[None, :] * T) / d


def ggm_structure(operator_basis):
    """Sparse structure of a generalised Gell-Mann type basis."""
    B = np.asarray(operator_basis)
    d = B.shape[1]
    off, diag = ([], [], [], []), ([], [], [], [])
    for b, sigma in enumerate(B):
        nz = np.argwhere(np.abs(sigma) > 1e-12)
        if np.all(nz[:, 0] == nz[:, 1]):  # diagonal
            if np.max(np.abs(np.imag(np.diag(sigma)))) > 1e-12:
                return None
            for lst, val in zip(diag, (b, np.diag(sigma), np.arange(d), np.arange(d))):
                lst.append(val)
        elif len(nz) == 2 and nz[0, 0] == nz[1, 1] and nz[0, 1] == nz[1, 0]:
            (j, k), _ = nz
            if abs(sigma[k, j] - np.conj(sigma[j, k])) > 1e-12:
                return None
            for lst, val in zip(off, (b, [sigma[j, k], sigma[k, j]], [j, k], [k, j])):
                lst.append(val)
        else:
            return None
    if not off[0] or not diag[0]:  # Ad_U_m_ggm expects both groups
        return None
    groups = []
    for idx, v, r, s in (off, diag):
        if idx:
            groups.append(
                (
                    jnp.asarray(idx),
                    jnp.asarray(np.array(v, dtype=np.complex128)),
                    jnp.asarray(np.array(r)),
                    jnp.asarray(np.array(s)),
                )
            )
    return tuple(groups)


@jax.jit
def Ad_U_m_ggm(U, groups):
    """f_x = Ad_U for a basis with ggm_structure
    in O(N^4) (N = d) instead of O(N^6).
    Not used in Riccati frame.
    """
    (io, vo, ro, so), (idg, vd, _, _) = groups  # off-diagonal, diagonal
    d = U.shape[0]
    Uc = jnp.conj(U)
    n_o = io.shape[0]
    r, s = ro.reshape(-1), so.reshape(-1)  # entries (o, t) flattened
    w = vo.reshape(-1)
    P = w[:, None] * (U[s][:, r] * Uc[r][:, s]) * w[None, :]
    f_oo = P.reshape(n_o, 2, n_o, 2).sum(axis=(1, 3))
    # with a diagonal element (r = s = a) the sums are matrix products
    f_od = (w[:, None] * (U[s] * Uc[r])).reshape(n_o, 2, d).sum(axis=1) @ vd.T
    f_do = vd @ (U[:, r] * Uc[:, s] * w[None, :]).reshape(d, n_o, 2).sum(axis=2)
    f_dd = vd @ (jnp.abs(U) ** 2) @ vd.T
    f = jnp.block([[f_oo, f_od], [f_do, f_dd]])
    # blocks in group order; back to the basis order
    inv = jnp.argsort(jnp.concatenate((io, idg)))
    return jnp.real(f)[inv][:, inv] / d
