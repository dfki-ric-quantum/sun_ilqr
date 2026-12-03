import itertools as it
from functools import cached_property

import jax.numpy as jnp
import numpy as np


def ryd_coupling_strength(i: int, j: int, n_qubits: int) -> float:
    """Relative Rydberg ZZ coupling strength of arXiv:2508.16029"""

    if n_qubits <= 3:
        return 1.0

    if n_qubits == 4:
        # Fig. 3(b)'s plain square (no central atom): edges 1, diagonals 1/8
        cyclic_dist = min((j - i) % 4, (i - j) % 4)
        return 1.0 if cyclic_dist == 1 else 1.0 / 8.0

    if n_qubits == 5:
        center = n_qubits - 1
        if i == center or j == center:
            return 1.0  # short diagonal to the central (aux) atom
        ring_n = n_qubits - 1  # 4 outer atoms
        cyclic_dist = min((j - i) % ring_n, (i - j) % ring_n)
        if cyclic_dist == 1:
            return 1.0 / 8.0  # outer square edge
        return 0.0

    raise NotImplementedError(
        f"Rydberg coupling geometry not defined for n_qubits={n_qubits}"
    )


def generalized_gell_mann(d: int):
    """Generalised Gell-Mann matrices of su(d)
    (d^2 - 1 Hermitian, traceless, tr(B_i B_j) = 2 delta_ij):
    symmetric, antisymmetric and diagonal ones."""
    labels, basis = [], []
    for j in range(d):
        for k in range(j + 1, d):
            s = np.zeros((d, d), complex)
            s[j, k] = s[k, j] = 1.0
            a = np.zeros((d, d), complex)
            a[j, k], a[k, j] = -1j, 1j
            basis += [s, a]
            labels += [f"S{j}{k}", f"A{j}{k}"]
    for l in range(1, d):
        diag = np.zeros(d)
        diag[:l] = 1.0
        diag[l] = -l
        basis.append(np.sqrt(2.0 / (l * (l + 1))) * np.diag(diag).astype(complex))
        labels.append(f"D{l}")
    return labels, np.stack(basis)


ket0_2 = jnp.array([[1.0], [0.0]])

ket0_3 = jnp.array([[1.0], [0.0], [0.0]])

ket1_2 = jnp.array([[0.0], [1.0]])

ket1_3 = jnp.array([[0.0], [1.0], [0.0]])


ket2_3 = jnp.array([[0.0], [0.0], [1.0]])

adag_2 = jnp.array([[0.0, 0.0], [1.0, 0.0]])

a_2 = jnp.array([[0.0, 1.0], [0.0, 0.0]])

adag_3 = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, jnp.sqrt(2), 0.0]])

a_3 = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, jnp.sqrt(2)], [0.0, 0.0, 0.0]])


class Hilbertspace:
    def __init__(self, n_qubits: int, n_levels: int):
        self.n_qubits = n_qubits
        self.n_levels = n_levels
        self.n_dim = pow(n_levels, n_qubits)
        self.n_dim_special_group = pow(self.n_dim, 2) - 1

        self.n_dim_iso = 2 * pow(self.n_dim, 2)
        self.basis = []
        self.I = jnp.identity(self.n_levels)
        self.labels = None

        if n_levels == 2:
            self.adag = adag_2
            self.a = a_2

            if n_qubits == 1:
                basis_0 = ket0_2
                basis_1 = ket1_2
                self.basis = [basis_0, basis_1]
            elif n_qubits == 2:
                basis_0 = jnp.kron(ket0_2, ket0_2)
                basis_1 = jnp.kron(ket0_2, ket1_2)
                basis_2 = jnp.kron(ket1_2, ket0_2)
                basis_3 = jnp.kron(ket1_2, ket1_2)
                self.basis = [basis_0, basis_1, basis_2, basis_3]

        elif n_levels == 3:
            self.adag = adag_3
            self.a = a_3

            if n_qubits == 1:
                basis_0 = jnp.asarray(
                    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                )

                basis_1 = jnp.asarray(
                    [[0.0, -1j, 0.0], [1j, 0.0, 0.0], [0.0, 0.0, 0.0]]
                )

                basis_2 = jnp.asarray(
                    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]]
                )

                basis_3 = jnp.asarray(
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
                )

                basis_4 = jnp.asarray(
                    [[0.0, 0.0, -1j], [0.0, 0.0, 0.0], [1j, 0.0, 0.0]]
                )

                basis_5 = jnp.asarray(
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
                )

                basis_6 = jnp.asarray(
                    [[0.0, 0.0, 0.0], [0.0, 0.0, -1j], [0.0, 1j, 0.0]]
                )

                basis_7 = (
                    1
                    / jnp.sqrt(3)
                    * jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]])
                )

                self.basis = [
                    basis_0,
                    basis_1,
                    basis_2,
                    basis_3,
                    basis_4,
                    basis_5,
                    basis_6,
                    basis_7,
                ]

            elif n_qubits == 2:
                basis_0 = jnp.kron(ket0_3, ket0_3)
                basis_1 = jnp.kron(ket0_3, ket1_3)
                basis_2 = jnp.kron(ket0_3, ket2_3)
                basis_3 = jnp.kron(ket1_3, ket0_3)
                basis_4 = jnp.kron(ket1_3, ket1_3)
                basis_5 = jnp.kron(ket1_3, ket2_3)
                basis_6 = jnp.kron(ket2_3, ket0_3)
                basis_7 = jnp.kron(ket2_3, ket1_3)
                basis_8 = jnp.kron(ket2_3, ket2_3)
                self.basis = [
                    basis_0,
                    basis_1,
                    basis_2,
                    basis_3,
                    basis_4,
                    basis_5,
                    basis_6,
                    basis_7,
                    basis_8,
                ]

            elif n_qubits == 3:
                basis_0 = jnp.kron(ket0_3, jnp.kron(ket0_3, ket0_3))
                basis_1 = jnp.kron(ket0_3, jnp.kron(ket0_3, ket1_3))
                basis_2 = jnp.kron(ket0_3, jnp.kron(ket0_3, ket2_3))
                basis_3 = jnp.kron(ket0_3, jnp.kron(ket1_3, ket0_3))
                basis_4 = jnp.kron(ket0_3, jnp.kron(ket1_3, ket1_3))
                basis_5 = jnp.kron(ket0_3, jnp.kron(ket1_3, ket2_3))
                basis_6 = jnp.kron(ket0_3, jnp.kron(ket2_3, ket0_3))
                basis_7 = jnp.kron(ket0_3, jnp.kron(ket2_3, ket1_3))
                basis_8 = jnp.kron(ket0_3, jnp.kron(ket2_3, ket2_3))

                basis_9 = jnp.kron(ket1_3, jnp.kron(ket0_3, ket0_3))
                basis_10 = jnp.kron(ket1_3, jnp.kron(ket0_3, ket1_3))
                basis_11 = jnp.kron(ket1_3, jnp.kron(ket0_3, ket2_3))
                basis_12 = jnp.kron(ket1_3, jnp.kron(ket1_3, ket0_3))
                basis_13 = jnp.kron(ket1_3, jnp.kron(ket1_3, ket1_3))
                basis_14 = jnp.kron(ket1_3, jnp.kron(ket1_3, ket2_3))
                basis_15 = jnp.kron(ket1_3, jnp.kron(ket2_3, ket0_3))
                basis_16 = jnp.kron(ket1_3, jnp.kron(ket2_3, ket1_3))
                basis_17 = jnp.kron(ket1_3, jnp.kron(ket2_3, ket2_3))

                basis_18 = jnp.kron(ket2_3, jnp.kron(ket0_3, ket0_3))
                basis_19 = jnp.kron(ket2_3, jnp.kron(ket0_3, ket1_3))
                basis_20 = jnp.kron(ket2_3, jnp.kron(ket0_3, ket2_3))
                basis_21 = jnp.kron(ket2_3, jnp.kron(ket1_3, ket0_3))
                basis_22 = jnp.kron(ket2_3, jnp.kron(ket1_3, ket1_3))
                basis_23 = jnp.kron(ket2_3, jnp.kron(ket1_3, ket2_3))
                basis_24 = jnp.kron(ket2_3, jnp.kron(ket2_3, ket0_3))
                basis_25 = jnp.kron(ket2_3, jnp.kron(ket2_3, ket1_3))
                basis_26 = jnp.kron(ket2_3, jnp.kron(ket2_3, ket2_3))

                self.basis = [
                    basis_0,
                    basis_1,
                    basis_2,
                    basis_3,
                    basis_4,
                    basis_5,
                    basis_6,
                    basis_7,
                    basis_8,
                    basis_9,
                    basis_10,
                    basis_11,
                    basis_12,
                    basis_13,
                    basis_14,
                    basis_15,
                    basis_16,
                    basis_17,
                    basis_18,
                    basis_19,
                    basis_20,
                    basis_21,
                    basis_22,
                    basis_23,
                    basis_24,
                    basis_25,
                    basis_26,
                ]

        self.X = self.adag + self.a
        self.Y = (self.adag - self.a) * 1.0j
        self.Z = self.I - 2.0 * (self.adag @ self.a)

        self.num = self.adag @ self.a
        self.quad = self.num * (self.num - self.I)

        self.AdA = jnp.kron(self.adag, self.a)
        self.AAd = jnp.kron(self.a, self.adag)
        self.IN = jnp.kron(self.I, self.num)
        self.IQ = jnp.kron(self.I, self.quad)
        self.QI = jnp.kron(self.quad, self.I)
        self.IX = jnp.kron(self.I, self.X)
        self.XI = jnp.kron(self.X, self.I)
        self.IY = jnp.kron(self.I, self.Y)
        self.YI = jnp.kron(self.Y, self.I)

        if self.n_qubits == 2 and self.n_levels == 3:
            # su(9): generalised Gell-Mann matrices, scaled to tr(B^2) = 9
            self.labels, basis = generalized_gell_mann(self.n_dim)
            self.operator_basis = jnp.asarray(basis) * jnp.sqrt(self.n_dim / 2.0)
            self.labels_2local = None
            self.operator_basis_2local = None
            # transmon drives on both qubits
            # qubit 0 = left tensor factor (as QI alpha0, IQ alpha1 in H0):
            # X_0 = XI, Y_0 = YI, X_1 = IX, Y_1 = IY
            self.operator_basis_ibm = jnp.array([self.IX, self.IY, self.XI, self.YI])
            self.labels_ibm = ["X_1", "Y_1", "X_0", "Y_0"]

            self.labels_ryd = None
            self.operator_basis_ryd = None

        elif self.n_levels > 2 and self.n_qubits >= 2:
            raise ValueError("self.operator_basis not implemented for n_levels.")

        elif self.n_qubits == 1 and self.n_levels == 2:
            self.labels = ["X", "Y", "Z"]
            self.operator_basis = jnp.array([self.X, self.Y, self.Z])
            self.labels_2local = self.labels
            self.operator_basis_2local = self.operator_basis
            self.operator_basis_ibm = jnp.array([self.X, self.Y])
            self.labels_ibm = ["X", "Y"]

            self.labels_ryd = None
            self.operator_basis_ryd = None

        elif self.n_qubits == 1 and self.n_levels == 3:
            self.labels = ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7"]
            # Gell-Mann matrices have tr(B^2) = 2, but iso_v_jax divides by the
            # dimension 3; scale to tr(B^2) = 3 (as the Paulis, tr(B^2) = d) so
            # iso_v_jax(sum d_i B_i) = d, which the g model's coordinates need
            self.operator_basis = jnp.stack(self.basis) * jnp.sqrt(3.0 / 2.0)
            self.labels_2local = self.labels
            self.operator_basis_2local = self.operator_basis
            # transmon drives X = a + a^dag, Y = i(a^dag - a) with the sqrt(2)
            # matrix element on the 1-2 transition
            self.operator_basis_ibm = jnp.array([self.X, self.Y])
            self.labels_ibm = ["X", "Y"]

            self.labels_ryd = None
            self.operator_basis_ryd = None

        elif n_qubits == 2 or n_qubits == 3 or n_qubits == 4 or n_qubits == 5:
            # only the full Pauli basis here
            labels = []
            b = []
            combs = []
            for comb in list(it.product([0, 1, 2, 3], repeat=self.n_qubits))[1:]:
                p = 1.0
                str_label = ""
                for c in comb:
                    if c == 0:
                        str_label += "I"
                        p = jnp.kron(p, self.I)
                    elif c == 1:
                        str_label += "X"
                        p = jnp.kron(p, self.X)
                    elif c == 2:
                        str_label += "Y"
                        p = jnp.kron(p, self.Y)
                    elif c == 3:
                        str_label += "Z"
                        p = jnp.kron(p, self.Z)
                b.append(p)
                labels.append(str_label)
                combs.append(comb)

            self.labels = labels
            self.operator_basis = jnp.stack(b)
            self._paulis = b
            self._combs = combs

        else:
            raise ValueError("self.operator_basis not implemented for n_qubits.")

    # Lazy parts of the n-qubit Pauli basis (n_levels 2, 2-5 qubits). The
    # other branches of __init__ set these attributes directly, which
    # overrides the cached_property.
    def _select(self, keep):
        idx = [i for i, comb in enumerate(self._combs) if keep(comb)]
        return [self._paulis[i] for i in idx], [self.labels[i] for i in idx]

    @cached_property
    def _set_2local(self):
        return self._select(lambda comb: np.count_nonzero(comb) <= 2)

    @cached_property
    def _set_ryd(self):
        # Rydberg basis (Eq. 7): local X and Z drives on each qubit (no Y)
        def keep(comb):
            n0 = comb.count(0)
            return (
                comb.count(1) == 1 or comb.count(3) == 1
            ) and n0 == self.n_qubits - 1

        return self._select(keep)

    @cached_property
    def operator_basis_2local(self):
        return jnp.stack(self._set_2local[0])

    @cached_property
    def labels_2local(self):
        return self._set_2local[1]

    @cached_property
    def operator_basis_ryd(self):
        return jnp.asarray(self._set_ryd[0])

    @cached_property
    def labels_ryd(self):
        return self._set_ryd[1]

    @cached_property
    def operator_basis_0_ryd(self):
        # fixed pairwise ZZ drift term, weighted by the atom geometry
        b0_ryd = []
        for comb, p in zip(self._combs, self._paulis):
            if comb.count(3) == 2 and comb.count(0) == self.n_qubits - 2:
                i_ryd, j_ryd = [idx for idx, c in enumerate(comb) if c == 3]
                strength = ryd_coupling_strength(i_ryd, j_ryd, self.n_qubits)
                if strength != 0.0:
                    b0_ryd.append(strength * p)
        return jnp.asarray(b0_ryd)

    @cached_property
    def operator_basis_ibm(self):
        ibm = ((0, 1), (1, 0), (0, 2), (2, 0))
        return jnp.asarray(self._select(lambda comb: comb in ibm)[0])

    @cached_property
    def labels_ibm(self):
        if self.n_qubits == 2 and self.n_levels == 2:
            return ["X_1", "Y_1", "X_0", "Y_0"]
        return []

    def get_control_config(self, model_type):
        # attribute names, so only the requested set is built
        configs = {
            "2-local": ("operator_basis_2local", "labels_2local"),
            "ryd": ("operator_basis_ryd", "labels_ryd"),
            "ibm": ("operator_basis_ibm", "labels_ibm"),
        }

        if model_type not in configs:
            raise NotImplementedError(f"model_type {model_type!r} not implemented")

        basis, labels = configs[model_type]
        return getattr(self, basis), getattr(self, labels)
