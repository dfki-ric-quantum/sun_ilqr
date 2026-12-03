from abc import ABC

import jax
import jax.numpy as jnp

from src.utils.qmath import multikron

# jax.config.update("jax_enable_x64", True)

I = jnp.array([[1, 0], [0, 1]])
X = jnp.array([[0, 1], [1, 0]])
Y = jnp.array([[0, -1j], [1j, 0]])
Z = jnp.array([[1, 0], [0, -1]])


class Gate(ABC):
    def __init__(
        self,
        n_qubits: int,
        n_levels: int,
        matrix: jnp.ndarray,
        name: str,
    ):
        self.n_qubits = n_qubits
        self.n_levels = n_levels
        self.matrix = matrix
        self.name = name

    def __str__(self):
        return self.name

    def __dir__(self):
        return ["n_qubits", "n_levels", "matrix"]


def get_gate(gate_name):

    if gate_name == "x":
        gate = Gate(
            n_qubits=1,
            n_levels=2,
            matrix=jnp.asarray(
                [
                    [0.0, 1.0],
                    [1.0, 0.0],
                ],
                dtype=complex,
            ),
            name=gate_name,
        )

    elif gate_name == "ix":
        gate = Gate(
            n_qubits=1,
            n_levels=2,
            matrix=jnp.asarray(
                [
                    [0.0, 1.0j],
                    [1.0j, 0.0],
                ],
                dtype=complex,
            ),
            name=gate_name,
        )

    elif gate_name == "ix_conj":
        # conj(ix): goal i X under exp(+i dt H) convention
        gate = Gate(
            n_qubits=1,
            n_levels=2,
            matrix=jnp.conj(get_gate("ix").matrix),
            name=gate_name,
        )

    elif gate_name == "ixl3":
        gate = Gate(
            n_qubits=1,
            n_levels=3,
            matrix=jnp.asarray(
                [[0.0, 1.0j, 0.0], [1.0j, 0.0, 0.0], [0.0, 0.0, -1.0]],
                dtype=complex,
            ),
            name=gate_name,
        )

    elif gate_name == "ixl3_conj":
        # conj(ixl3): goal i Xl2 under exp(+i dt H) convention
        gate = Gate(
            n_qubits=1,
            n_levels=3,
            matrix=jnp.conj(get_gate("ixl3").matrix),
            name=gate_name,
        )
    elif gate_name == "xz":
        gate = Gate(
            n_qubits=2,
            n_levels=2,
            matrix=jnp.asarray(
                [
                    [1 / jnp.sqrt(2), 0.0, -1j / jnp.sqrt(2), 0.0],
                    [0.0, 1 / jnp.sqrt(2), 0.0, 1j / jnp.sqrt(2)],
                    [-1j / jnp.sqrt(2), 0.0, 1 / jnp.sqrt(2), 0.0],
                    [0.0, 1j / jnp.sqrt(2), 0.0, 1 / jnp.sqrt(2)],
                ],
                dtype=complex,
            ),
            name=gate_name,
        )

    elif gate_name == "xz_conj":
        # conj(xz): goal XZ under exp(+i dt H) convention
        gate = Gate(
            n_qubits=2,
            n_levels=2,
            matrix=jnp.conj(get_gate("xz").matrix),
            name=gate_name,
        )

    elif gate_name == "xzl3":
        # xz on the computational states |00>, |01>, |10>, |11>,
        # identity on the leakage states
        idx = jnp.array([0, 1, 3, 4])
        matrix = (
            jnp.eye(9, dtype=complex)
            .at[idx[:, None], idx[None, :]]
            .set(get_gate("xz").matrix)
        )
        gate = Gate(n_qubits=2, n_levels=3, matrix=matrix, name=gate_name)

    elif gate_name == "xzl3_conj":
        # conj(xzl3): goal XZl3 under exp(+i dt H) convention
        gate = Gate(
            n_qubits=2,
            n_levels=3,
            matrix=jnp.conj(get_gate("xzl3").matrix),
            name=gate_name,
        )

    elif gate_name == "toffoli":
        gate = Gate(
            n_qubits=3,
            n_levels=2,
            matrix=jnp.asarray(
                [
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0, 1, 0],
                ],
                dtype=complex,
            ),
            name=gate_name,
        )
    elif gate_name == "fredkin":
        gate = Gate(
            n_qubits=3,
            n_levels=2,
            matrix=jnp.asarray(
                [
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 1],
                ],
                dtype=complex,
            ),
            name=gate_name,
        )
    elif gate_name == "ccz":
        gate = Gate(
            n_qubits=3,
            n_levels=2,
            matrix=jnp.asarray(
                [
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0, 0, 0, -1],
                ],
                dtype=complex,
            ),
            name=gate_name,
        )

    elif gate_name == "qft3":
        n_qubits = 3
        w = jnp.exp(1.0j * 2 * jnp.pi / 2**n_qubits)
        matrix = (1 / jnp.sqrt(2**n_qubits)) * jnp.array(
            [[w ** (i * j) for i in range(2**n_qubits)] for j in range(2**n_qubits)]
        )
        gate = Gate(n_qubits=n_qubits, n_levels=2, matrix=matrix, name=gate_name)

    elif gate_name == "test3":
        gate = Gate(
            n_qubits=3,
            n_levels=2,
            matrix=jax.scipy.linalg.expm(
                1j
                * (multikron([I, X, X]) + multikron([I, X, Z]) + multikron([X, X, Y]))
            ),
            name=gate_name,
        )

    elif gate_name == "w2px":
        gate = Gate(
            n_qubits=3,
            n_levels=2,
            matrix=(
                jnp.array(
                    multikron([I, I, I])
                    + multikron([X, X, I])
                    + multikron([I, I, X])
                    - multikron([X, X, X])
                )
                / 2
            ),
            name=gate_name,
        )
    elif gate_name == "w2pz":
        gate = Gate(
            n_qubits=3,
            n_levels=2,
            matrix=(
                jnp.array(
                    multikron([I, I, I])
                    + multikron([Z, Z, I])
                    + multikron([I, I, X])
                    - multikron([Z, Z, X])
                )
                / 2
            ),
            name=gate_name,
        )

    elif gate_name == "qft4":
        n_qubits = 4
        w = jnp.exp(1.0j * 2 * jnp.pi / 2**n_qubits)
        matrix = (1 / jnp.sqrt(2**n_qubits)) * jnp.array(
            [[w ** (i * j) for i in range(2**n_qubits)] for j in range(2**n_qubits)]
        )
        gate = Gate(n_qubits=n_qubits, n_levels=2, matrix=matrix, name=gate_name)

    elif gate_name == "w3px":
        gate = Gate(
            n_qubits=4,
            n_levels=2,
            matrix=(
                jnp.array(
                    multikron([I, I, I, I])
                    + multikron([X, X, X, I])
                    + multikron([I, I, I, X])
                    - multikron([X, X, X, X])
                )
                / 2
            ),
            name=gate_name,
        )
    elif gate_name == "w3pz":
        gate = Gate(
            n_qubits=4,
            n_levels=2,
            matrix=(
                jnp.array(
                    multikron([I, I, I, I])
                    + multikron([Z, Z, Z, I])
                    + multikron([I, I, I, X])
                    - multikron([Z, Z, Z, X])
                )
                / 2
            ),
            name=gate_name,
        )

    elif gate_name == "qft5":
        n_qubits = 5
        w = jnp.exp(1.0j * 2 * jnp.pi / 2**n_qubits)
        matrix = (1 / jnp.sqrt(2**n_qubits)) * jnp.array(
            [[w ** (i * j) for i in range(2**n_qubits)] for j in range(2**n_qubits)]
        )
        gate = Gate(n_qubits=n_qubits, n_levels=2, matrix=matrix, name=gate_name)

    elif gate_name == "w4px":
        gate = Gate(
            n_qubits=5,
            n_levels=2,
            matrix=(
                jnp.array(
                    multikron([I, I, I, I, I])
                    + multikron([X, X, X, X, I])
                    + multikron([I, I, I, I, X])
                    - multikron([X, X, X, X, X])
                )
                / 2
            ),
            name=gate_name,
        )
    elif gate_name == "w4pz":
        gate = Gate(
            n_qubits=5,
            n_levels=2,
            matrix=(
                jnp.array(
                    multikron([I, I, I, I, I])
                    + multikron([Z, Z, Z, Z, I])
                    + multikron([I, I, I, I, X])
                    - multikron([Z, Z, Z, Z, X])
                )
                / 2
            ),
            name=gate_name,
        )
    else:
        raise ValueError(f"Quantum gate with name {gate_name} not implemented.")

    return gate
