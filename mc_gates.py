"""Numerical middle-convolution gate demos from H. Negami's Examples 8.4 and 8.14.

Install: python -m pip install numpy
Run:     python mc_gates.py --m 8
Try:     python mc_gates.py --m 4
Import middle_convolution for other invertible complex matrix tuples (lambda != 0,1).
All equalities here are numerical checks for small, well-conditioned examples.
"""
import argparse
import numpy as np

TOL = 1e-9


def span(matrix):
    u, values, _ = np.linalg.svd(matrix, full_matrices=False)
    return u[:, values > TOL]


def kernel(matrix):
    _, values, vh = np.linalg.svd(matrix, full_matrices=True)
    return vh[np.sum(values > TOL):].conj().T


def quotient(actions, removed):
    """Use an orthogonal complement as coordinates for a vector-space quotient."""
    basis = kernel(removed.conj().T)
    for action in actions:
        if np.linalg.norm(basis.conj().T @ action @ removed) > TOL:
            raise ValueError("Subspace is not invariant at the working tolerance.")
    return [basis.conj().T @ action @ basis for action in actions]


def middle_convolution(inputs, lam):
    """Block-row multiplicative convolution followed by the quotient by K + L."""
    inputs = [np.asarray(a, dtype=complex) for a in inputs]
    if not inputs or inputs[0].ndim != 2:
        raise ValueError("Supply a nonempty tuple of square matrices.")
    d = inputs[0].shape[0]
    if not d or any(a.shape != (d, d) or kernel(a).shape[1] for a in inputs):
        raise ValueError("Input matrices must be invertible and of equal size.")
    if abs(lam) < TOL or abs(lam - 1) < TOL:
        raise ValueError("This implementation requires lambda different from 0 and 1.")
    size = len(inputs) * d
    eye = np.eye(d)
    ambient = np.eye(size, dtype=complex)
    actions, removed = [], []
    for i, a in enumerate(inputs):
        row = slice(i*d, (i+1)*d)
        action = ambient.copy()
        for j, other in enumerate(inputs):
            col = slice(j*d, (j+1)*d)
            if i == j:
                action[row, col] = lam * a
            else:
                action[row, col] = (lam if j < i else 1) * (other - eye)
        actions.append(action)
        removed.append(ambient[:, row] @ kernel(a - eye))
    removed.append(kernel(np.vstack([t - ambient for t in actions])))
    return quotient(actions, span(np.hstack(removed)))


def relation_quotient(actions, defects):
    """Largest output quotient killing the supplied matrices, e.g. T1**4 - I.

    Pass matrix powers via numpy.linalg.matrix_power. This computes an output
    quotient, not a largest input subrepresentation for arbitrary inputs.
    """
    removed = span(np.hstack(defects))
    while removed.shape[1]:
        enlarged = span(np.hstack([removed] + [t @ removed for t in actions]))
        if enlarged.shape[1] == removed.shape[1]:
            break
        removed = enlarged
    return quotient(actions, removed)


def unitary_basis(actions):
    """Recover a positive metric when the invariant form is unique up to scale."""
    n = actions[0].shape[0]
    equations = [np.kron(t.T, t.conj().T) - np.eye(n*n) for t in actions]
    solutions = kernel(np.vstack(equations))
    if solutions.shape[1] != 1:
        raise ValueError("Demo metric solver requires a one-dimensional solution space.")
    form = solutions[:, 0].reshape((n, n), order="F")
    form /= np.trace(form) / n
    form = (form + form.conj().T) / 2
    transform = np.linalg.cholesky(form).conj().T
    return [transform @ t @ np.linalg.inv(transform) for t in actions]


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOL)


def dihedral(m):
    if m < 3:
        raise ValueError("m must be at least 3.")
    phi = np.pi / m
    s = np.exp(1j * phi)
    line = np.array([[-s**-2]])
    raw = middle_convolution([line, line], s**2)
    # Example 8.4 uses rescaled block coordinates before its qubit isometry.
    transform = np.array([[0, -np.sin(phi)], [-1, np.cos(phi)]]) @ np.diag([-s, 1])
    u, w = [transform @ t @ np.linalg.inv(transform) for t in raw]
    z = np.diag([1, -1])
    x = np.array([[0, 1], [1, 0]])
    check(u, z)
    check(w, np.cos(2*phi)*z + np.sin(2*phi)*x)
    for t in (u, w):
        check(t.conj().T @ t, np.eye(2))
        check(t @ t, np.eye(2))
    check(np.linalg.matrix_power(w @ u, m), np.eye(2))
    return u, w


def two_qubit():
    xi = np.exp(1j*np.pi/4)
    a = np.array([[0, xi, 0], [xi, 0, 0], [0, 0, -1]])
    b = np.diag([xi, 1j, -1])
    raw = middle_convolution([a, b], xi)
    power = np.linalg.matrix_power
    reduced = relation_quotient(raw, [power(raw[0], 4) - np.eye(6)])
    gates = unitary_basis(reduced)
    for gate, order in zip(gates, [4, 8]):
        check(gate.conj().T @ gate, np.eye(4))
        check(power(gate, order), np.eye(4))
        if np.linalg.norm(power(gate, order//2) - np.eye(4)) < TOL:
            raise ArithmeticError("Unexpected generator order.")
    return gates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=8, help="dihedral rotation order")
    args = parser.parse_args()
    np.set_printoptions(precision=5, suppress=True)
    for name, gate in zip(("U", "W"), dihedral(args.m)):
        print(name, "=", np.real_if_close(gate))
    print("One-qubit checks passed for m =", args.m)
    for name, gate in zip(("T1", "T2"), two_qubit()):
        print(name, "=", gate)
    print("Two-qubit checks passed: dimension 6 -> 4, unitary, orders 4 and 8.")
