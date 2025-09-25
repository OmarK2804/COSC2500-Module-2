import numpy as np
from scipy.linalg import hilbert

def gauss_solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
        Naive Gaussian elimination code

        Usage:

            x = gauss_solve(A, B)
    """

    eps = np.finfo(np.float64).eps

    dett = np.linalg.det(A)
    if dett == 0:
        raise Exception("This system is unsolveable because det(A) = 0")

    b = B.copy()
    a = A.copy()

    n = len(b)
    x = np.zeros(n, dtype = np.float64)

    for j in range(n - 1):
        if abs(a[j,j]) < eps:
            raise Exception("Zero pivot encountered")

        for i in range(j+1, n):
            mult = a[i, j] / a[j, j]
            for k in range(j+1,n):
                a[i, k] = a[i, k] - mult * a[j, k]
            b[i] = b[i] - mult * b[j]
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            b[i] = b[i] - a[i, j] * x[j]
        x[i] = b[i] / a[i, i]

    return x

def create_matrix_a(n):
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = abs(i - j) + 1
    return A

def analyze_matrix(A, true_x, solver):
    b = A @ true_x
    xc = solver(A, b)
    forward_err = np.linalg.norm(true_x - xc, ord=np.inf)
    rel_forward_err = forward_err / np.linalg.norm(true_x, ord=np.inf)
    cond_inf = np.linalg.cond(A, p=np.inf)
    eps = np.finfo(float).eps
    emf = rel_forward_err / eps
    if rel_forward_err == 0:
        correct_digits = np.inf
    else:
        correct_digits = -np.log10(rel_forward_err)
    return forward_err, rel_forward_err, cond_inf, emf, correct_digits

def print_analysis(name, n, method, result):
    forward_err, rel_forward_err, cond_inf, emf, correct_digits = result
    print(f"\n{name} n={n} ({method}):")
    print(f" Forward Error        = {forward_err:.3e}")
    print(f" Condition Number     = {cond_inf:.3e}")
    print(f" Error Magnification  = {emf:.3e}")

# Hilbert matrices
for n in [2, 5, 10]:
    A = hilbert(n)
    x_true = np.ones(n)
    print_analysis("Hilbert", n, "Gaussian", analyze_matrix(A, x_true, gauss_solve))

# A_{ij} = |i-j| + 1 matrices
for n in [100, 200, 300, 400, 500]:
    A = create_matrix_a(n)
    x_true = np.ones(n)
    print_analysis("Matrix A", n, "Gaussian", analyze_matrix(A, x_true, gauss_solve))

# Smallest Hilbert n with <1 digit
for n in range(1, 21):
    A = hilbert(n)
    x_true = np.ones(n)
    _, _, _, _, digits = analyze_matrix(A, x_true, gauss_solve)
    if digits < 1:
        print(f"\nHilbert n={n} has no correct significant digits")
        break

# Smallest Matrix A n with <1 digit
for n in [600]:
    A = create_matrix_a(n)
    x_true = np.ones(n)
    _, _, _, _, digits = analyze_matrix(A, x_true, gauss_solve)
    if digits < 1:
        print(f"\nMatrix A n={n} has no correct significant digits")
        break
    else:
        print(f"\nMatrix A n={n} has {digits:.2f} correct significant digits")