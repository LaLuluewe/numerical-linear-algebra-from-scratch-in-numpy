"""
Numerical Linear Algebra from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - forward_substitution
import numpy as np


def forward_substitution(L, b):
    # TODO: solve L y = b for lower triangular L, top row first. b is (n,) or (n, k).
    L = np.asarray(L)
    b = np.asarray(b)
    
    y = np.zeros_like(b, dtype=float)

    for i in range(len(L)):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    return y
    

def back_substitution(U, y):
    # TODO: solve U x = y for upper triangular U, bottom row first. y is (n,) or (n, k).
    
    U = np.asarray(U)
    y = np.asarray(y)

    x = np.zeros_like(y, dtype=float)
    
    for i in range(len(U) - 1, -1,  -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x

# Step 2 - lu_no_pivot
import numpy as np
import math

def modified_gaussian_elimination(matrix: list[list[float]]) -> tuple[float, float]:
    
    
    M = np.array(matrix, dtype=float)
    
    n = len(M)
    U = np.copy(M)
    L = np.eye(n)
    
    
    for k in range(n - 1):		
        if U[k, k] == 0:
            raise ValueError
            
        for i in range(k + 1, n):
            # factor
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            # clean row i
            U[i] = U[i] - factor * U[k]			
        
    return (L, U)

def lu_no_pivot(A):
    # TODO: Gaussian elimination without row exchanges. Return (L, U) with unit-diagonal L.
    #       Raise ValueError on a zero pivot that you would have to divide by.
    result = modified_gaussian_elimination(A)
    
    return result

# Step 3 - lu_partial_pivot
import numpy as np

def lu_partial_pivot(A):
    # TODO: at each column swap the largest remaining entry into the pivot position,
    #       keep P and the finished part of L in step with the swap, then eliminate.
    #       Return (P, L, U) with P @ A == L @ U.
    n = len(A)
    U = np.array(A, dtype=float)
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n):
        p = np.argmax(np.abs(U[k:, k])) + k

        U[[k, p]] = U[[p, k]]
        P[[k, p]] = P[[p, k]]
        L[[k, p], 0:k] = L[[p, k], 0:k]

        if U[k, k] == 0:
            continue

        for i in range(k + 1, n):
            # factor
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            # clean row i
            U[i] = U[i] - factor * U[k]

    return (P, L, U)

# Step 4 - solve_lu
import numpy as np

def back_substitution(U, y):
    # TODO: solve U x = y for upper triangular U, bottom row first. y is (n,) or (n, k).
    
    U = np.asarray(U)
    y = np.asarray(y)

    x = np.zeros_like(y, dtype=float)
    
    for i in range(len(U) - 1, -1,  -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x

    
def forward_substitution(L, b):
    # TODO: solve L y = b for lower triangular L, top row first. b is (n,) or (n, k).
    L = np.asarray(L)
    b = np.asarray(b)
    
    y = np.zeros_like(b, dtype=float)

    for i in range(len(L)):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    return y
    
def lu_partial_pivot(A):
    # TODO: at each column swap the largest remaining entry into the pivot position,
    #       keep P and the finished part of L in step with the swap, then eliminate.
    #       Return (P, L, U) with P @ A == L @ U.
    n = len(A)
    U = np.array(A, dtype=float)
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n):
        p = np.argmax(np.abs(U[k:, k])) + k

        U[[k, p]] = U[[p, k]]
        P[[k, p]] = P[[p, k]]
        L[[k, p], 0:k] = L[[p, k], 0:k]

        if U[k, k] == 0:
            continue

        for i in range(k + 1, n):
            # factor
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            # clean row i
            U[i] = U[i] - factor * U[k]

    return (P, L, U)


def solve_lu(A, b):
    # TODO: factor with lu_partial_pivot, raise ValueError if U has a zero on its diagonal,
    #       then solve L y = P b and U x = y.
    P, L, U = lu_partial_pivot(A)
    diag_entry = np.diag(U)

    m = P @ b
    Ly = forward_substitution(L, m)
    
    
    if np.any(diag_entry == 0):
        raise ValueError
    
    Ux = back_substitution(U, Ly)
    
    return Ux

# Step 5 - cholesky_factor
import numpy as np
import math

def cholesky_factor(A):
    """
    TODO: fill L one column at a time.
    RaiseValueError when a pivot is not
    strictly positive.
    """
    n = len(A)
    
    L = np.zeros((n, n))
    
    for i in range(n):
        diff =A[i, i] - (L[i, :i] @ L[i, :i])
        
        if diff <= 0: raise ValueError
        
        L[i, i] = math.sqrt(diff)
        
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - L[j, :i] @ L[i, :i]) / L[i, i]
            
    return L

# Step 6 - logdet_chol
import numpy as np
import math

def back_substitution(U, y):
    # TODO: solve U x = y for upper triangular U, bottom row first. y is (n,) or (n, k).
    
    U = np.asarray(U)
    y = np.asarray(y)

    x = np.zeros_like(y, dtype=float)
    
    for i in range(len(U) - 1, -1,  -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x

def cholesky_factor(A):
    """
    TODO: fill L one column at a time.
    RaiseValueError when a pivot is not
    strictly positive.
    """
    n = len(A)
    
    L = np.zeros((n, n))
    
    for i in range(n):
        diff =A[i, i] - (L[i, :i] @ L[i, :i])
        
        if diff <= 0: raise ValueError
        
        L[i, i] = math.sqrt(diff)
        
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - L[j, :i] @ L[i, :i]) / L[i, i]
            
    return L

def forward_substitution(L, b):
    # TODO: solve L y = b for lower triangular L, top row first. b is (n,) or (n, k).
    L = np.asarray(L)
    b = np.asarray(b)
    
    y = np.zeros_like(b, dtype=float)

    for i in range(len(L)):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    return y

def logdet_chol(A):
    resulting_return = cholesky_factor(A)
    one_dimensional_diagonal = np.diag(resulting_return)
    
    logarithmicing = np.log(one_dimensional_diagonal)
    summing_it = np.sum(logarithmicing).item()
    
    summing_it = summing_it * 2

    return summing_it

def solve_chol(A, b):
    L = cholesky_factor(A)
    y = forward_substitution(L , b)
    
    solving_L_T_x = back_substitution(L.T, y)
    
    return solving_L_T_x

# Step 7 - mvn_sample
import numpy as np

def cholesky_factor(A):
    """
    TODO: fill L one column at a time.
    RaiseValueError when a pivot is not
    strictly positive.
    """
    n = len(A)
    
    L = np.zeros((n, n))
    
    for i in range(n):
        diff =A[i, i] - (L[i, :i] @ L[i, :i])
        
        if diff <= 0: raise ValueError
        
        L[i, i] = math.sqrt(diff)
        
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - L[j, :i] @ L[i, :i]) / L[i, i]
            
    return L



def mvn_sample(mu, Sigma, n, rng):
    # TODO: factor Sigma = L L^T, draw (n, d) standard normals from rng and apply y = L x + mu (eq 7.209).
    
    factoring_sigma = cholesky_factor(Sigma)
    d = mu.shape[0]
    x = rng.standard_normal((n, d))
    
    dot_product = factoring_sigma @ x.T 
    dot_product = dot_product.T 
    dot_product += mu
    
    return dot_product

# Step 8 - gram_schmidt_qr
import numpy as np

def gram_schmidt_qr(A, modified=False):
    # TODO: orthogonalize the columns in order. modified=False takes each coefficient from the
    #       original column, modified=True from the running residual. Return (Q, R).
    m, n = A.shape
    
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    
    for j in range(n):
        v = A[:, j].copy()
        
        for i in range(j):
            r_ij = np.dot(Q[:, i], A[:, j] if not modified else v)
            
            v = v - r_ij * Q[:, i]
        
        
            R[i, j] = r_ij	
            
        length_of_v = np.linalg.norm(v)
        
        q = v / length_of_v
        
        R[j, j] = length_of_v
        Q[:, j] = q
    
    return Q, R

# Step 9 - householder_qr
import numpy as np


def householder_qr(A):
    # TODO: one reflection per column applied to the working copy of A, Q built by applying
    #       the reflections to np.eye(m, n) in reverse, then make the diagonal of R non-negative.

    m, n = A.shape
    
    R = A.copy().astype(float)
    Q_reflections = []
    
    for k in range(n):
        x = R[k:, k]
        
        # Calculating the norm of x
        norm_of_x = np.linalg.norm(x)
        
        if norm_of_x == 0:
            Q_reflections.append(np.zeros_like(x))
            continue
        
        # create the householder vector v
        v = x.copy()
        
        v[0] += np.sign(x[0]) * norm_of_x
        
        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:]) / np.dot(v, v)
        
        Q_reflections.append(v)
        
    Q = np.eye(m)
    
    for i in range(n - 1, -1, -1):
        v = Q_reflections[i]
        
        if np.dot(v,v)!= 0:
            Q[i:, :] -= 2 * np.outer(v, v @ Q[i:, :]) / np.dot(v, v)
        
    Q = Q[:, :n]
    
    for j in range(n):
        if R[j, j] < 0:
            Q[:, j] = Q[:, j] * -1
            R[j, j:] = R[j, j:] * -1
            
    R = R[:n, :]
    
    return (Q, R)

# Step 10 - lstsq_normal
import numpy as np

def solve_chol(A, b):
    L = cholesky_factor(A)
    y = forward_substitution(L , b)
    
    solving_L_T_x = back_substitution(L.T, y)
    
    return solving_L_T_x



def lstsq_normal(A, b):
    computing_AT = A.T @ A
    computing_ATB = A.T @ b
    result = solve_chol(computing_AT, computing_ATB)
    return result

# Step 11 - lstsq_qr
import numpy as np

def householder_qr(A):
    # TODO: one reflection per column applied to the working copy of A, Q built by applying
    #       the reflections to np.eye(m, n) in reverse, then make the diagonal of R non-negative.

    m, n = A.shape
    
    R = A.copy().astype(float)
    Q_reflections = []
    
    for k in range(n):
        x = R[k:, k]
        
        # Calculating the norm of x
        norm_of_x = np.linalg.norm(x)
        
        if norm_of_x == 0:
            Q_reflections.append(np.zeros_like(x))
            continue
        
        # create the householder vector v
        v = x.copy()
        
        v[0] += (1.0 if x[0] >= 0 else -1.0) * norm_of_x

        
        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:]) / np.dot(v, v)
        
        Q_reflections.append(v)
        
    Q = np.eye(m)
    
    for i in range(n - 1, -1, -1):
        v = Q_reflections[i]
        
        if np.dot(v,v)!= 0:
            Q[i:, :] -= 2 * np.outer(v, v @ Q[i:, :]) / np.dot(v, v)

    Q = Q[:, :n]
    
    for j in range(n):
        if R[j, j] < 0:
            Q[:, j] = Q[:, j] * -1
            R[j, j:] = R[j, j:] * -1
            
    R = R[:n, :]
    
    return (Q, R)

def back_substitution(U, y):
    # TODO: solve U x = y for upper triangular U, bottom row first. y is (n,) or (n, k).
    
    U = np.asarray(U)
    y = np.asarray(y)

    x = np.zeros_like(y, dtype=float)
    
    for i in range(len(U) - 1, -1,  -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x


def lstsq_qr(A, b):
    Q, R = householder_qr(A)
    y = Q.T @ b
    result = back_substitution(R, y)
    return result

# Step 12 - power_method
import numpy as np


def power_method(A, v0, n_iter):
    
    A = np.array(A, dtype=float)
    v0 = np.array(v0, dtype=float)
    # TODO: normalize v0, repeat v <- A v / |A v| exactly n_iter times,
    #       and return (Rayleigh quotient as a float, v).
        
    v = v0.copy()
    norm = np.sqrt(np.sum(v**2))
    v = v / norm
    
    for i in range(n_iter):
        v = A @ v
        norm = np.sqrt(np.sum(v**2))
        v = v / norm
        
    u = v.copy()
    lam = u.T @ A @ u
    lam = float(lam)
        
    return (lam, u)

# Step 13 - top_k_deflation
import numpy as np

def power_method(A, v0, n_iter):
    
    A = np.array(A, dtype=float)
    v0 = np.array(v0, dtype=float)
    # TODO: normalize v0, repeat v <- A v / |A v| exactly n_iter times,
    #       and return (Rayleigh quotient as a float, v).
        
    v = v0.copy()
    norm = np.sqrt(np.sum(v**2))
    v = v / norm
    
    for i in range(n_iter):
        v = A @ v
        norm = np.sqrt(np.sum(v**2))
        v = v / norm
        
    u = v.copy()
    lam = u.T @ A @ u
    lam = float(lam)
        
    return (lam, u)



def top_k_deflation(A, k, n_iter, seed=0):
    
    rng = np.random.default_rng(seed)
    A_copy = A.copy()
    vals = []
    vecs = []
    
    for i in range(k):
        v0 = rng.standard_normal(A.shape[0])
        lamba_var, u = power_method(A_copy, v0, n_iter)
        A_copy = A_copy - (lamba_var * np.outer(u, u))
        vals.append(lamba_var)
        vecs.append(u)
        
    vecs = np.column_stack(vecs)
    vals = np.array(vals)
    
    return (vals, vecs)

# Step 14 - orthogonal_iteration
import numpy as np

def householder_qr(A):
    # TODO: one reflection per column applied to the working copy of A, Q built by applying
    #       the reflections to np.eye(m, n) in reverse, then make the diagonal of R non-negative.

    m, n = A.shape
    
    R = A.copy().astype(float)
    Q_reflections = []
    
    for k in range(n):
        x = R[k:, k]
        
        # Calculating the norm of x
        norm_of_x = np.linalg.norm(x)
        
        if norm_of_x == 0:
            Q_reflections.append(np.zeros_like(x))
            continue
        
        # create the householder vector v
        v = x.copy()
        
        v[0] += np.sign(x[0]) * norm_of_x
        
        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:]) / np.dot(v, v)
        
        Q_reflections.append(v)
        
    Q = np.eye(m)
    
    for i in range(n - 1, -1, -1):
        v = Q_reflections[i]
        
        if np.dot(v,v)!= 0:
            Q[i:, :] -= 2 * np.outer(v, v @ Q[i:, :]) / np.dot(v, v)
        
    Q = Q[:, :n]
    
    for j in range(n):
        if R[j, j] < 0:
            Q[:, j] = Q[:, j] * -1
            R[j, j:] = R[j, j:] * -1
            
    R = R[:n, :]
    
    return (Q, R)



def orthogonal_iteration(A, k, n_iter, seed=0):
    
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    X = rng.standard_normal((n, k))
    Q, R = householder_qr(X)
    
    for i in range(n_iter):
        Q = A @ Q
        Q, R = householder_qr(Q)
        
    lamba_cal = []
    
    for i in range(k):
        u = Q[:, i]
        cal = u.T @ A @ u
        lamba_cal.append(cal)
        
    lamba_cal = np.array(lamba_cal)
    idx  = np.argsort(np.abs(lamba_cal))[::-1]
    
    vals = lamba_cal[idx]
    vecs = Q[:, idx]
    
    return (vals, vecs)

# Step 15 - svd_via_eig
import numpy as np
import math

def orthogonal_iteration(A, k, n_iter, seed=0):
    
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    X = rng.standard_normal((n, k))
    Q, R = householder_qr(X)
    
    for i in range(n_iter):
        Q = A @ Q
        Q, R = householder_qr(Q)
        
    lamba_cal = []
    
    for i in range(k):
        u = Q[:, i]
        cal = u.T @ A @ u
        lamba_cal.append(cal)
        
    lamba_cal = np.array(lamba_cal)
    idx  = np.argsort(np.abs(lamba_cal))[::-1]
    
    vals = lamba_cal[idx]
    vecs = Q[:, idx]
    
    return (vals, vecs)



def svd_via_eig(A, n_iter=500, seed=0):
    m, n = A.shape
    r = min(m, n)
    
    if m >= n:
        solve = A.T @ A
        vals, vecs = orthogonal_iteration(solve, n, n_iter, seed)
        s = np.sqrt(np.maximum(0, vals))
        
        U = []
        
        for i in range(vecs.shape[1]):	
            
            if s[i] > 0:
                u_i = A @ vecs[:, i] / s[i]
                U.append(u_i)
            else:
                u_i = A @ vecs[:, i]
                U.append(u_i)
                
        U = np.column_stack(U)
        
        return (U, s, vecs.T)
        
    else:
        solve = A @ A.T
        vals, vecs = orthogonal_iteration(solve, m, n_iter, seed)
        s = np.sqrt(np.maximum(0, vals))
        
        V = []
        
        for i in range(vecs.shape[1]):
            v_i = 0
            
            if s[i] > 0:
                v_i = A.T @ vecs[:, i] / s[i]
            else:
                v_i = A.T @ vecs[:, i]
                
            V.append(v_i)
        
        V = np.column_stack(V)
        
        return (vecs, s, V.T)

# Step 16 - svd_jacobi
import numpy as np


def svd_jacobi(A, tol=1e-14, max_sweeps=40):
    A = np.array(A, dtype=float)

    if A.shape[0] < A.shape[1]:
        U2, s2, Vt2 = svd_jacobi(A.T, tol, max_sweeps)
        return (Vt2.T, s2, U2.T)

    A_copy = A.copy()   
    n = A.shape[1]
    V = np.eye(n)       

    for i in range(max_sweeps):
        rotated = False

        for p in range(n):
            for q in range(p + 1, n):               # every pair of columns once
                dot1 = A_copy[:, p] @ A_copy[:, p]  # length of p, squared
                dot2 = A_copy[:, q] @ A_copy[:, q]  # length of q, squared
                dot3 = A_copy[:, p] @ A_copy[:, q]  # how much they lean together

                if abs(dot3) <= tol * np.sqrt(dot1 * dot2):
                    continue                        # already at a right angle

                theta = -0.5 * np.arctan2(2 * dot3, dot1 - dot2)
                c = np.cos(theta)
                s = np.sin(theta)

                temp_p = A_copy[:, p].copy()        # save the old columns
                temp_q = A_copy[:, q].copy()
                A_copy[:, p] = c * temp_p - s * temp_q
                A_copy[:, q] = s * temp_p + c * temp_q

                v_p = V[:, p].copy()                # same remix on V
                v_q = V[:, q].copy()
                V[:, p] = c * v_p - s * v_q
                V[:, q] = s * v_p + c * v_q

                rotated = True

        if not rotated:                             # a whole quiet sweep: done
            break

    lenght = np.linalg.norm(A_copy, axis=0)         # singular values, unsorted
    U = np.zeros_like(A_copy)

    for j in range(n):
        if lenght[j] > 1e-15 * lenght.max():
            U[:, j] = A_copy[:, j] / lenght[j]      # shrink to length 1
        else:
            lenght[j] = 0                           # dust counts as zero

    idx = np.argsort(lenght)[::-1]                  # biggest first
    s = lenght[idx]
    U = U[:, idx]                                   # reorder to match
    Vt = V[:, idx].T

    return (U, s, Vt)

# Step 17 - pinv_svd
import numpy as np

def svd_jacobi(A, tol=1e-14, max_sweeps=40):
    A = np.array(A, dtype=float)

    if A.shape[0] < A.shape[1]:
        U2, s2, Vt2 = svd_jacobi(A.T, tol, max_sweeps)
        return (Vt2.T, s2, U2.T)

    A_copy = A.copy()   
    n = A.shape[1]
    V = np.eye(n)       

    for i in range(max_sweeps):
        rotated = False

        for p in range(n):
            for q in range(p + 1, n):               # every pair of columns once
                dot1 = A_copy[:, p] @ A_copy[:, p]  # length of p, squared
                dot2 = A_copy[:, q] @ A_copy[:, q]  # length of q, squared
                dot3 = A_copy[:, p] @ A_copy[:, q]  # how much they lean together

                if abs(dot3) <= tol * np.sqrt(dot1 * dot2):
                    continue                        # already at a right angle

                theta = -0.5 * np.arctan2(2 * dot3, dot1 - dot2)
                c = np.cos(theta)
                s = np.sin(theta)

                temp_p = A_copy[:, p].copy()        # save the old columns
                temp_q = A_copy[:, q].copy()
                A_copy[:, p] = c * temp_p - s * temp_q
                A_copy[:, q] = s * temp_p + c * temp_q

                v_p = V[:, p].copy()                # same remix on V
                v_q = V[:, q].copy()
                V[:, p] = c * v_p - s * v_q
                V[:, q] = s * v_p + c * v_q

                rotated = True

        if not rotated:                             # a whole quiet sweep: done
            break

    lenght = np.linalg.norm(A_copy, axis=0)         # singular values, unsorted
    U = np.zeros_like(A_copy)

    for j in range(n):
        if lenght[j] > 1e-15 * lenght.max():
            U[:, j] = A_copy[:, j] / lenght[j]      # shrink to length 1
        else:
            lenght[j] = 0                           # dust counts as zero

    idx = np.argsort(lenght)[::-1]                  # biggest first
    s = lenght[idx]
    U = U[:, idx]                                   # reorder to match
    Vt = V[:, idx].T

    return (U, s, Vt)

def pinv_svd(A, rcond=1e-12):
    U, S, VT = svd_jacobi(A)
    
    s_inv = np.where(S > rcond * S[0], 1/S, 0)
    s_inv = np.diag(s_inv)
    
    new_matrix = VT.T @ s_inv @ U.T
    
    return new_matrix

# Step 18 - rank_and_null_space
import numpy as np

def svd_jacobi(A, tol=1e-14, max_sweeps=40):
    A = np.array(A, dtype=float)

    if A.shape[0] < A.shape[1]:
        U2, s2, Vt2 = svd_jacobi(A.T, tol, max_sweeps)
        return (Vt2.T, s2, U2.T)

    A_copy = A.copy()   
    n = A.shape[1]
    V = np.eye(n)       

    for i in range(max_sweeps):
        rotated = False

        for p in range(n):
            for q in range(p + 1, n):               # every pair of columns once
                dot1 = A_copy[:, p] @ A_copy[:, p]  # length of p, squared
                dot2 = A_copy[:, q] @ A_copy[:, q]  # length of q, squared
                dot3 = A_copy[:, p] @ A_copy[:, q]  # how much they lean together

                if abs(dot3) <= tol * np.sqrt(dot1 * dot2):
                    continue                        # already at a right angle

                theta = -0.5 * np.arctan2(2 * dot3, dot1 - dot2)
                c = np.cos(theta)
                s = np.sin(theta)

                temp_p = A_copy[:, p].copy()        # save the old columns
                temp_q = A_copy[:, q].copy()
                A_copy[:, p] = c * temp_p - s * temp_q
                A_copy[:, q] = s * temp_p + c * temp_q

                v_p = V[:, p].copy()                # same remix on V
                v_q = V[:, q].copy()
                V[:, p] = c * v_p - s * v_q
                V[:, q] = s * v_p + c * v_q

                rotated = True

        if not rotated:                             # a whole quiet sweep: done
            break

    lenght = np.linalg.norm(A_copy, axis=0)         # singular values, unsorted
    U = np.zeros_like(A_copy)

    for j in range(n):
        if lenght[j] > 1e-15 * lenght.max():
            U[:, j] = A_copy[:, j] / lenght[j]      # shrink to length 1
        else:
            lenght[j] = 0                           # dust counts as zero

    idx = np.argsort(lenght)[::-1]                  # biggest first
    s = lenght[idx]
    U = U[:, idx]                                   # reorder to match
    Vt = V[:, idx].T

    return (U, s, Vt)



def rank_and_null_space(A, rcond=1e-12):
    
    if A.shape[1] > A.shape[0]:
        padding = np.zeros((A.shape[1] - A.shape[0], A.shape[1]))
        A_square = np.vstack([A, padding])
        U, S, VT = svd_jacobi(A_square)
        mask = S > rcond * S[0]
        rank = np.sum(mask)
    
        null_rows = VT[~mask]
        N = null_rows.T
        rank = int(np.sum(mask))
        
        return (rank, N)
        
    else:
        U, S, VT = svd_jacobi(A)
        mask = S > rcond * S[0]
        rank = np.sum(mask)
        
        null_rows = VT[~mask]
        N = null_rows.T
        rank = int(np.sum(mask))
        
        return (rank, N)

# Step 19 - condition_number
import numpy as np

def svd_jacobi(A, tol=1e-14, max_sweeps=40):
    A = np.array(A, dtype=float)

    if A.shape[0] < A.shape[1]:
        U2, s2, Vt2 = svd_jacobi(A.T, tol, max_sweeps)
        return (Vt2.T, s2, U2.T)

    A_copy = A.copy()   
    n = A.shape[1]
    V = np.eye(n)       

    for i in range(max_sweeps):
        rotated = False

        for p in range(n):
            for q in range(p + 1, n):               # every pair of columns once
                dot1 = A_copy[:, p] @ A_copy[:, p]  # length of p, squared
                dot2 = A_copy[:, q] @ A_copy[:, q]  # length of q, squared
                dot3 = A_copy[:, p] @ A_copy[:, q]  # how much they lean together

                if abs(dot3) <= tol * np.sqrt(dot1 * dot2):
                    continue                        # already at a right angle

                theta = -0.5 * np.arctan2(2 * dot3, dot1 - dot2)
                c = np.cos(theta)
                s = np.sin(theta)

                temp_p = A_copy[:, p].copy()        # save the old columns
                temp_q = A_copy[:, q].copy()
                A_copy[:, p] = c * temp_p - s * temp_q
                A_copy[:, q] = s * temp_p + c * temp_q

                v_p = V[:, p].copy()                # same remix on V
                v_q = V[:, q].copy()
                V[:, p] = c * v_p - s * v_q
                V[:, q] = s * v_p + c * v_q

                rotated = True

        if not rotated:                             # a whole quiet sweep: done
            break

    lenght = np.linalg.norm(A_copy, axis=0)         # singular values, unsorted
    U = np.zeros_like(A_copy)

    for j in range(n):
        if lenght[j] > 1e-15 * lenght.max():
            U[:, j] = A_copy[:, j] / lenght[j]      # shrink to length 1
        else:
            lenght[j] = 0                           # dust counts as zero

    idx = np.argsort(lenght)[::-1]                  # biggest first
    s = lenght[idx]
    U = U[:, idx]                                   # reorder to match
    Vt = V[:, idx].T

    return (U, s, Vt)



def condition_number(A):
    U, S, VT = svd_jacobi(A)
    
    sigma_max = S[0]
    sigma_min = S[-1]
    
    if sigma_min == 0:
        return float("inf")
    else:
        result = sigma_max / sigma_min
        return float( result)

# Step 20 - least_squares_study
def least_squares_study(degrees, n_points=50):
    x = np.linspace(0.0, 1.0, n_points)
    
    results = []
    
    for degree in degrees:
        A = np.vander(x, degree + 1, increasing=True)
        
        w = np.ones(degree + 1)
        b = A @ w
        
        try:
            w_hat = lstsq_normal(A, b)
            err_norm = np.linalg.norm(w_hat - w) / np.linalg.norm(w)
            
        except ValueError:
            err_norm = float("inf")
            
        try:
            w_hat = lstsq_qr(A, b)
            err_qr = np.linalg.norm(w_hat - w) / np.linalg.norm(w)
            
        except ValueError:
            err_qr = float("inf")
    
        try:
            w_hat = pinv_svd(A, 1e-15) @ b
            err_pinv = np.linalg.norm(w_hat - w) / np.linalg.norm(w)
            
        except ValueError:
            err_pinv = float("inf")
            
        results.append({
            "degree": int(degree), 
            "kappa": float(condition_number(A)),
            "normal":float(err_norm),
            "qr": float(err_qr),
            "pinv": float(err_pinv)
        })
        
    return results

# Step 21 - truncated_svd
import numpy as np


def book_image():
    """A 200 x 320 grayscale photo in [0, 1], the size of the book's Figure 7.9 (scikit-learn's bundled china.jpg)."""
    from sklearn.datasets import load_sample_image
    im = load_sample_image("china.jpg").astype(float).mean(axis=2) / 255.0
    H, W = im.shape[0] // 2 * 2, im.shape[1] // 2 * 2
    small = 0.25 * (im[:H:2, :W:2] + im[1:H:2, :W:2] + im[:H:2, 1:W:2] + im[1:H:2, 1:W:2])
    return small[:200, :320]


def truncated_svd(A, K):
    U, S, VT = svd_jacobi(A)
    
    U_K = U[:, :K]
    S_K = S[:K]
    VT_K = VT[:K, :]
    
    A_hat = U_K @ np.diag(S_K) @ VT_K
    
    n_params = (A_hat.shape[0] *K) + K + (K * A_hat.shape[1])
    
    return (A_hat, n_params)

# Step 22 - truncation_error
import numpy as np


def truncation_error(s, K):
    
    s = np.asarray(s)
    
    if K == len(s):
        return (0.0, 0.0, 0.0)

    dropped_part_vector = s[K:]
    spectral = dropped_part_vector[0]
    
    frobenius = np.sqrt(np.sum(dropped_part_vector ** 2))
    
    printed = np.sum(dropped_part_vector)
    
    printed = float(printed)
    frobenius = float(frobenius)
    spectral = float(spectral)
    
    return (frobenius, spectral, printed)

# Step 23 - spectrum_vs_shuffled
import numpy as np


def spectrum_vs_shuffled(img, seed=0):
    
    s_img = svd_jacobi(img)[1]
    rng = np.random.default_rng(seed)
    flat = img.flatten()
    rng.shuffle(flat)
    shuffled_img = flat.reshape(img.shape)
    s_shuffled = svd_jacobi(shuffled_img)[1]
    
    return (s_img, s_shuffled)

def rank_for_energy(s, frac):
    
    s = np.asarray(s)
    
    total_energy = np.sum(s**2)
    target_energy = total_energy * frac 
    running_sums = np.cumsum(s ** 2)
    K = np.where(running_sums >= target_energy)[0][0]
    K = int(K)
    K = K + 1
    
    return K

# Step 24 - partitioned_inverse
import numpy as np


def partitioned_inverse(M, k):
    
    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]
    
    
    S = E - F @ solve_lu(H, G)
    S_1 = solve_lu(S, np.eye(S.shape[0]))
    H_1 = solve_lu(H, np.eye(H.shape[0]))
    
    top_left = S_1
    top_right = -S_1 @ F @ H_1
    bottom_left = -H_1 @ G @ S_1
    bottom_right = H_1 + H_1 @ G @ S_1 @ F @ H_1
    
    M_inv = np.block([[top_left, top_right], [bottom_left, bottom_right]])
    
    return (M_inv, S)

# Step 25 - woodbury_solve
import numpy as np


def woodbury_solve(sigma_diag, X, b):
    
    x0 = b / sigma_diag[:, None] if b.ndim > 1 else b / sigma_diag
    A = np.eye(X.shape[1]) + X.T @ (X / sigma_diag[:, None])
    y = solve_chol(A, X.T @ x0)
    x = x0 - (X / sigma_diag[:, None]) @ y
    
    return x

# Step 26 - rank_one_update
import numpy as np


def rank_one_update(A_inv, logabsdet, u, v):

    Ai_u = A_inv @ u 
    vt_Ai = v @ A_inv 
    d = 1 + v @ Ai_u
    
    if d == 0:
        raise ValueError
    
    new_inv = A_inv - np.outer(Ai_u, vt_Ai) / d
    
    new_log = float(logabsdet + np.log(np.abs(d)))
    
    return (new_inv, new_log)

# Step 27 - whitening_matrices
import numpy as np


def whitening_matrices(X):
    
    mu = np.mean(X, axis=0)
    Xc = X - mu
    
    N = Xc.shape[0]
    
    U, S, V = svd_jacobi(Xc / np.sqrt(N))
    
    D_inv_sqrt = np.diag(1.0 / S)
    
    W_pca = D_inv_sqrt @ V
    W_zca = V.T @ D_inv_sqrt @ V
    
    return (W_pca, W_zca, mu)

# Step 28 - least_norm
import numpy as np


def least_norm(A, b):
    
    M = A @ A.T
    
    y = solve_chol(M, b)
    x = A.T @ y
    
    return x

# Step 29 - ridge_dual
import numpy as np


def ridge_dual(X, Y, lam):
    K = X @ X.T
    K_reg = K + lam * np.eye(K.shape[0])
    y = solve_chol(K_reg, Y)
    w = X.T @ y
    
    return w

# Step 30 - face_accuracy_vs_rank
import numpy as np


def face_accuracy_vs_rank(X_train, y_train, X_test, y_test, ranks, n_iter=150, seed=0):

    mu = np.mean(X_train, axis=0)

    X_train_c = X_train - mu
    X_test_c = X_test - mu

    M = X_train_c @ X_train_c.T
    _, V = orthogonal_iteration(M, k=max(ranks)+10, n_iter=n_iter, seed=seed)
    V = X_train_c.T @ V
    V = V / np.linalg.norm(V, axis=0)

    classes, positions = np.unique(y_train, return_inverse=True)
    Y = np.eye(len(classes))[positions]
    Y_mean = np.mean(Y, axis=0)
    results = {}

    for K in ranks:
        V_k = V[:, :K]
        train_proj = X_train_c @ V_k
        test_proj = X_test_c @ V_k

        W = lstsq_qr(train_proj, Y - Y_mean)

        logits = test_proj @ W + Y_mean
        preds = classes[np.argmax(logits, axis=1)]

        acc = np.mean(preds == y_test)

        results[K] = float(acc)

    return results

