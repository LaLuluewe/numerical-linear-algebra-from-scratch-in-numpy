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

