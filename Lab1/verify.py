import numpy as np
import os

def read_matrix(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
        N = int(lines[0].strip())
        matrix = np.zeros((N, N))
        for i in range(N):
            matrix[i] = [float(x) for x in lines[i+1].split()]
    return matrix

A = read_matrix('matrix_A.txt')
B = read_matrix('matrix_B.txt')
C_cpp = read_matrix('result_C.txt')

C_python = np.dot(A, B)

if np.allclose(C_cpp, C_python, rtol=1e-5, atol=1e-5):
    print("OK: Result is correct.")
else:
    print("Error: Results do not match.")