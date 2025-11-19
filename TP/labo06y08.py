import numpy as np
import sys
sys.setrecursionlimit(4000)


def fA(A, v):
    """
    Aplica la transformación fA(v) = Av / ||Av||₂
    """
    w_prime = A @ v
    norm = np.linalg.norm(w_prime, 2)  # NORMA 2
    if norm > 0:
        return w_prime / norm
    else:
        return np.zeros_like(v)

def metPot2K(A, tol=1e-8, K=150):
    """
    Método de la potencia para encontrar autovector de mayor autovalor
    
    Input: Matriz A ∈ R^n×n, entero K, tolerancia tol
    Output: Autovector v, autovalor λ, cantidad de operaciones k, error en el último paso ϵ
    """
    n = A.shape[0]
    
    # Inicialización con vector aleatorio normalizado (norma 2)
    v = np.random.randn(n)
    v = v / np.linalg.norm(v, 2)  # NORMA 2
    
    # Aplicar fA dos veces
    v_tilde = fA(A, fA(A, v))
    
    # Calcular error inicial (producto punto)
    e = np.dot(v_tilde, v)  # Esto usa el producto interno estándar (norma 2)
    k = 0
    
    while abs(e - 1) > tol and k < K:
        v = v_tilde
        v_tilde = fA(A, fA(A, v))
        e = np.dot(v_tilde, v)  # Producto punto con norma 2
        k += 1
    
    # Calcular autovalor (cociente de Rayleigh)
    Av_tilde = A @ v_tilde
    lambda_val = np.dot(v_tilde, Av_tilde)  # v_tilde^T A v_tilde
    
    # Error final
    epsilon = e - 1
    
    return v_tilde, lambda_val, k, epsilon

def diagRH(A, tol=1e-15, K=150):
    """
    Diagonalización usando método de la potencia y reflectores de Householder
    
    Input: Matriz simétrica A ∈ R^n×n, tolerancia tol, entero K
    Output: Matriz de autovectores S, matriz de autovalores D, tal que A = S D S^T
    """
    n = A.shape[0]
    
    # Caso base para n=1
    if n == 1:
        return np.array([[1.0]]), np.array([[A[0,0]]])
    
    # Encontrar primer autovector y autovalor
    v1, lambda1, _, _ = metPot2K(A, tol, K)
    
    # Asegurar que v1 esté normalizado (norma 2)
    v1 = v1 / np.linalg.norm(v1, 2)
    
    # Construir reflector de Householder
    e1 = np.zeros(n)
    e1[0] = 1.0
    
    # Calcular vector para reflector (usando norma 2)
    u = e1 - v1
    norm_u = np.linalg.norm(u, 2)  # NORMA 2
    
    if norm_u > 1e-15:
        u = u / norm_u
        Hv1 = np.eye(n) - 2 * np.outer(u, u)
    else:
        # Si v1 ya es e1, usar identidad
        Hv1 = np.eye(n)
    
    # Caso base para n=2
    if n == 2:
        B = Hv1 @ A @ Hv1.T
        return Hv1, B
    
    # Para n > 2
    B = Hv1 @ A @ Hv1.T
    
    # Extraer submatriz
    A_tilde = B[1:, 1:]
    
    # Llamada recursiva
    S_tilde, D_tilde = diagRH(A_tilde, tol, K)
    
    # Construir matrices finales
    D = np.zeros((n, n))
    D[0, 0] = lambda1
    D[1:, 1:] = D_tilde
    
    S_expanded = np.eye(n)
    S_expanded[1:, 1:] = S_tilde
    
    S = Hv1 @ S_expanded
    
    return S, D

# def svd_reducida(A, tol=1e-15):
#     """
#     Descomposición SVD reducida de una matriz A
    
#     Input: Matriz A ∈ R^(m×n), tolerancia tol
#     Output: Matrices U_hat, Sigma_hat (vector), V_hat tal que A = U_hat @ diag(Sigma_hat) @ V_hat.T
    
#     Implementación que elige automáticamente el enfoque más eficiente según las dimensiones de A.
#     """
#     m, n = A.shape
    
#     # Determinar qué enfoque es más eficiente
#     if m >= n:
#         # Caso m >= n: trabajar con A^T A (más eficiente)
#         ATA = A.T @ A
        
#         # Diagonalizar A^T A usando diagRH
#         V, D = diagRH(ATA, tol)
        
#         # Encontrar valores singulares no nulos (σ_i = sqrt(λ_i))
#         valores_singulares = []
#         indices_no_nulos = []
        
#         for i in range(n):
#             autovalor = D[i, i]
#             if autovalor > tol:  # Solo valores positivos significativos
#                 sigma = np.sqrt(autovalor)
#                 valores_singulares.append(sigma)
#                 indices_no_nulos.append(i)
        
#         r = len(valores_singulares)  # Rango numérico
        
#         if r == 0:
#             # Matriz de rango cero
#             U_hat = np.eye(m, 1)
#             Sigma_hat = np.array([0.0])
#             V_hat = np.eye(n, 1)
#             return U_hat, Sigma_hat, V_hat
        
#         # Extraer las primeras r columnas de V
#         V_hat = V[:, indices_no_nulos]
#         Sigma_hat = np.array(valores_singulares)
        
#         # Calcular U_hat = A @ V_hat @ inv(Sigma_hat)
#         U_hat = A @ V_hat
#         for i in range(r):
#             U_hat[:, i] = U_hat[:, i] / Sigma_hat[i]
            
#     else:
#         # Caso m < n: trabajar con A A^T (más eficiente)
#         AAT = A @ A.T
        
#         # Diagonalizar A A^T usando diagRH
#         U, D = diagRH(AAT, tol)
        
#         # Encontrar valores singulares no nulos (σ_i = sqrt(λ_i))
#         valores_singulares = []
#         indices_no_nulos = []
        
#         for i in range(m):
#             autovalor = D[i, i]
#             if autovalor > tol:  # Solo valores positivos significativos
#                 sigma = np.sqrt(autovalor)
#                 valores_singulares.append(sigma)
#                 indices_no_nulos.append(i)
        
#         r = len(valores_singulares)  # Rango numérico
        
#         if r == 0:
#             # Matriz de rango cero
#             U_hat = np.eye(m, 1)
#             Sigma_hat = np.array([0.0])
#             V_hat = np.eye(n, 1)
#             return U_hat, Sigma_hat, V_hat
        
#         # Extraer las primeras r columnas de U
#         U_hat = U[:, indices_no_nulos]
#         Sigma_hat = np.array(valores_singulares)
        
#         # Calcular V_hat = A^T @ U_hat @ inv(Sigma_hat)
#         V_hat = A.T @ U_hat
#         for i in range(r):
#             V_hat[:, i] = V_hat[:, i] / Sigma_hat[i]
    
#     return U_hat, Sigma_hat, V_hat

def svd_reducida(A, tol=1e-15, K="max"):
    """
    Descomposición SVD reducida de una matriz A
    
    Input: 
        Matriz A ∈ R^(m×n), 
        tolerancia tol,
        K: número de componentes a mantener ("max" para todas)
    Output: Matrices U_hat, Sigma_hat (vector), V_hat tal que A = U_hat @ diag(Sigma_hat) @ V_hat.T
    """
    m, n = A.shape
    
    # Determinar qué enfoque es más eficiente
    if m >= n:
        # Caso m >= n: trabajar con A^T A (más eficiente)
        ATA = A.T @ A
        
        # Diagonalizar A^T A usando diagRH
        V, D = diagRH(ATA, tol)
        
        # Encontrar valores singulares no nulos (σ_i = sqrt(λ_i))
        valores_singulares = []
        indices_no_nulos = []
        
        for i in range(n):
            autovalor = D[i, i]
            if autovalor > tol:  # Solo valores positivos significativos
                sigma = np.sqrt(autovalor)
                valores_singulares.append(sigma)
                indices_no_nulos.append(i)
        
        r = len(valores_singulares)  # Rango numérico
        
        if r == 0:
            # Matriz de rango cero
            U_hat = np.eye(m, 1)
            Sigma_hat = np.array([0.0])
            V_hat = np.eye(n, 1)
            return U_hat, Sigma_hat, V_hat
        
        # Limitar componentes si K no es "max"
        if K != "max" and K < r:
            r = K
            indices_no_nulos = indices_no_nulos[:r]
            valores_singulares = valores_singulares[:r]
        
        # Extraer las primeras r columnas de V
        V_hat = V[:, indices_no_nulos]
        Sigma_hat = np.array(valores_singulares)
        
        # Calcular U_hat = A @ V_hat @ inv(Sigma_hat)
        U_hat = A @ V_hat
        for i in range(r):
            U_hat[:, i] = U_hat[:, i] / Sigma_hat[i]
            
    else:
        # Caso m < n: trabajar con A A^T (más eficiente)
        AAT = A @ A.T
        
        # Diagonalizar A A^T usando diagRH
        U, D = diagRH(AAT, tol)
        
        # Encontrar valores singulares no nulos (σ_i = sqrt(λ_i))
        valores_singulares = []
        indices_no_nulos = []
        
        for i in range(m):
            autovalor = D[i, i]
            if autovalor > tol:  # Solo valores positivos significativos
                sigma = np.sqrt(autovalor)
                valores_singulares.append(sigma)
                indices_no_nulos.append(i)
        
        r = len(valores_singulares)  # Rango numérico
        
        if r == 0:
            # Matriz de rango cero
            U_hat = np.eye(m, 1)
            Sigma_hat = np.array([0.0])
            V_hat = np.eye(n, 1)
            return U_hat, Sigma_hat, V_hat
        
        # Limitar componentes si K no es "max"
        if K != "max" and K < r:
            r = K
            indices_no_nulos = indices_no_nulos[:r]
            valores_singulares = valores_singulares[:r]
        
        # Extraer las primeras r columnas de U
        U_hat = U[:, indices_no_nulos]
        Sigma_hat = np.array(valores_singulares)
        
        # Calcular V_hat = A^T @ U_hat @ inv(Sigma_hat)
        V_hat = A.T @ U_hat
        for i in range(r):
            V_hat[:, i] = V_hat[:, i] / Sigma_hat[i]
    
    return U_hat, Sigma_hat, V_hat

import time
print("generando matriz")
# Generar matriz random 1000x1000
A = np.random.randn(1000, 1000)
# Medir tiempo para SVD 1000x1000
start_time = time.time()
print("calculando svd")
U_hat, Sigma_hat, V_hat = svd_reducida(A,tol=1e-8, K="max" )
end_time = time.time()

print(f"Tiempo SVD 1000x1000: {end_time - start_time:.2f} segundos")