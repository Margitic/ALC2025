
# esta es una prueba de las funciones del tp con unos test que me dio deepseek
# simplemente reemplace las funciones auxiliares del modulo por las que traer numpy
#todo corre y funciona como deberia
#el problema que estamos teniendo es que nuestras auxiliares setan muy mal optimizadas, toca revisar


import os
import numpy as np
from Modulo import *

carpetaOriginal = os.path.dirname(os.path.abspath(__file__))
carpeta = os.path.join(carpetaOriginal, "cats_and_dogs")

def cargarDataset(carpeta):
    # ubicados los archivos usando os
    ruta_train_cats = os.path.join(carpeta, 'train', 'cats', 'efficientnet_b3_embeddings.npy')
    ruta_train_dogs = os.path.join(carpeta, 'train', 'dogs', 'efficientnet_b3_embeddings.npy')
    ruta_val_cats = os.path.join(carpeta, 'val', 'cats', 'efficientnet_b3_embeddings.npy')
    ruta_val_dogs = os.path.join(carpeta, 'val', 'dogs', 'efficientnet_b3_embeddings.npy')

    #cargamos los archivos usando np.load
    train_cats = np.load(ruta_train_cats)
    train_dogs = np.load(ruta_train_dogs)
    val_cats = np.load(ruta_val_cats)
    val_dogs = np.load(ruta_val_dogs)

    #concatenamos para crear las variables
    #capaz esta si la tenemos que implementar, es concatenar como columnas
    X_train = np.hstack([train_cats, train_dogs])
    X_val = np.hstack([val_cats, val_dogs])

    #creamos la etiqueta de entrenamiento
    Y_train_gatos = np.zeros((2, train_cats.shape[1]))
    Y_train_gatos[0,:] = 1

    Y_train_perros = np.zeros((2, train_dogs.shape[1]))
    Y_train_perros[1,:] = 1

    Y_train = np.hstack([Y_train_gatos, Y_train_perros])

    #creamos la etiqueta de validacion
    Y_val_gatos = np.zeros((2, val_cats.shape[1]))
    Y_val_gatos[0,:] = 1

    Y_val_perros = np.zeros((2, val_dogs.shape[1]))
    Y_val_perros[1,:] = 1

    Y_val = np.hstack([Y_val_gatos, Y_val_perros])

    #obtenemos asi [1,0]t para gatos y [0,1]t para perros

    return X_train, Y_train, X_val, Y_val

def pinvEcuacionesNormales(X, Y, tol=1e-10):
    if X.size == 0 or Y.size == 0:
        return None

    n, p = X.shape
    Xt = X.T
    # rango estimado con valores singulares
    Sigma = np.linalg.svd(X, compute_uv=False)
    rango = np.sum(Sigma > 1e-15)

    if rango == p and n > p:
        # caso sobredeterminado (más filas que columnas)
        XtX = Xt @ X
        try:
            R = np.linalg.cholesky(XtX)
        except np.linalg.LinAlgError:
            return None
        # resolver R R^T U = X^T → paso a paso
        Z = np.linalg.solve(R, Xt)
        U = np.linalg.solve(R.T, Z)
        W = Y @ U

    elif rango == n and n < p:
        # caso subdeterminado (más columnas que filas)
        XXt = X @ Xt
        try:
            R = np.linalg.cholesky(XXt)
        except np.linalg.LinAlgError:
            return None
        Z = np.linalg.solve(R, X)
        Vt = np.linalg.solve(R.T, Z)
        V = Vt.T
        W = Y @ V

    else:
        # caso cuadrado o rango deficiente
        W = Y @ np.linalg.inv(X)

    return W


def pinvSVD(X, Y):
    if X.size == 0 or Y.size == 0:
        return None
    
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    S_inv = np.zeros_like(S)
    S_inv[S > 1e-15] = 1.0 / S[S > 1e-15]
    pX = (Vt.T * S_inv) @ U.T
    W = Y @ pX
    return W


def pinvGramSchmidt(X, Y):
    if X.size == 0 or Y.size == 0:
        return None
    
    Xt = X.T
    Q, R = np.linalg.qr(Xt)
    Qt = Q.T

    # si R es cuadrada usamos solve, si no, pseudoinversa
    if R.shape[0] == R.shape[1]:
        pXt = np.linalg.solve(R, Qt)
    else:
        pXt = np.linalg.pinv(R) @ Qt

    pX = pXt.T
    W = Y @ pX
    return W


def pinvHouseHolder(X, Y):
    if X.size == 0 or Y.size == 0:
        return None
    
    Xt = X.T
    Q, R = np.linalg.qr(Xt)
    Qt = Q.T

    # mismo manejo robusto
    if R.shape[0] == R.shape[1]:
        pXt = np.linalg.solve(R, Qt)
    else:
        pXt = np.linalg.pinv(R) @ Qt

    pX = pXt.T
    W = Y @ pX
    return W



def erroresTP(A, B, tol=1e-8):
    if A.shape != B.shape:
        return False
    return np.allclose(A, B, atol=tol, rtol=0)


def matricesIgualesTP(A, B, tol=1e-8):
    if A.shape != B.shape:
        return False
    return np.allclose(A, B, atol=tol, rtol=0)


def esPseudoInversa(X, pX, tol=1e-8):
    if X.size == 0 or pX.size == 0:
        return False

    pXX = pX @ X
    XpXX = X @ pXX
    if not np.allclose(X, XpXX, atol=tol):
        return False

    XpX = X @ pX
    pXXpX = pX @ XpX
    if not np.allclose(pXXpX, pX, atol=tol):
        return False

    if not np.allclose(XpX, XpX.T, atol=tol):
        return False
    if not np.allclose(pXX, pXX.T, atol=tol):
        return False

    return True


X_train, Y_train, X_val, Y_val = cargarDataset(carpeta)


import time

# ---------- Función auxiliar para medir tiempos ----------
def medir_tiempo(func, X, Y, repeticiones=1):
    """Devuelve (resultado, tiempo_promedio_segundos)."""
    t0 = time.perf_counter()
    for _ in range(repeticiones):
        resultado = func(X, Y)
    t1 = time.perf_counter()
    return resultado, (t1 - t0) / repeticiones

# ---------- Función para comparar resultados ----------
def diferencia_media(A, B):
    """Devuelve la media del valor absoluto de la diferencia entre dos matrices."""
    if A is None or B is None:
        return np.inf
    if A.shape != B.shape:
        return np.inf
    return np.mean(np.abs(A - B))

# ---------- Lista de funciones a probar ----------
metodos = {
    "Ecuaciones Normales": pinvEcuacionesNormales,
    "SVD": pinvSVD,
    "Gram-Schmidt": pinvGramSchmidt,
    "Householder": pinvHouseHolder
}

# ---------- Evaluamos sobre TRAIN ----------
print("=== Evaluación en X_train / Y_train ===\n")

resultados_train = {}
for nombre, funcion in metodos.items():
    print(f"Probando {nombre}...")
    W, t = medir_tiempo(funcion, X_train, Y_train)
    resultados_train[nombre] = (W, t)
    print(f"Tiempo: {t:.4f} s")
    print()

# ---------- Evaluamos sobre VAL ----------
print("\n=== Evaluación en X_val / Y_val ===\n")

resultados_val = {}
for nombre, funcion in metodos.items():
    print(f"Probando {nombre}...")
    W, t = medir_tiempo(funcion, X_val, Y_val)
    resultados_val[nombre] = (W, t)
    print(f"Tiempo: {t:.4f} s")
    print()

# ---------- Comparación numérica entre métodos ----------
def comparar_todos(resultados):
    nombres = list(resultados.keys())
    print("\n=== Diferencias promedio absolutas entre métodos ===\n")
    for i in range(len(nombres)):
        for j in range(i+1, len(nombres)):
            n1, n2 = nombres[i], nombres[j]
            diff = diferencia_media(resultados[n1][0], resultados[n2][0])
            print(f"{n1:20s} vs {n2:20s} → Δmedio = {diff:.3e}")

print("\n--- TRAIN ---")
comparar_todos(resultados_train)

print("\n--- VAL ---")
comparar_todos(resultados_val)

# ---------- Ranking de tiempos ----------
print("\n=== Ranking de tiempos (train) ===")
for nombre, (_, t) in sorted(resultados_train.items(), key=lambda x: x[1][1]):
    print(f"{nombre:20s}: {t:.4f} s")

print("\n=== Ranking de tiempos (val) ===")
for nombre, (_, t) in sorted(resultados_val.items(), key=lambda x: x[1][1]):
    print(f"{nombre:20s}: {t:.4f} s")

# ===========================================================
# 4) Comparar resultados entre TRAIN y VAL para cada método
# ===========================================================

print("\n=== Comparación entre TRAIN y VAL para cada método ===\n")

def diferencia_media(A, B):
    if A is None or B is None:
        return np.inf
    if A.shape != B.shape:
        return np.inf
    return np.mean(np.abs(A - B))

for nombre in metodos.keys():
    W_train = resultados_train[nombre][0]
    W_val = resultados_val[nombre][0]
    diff = diferencia_media(W_train, W_val)
    print(f"{nombre:20s} → Δmedio(|W_train - W_val|) = {diff:.3e}")
