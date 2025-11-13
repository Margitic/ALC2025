import os
import numpy as np
from Modulo import *

carpetaOriginal = os.path.dirname(os.path.abspath(__file__))
carpeta = os.path.join(carpetaOriginal, "cats_and_dogs")
#Primero cargamos los archivos embedidos
'''def cargarDataset(carpeta):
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
'''
""" seccion de funciones auxiliares para el TP """

def calculaCholesky(A, tol = 1e-10):
    if not esSDP(A,tol):
        return None
    # verificamos que la matris sea simetrica definida positiva para calcular cholesky
    L, D, _ = calculaLDV(A)
    #Factorizacion Cholesky, A = R.Rt, R = L.(D**1/2)
    n = D.shape[0]
    for i in range(n):
        D[i,i] = (D[i,i])**0.5
    R = multMat(L,D)
    Rt = traspuesta(R)

    return R, Rt


# tenemos una funcion para resolver matrices triangulares multiplicadas por un vector
# creamos una version que resuelva para matrices tambien

def res_tri_matricial(A,B, inferior= True):
    if esVacia(A):
        return None
    #chequeamos dimensiones
    n = A.shape[0]
    m = B.shape[1]
    if B.shape[0] != n:
        return None
    #si B es un vector resolvemos como ya teniamos antes
    if m == 1:
        return res_tri(A,B,inferior= inferior)
    X = np.zeros((n,m))
    #iteramos res_tri para resolver la matriz
    for j in range(m):
        X[:,j] = res_tri(A, B[:,j], inferior= inferior)
    
    return X

# Editamos la funcion del labo 1 para que pueda recibir un tol de parametro
def matricesIgualesTP(A,B, tol):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    else:
        return errores(A, B, tol)  

'''def QR_con_GSTP(A, tol=1e-12):
    """
    Descomposición QR por Gram-Schmidt (forma reducida, válida para m < n).
    A: matriz m x n
    Devuelve Q (m x m), R (m x n).
    """
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = dotProduct(Q[:, i], v)
            v -= R[i, j] * Q[:, i]

        normaV = norma(v, 2)
        if normaV < tol: 
            R[j, j] = 0.0
            Q[:, j] = 0.0
        else:
            R[j, j] = normaV
            Q[:, j] = v / normaV

    return Q, R

def QR_con_HHTP(A, tol=1e-12):
    """
    Descomposición QR por reflexiones de Householder (forma reducida).
    Funciona aunque m < n.
    Devuelve Q (m x m), R (m x n).
    """
    m, n = A.shape
    if esVacia(A):
        return None

    R = A.copy().astype('float64')
    Q = identidad(m)

    for k in range(min(m, n)):
        x = R[k:m, k]
        norma_x = norma(x, 2)
        if norma_x < tol:
            continue

        a = -signo(x[0]) * norma_x
        e = identidad(len(x))[:, 0]
        u = x - a * e
        norma_u = norma(u, 2)

        if norma_u > tol:
            u = u / norma_u
            Hk = identidad(m - k) - 2 * outerProduct(u, u)
            H = identidad(m)
            H[k:m, k:m] = Hk

            R = multMat(H, R)
            Q = multMat(Q, H)

    return Q, R
'''
def QR_con_GSTP(A, tol=1e-12):
    """
    Descomposición QR por Gram-Schmidt para matrices rectangulares.
    A: matriz m x n
    Devuelve Q (m x r) y R (r x n) donde r = min(m, n)
    """
    m, n = A.shape
    if esVacia(A):
        return None, None
    
    r = min(m, n)
    Q = np.zeros((m, r))
    R = np.zeros((r, n))
    
    for j in range(r):
        v = A[:, j].copy()
        
        # Ortogonalización respecto a las columnas anteriores
        for i in range(j):
            R[i, j] = dotProduct(Q[:, i], A[:, j])
            # Usar vectorización en lugar de bucle interno
            v = v - R[i, j] * Q[:, i]
        
        normaV = norma(v, 2)
        if normaV < tol:
            R[j, j] = 0.0
            Q[:, j] = np.zeros(m)
        else:
            R[j, j] = normaV
            Q[:, j] = v / normaV
    
    # Calcular elementos restantes de R
    for j in range(r, n):
        for i in range(r):
            R[i, j] = dotProduct(Q[:, i], A[:, j])
    
    return Q, R

def QR_con_HHTP(A, tol=1e-12):
    """
    Descomposición QR por Householder para matrices rectangulares.
    A: matriz m x n
    Devuelve Q (m x m) y R (m x n) para la descomposición completa
    """
    m, n = A.shape
    if esVacia(A):
        return None, None

    R = A.copy().astype('float64')
    Q = identidad(m)

    # Solo necesitamos iterar hasta min(m, n)
    for k in range(min(m, n)):
        x = R[k:m, k]
        norma_x = norma(x, 2)
        if norma_x < tol:
            continue

        a = -signo(x[0]) * norma_x
        e = identidad(len(x))[:, 0]
        u = x - a * e
        norma_u = norma(u, 2)

        if norma_u > tol:
            u = u / norma_u
            Hk = identidad(m - k) - 2 * outerProduct(u, u)
            H = identidad(m)
            H[k:m, k:m] = Hk

            R = multMat(H, R)
            Q = multMat(Q, H)

    return Q, R


# asumimos matriz rectangular de rango fila completo
def pinvEcuacionesNormales(X,L,Y):

    Lt = traspuesta(L)
    Z = res_tri_matricial(L, X, inferior= True)
    Vt = res_tri_matricial(Lt, Z, inferior= False)  
    V = traspuesta(Vt)     
    W = multMat(Y,V)
# pense que habia que usar las pseudoinversa pero parece que no
    return W



#calculamos la pseudo inversa con la descomposicion de vs
def pinvSVD(U, S, V, Y):

    r = len(S)
    pS = np.zeros((r,r))
    for i in range(r):
        if abs(S[i]) > 1e-15:
            pS[i,i] = 1.0 / S[i]

    Ut = traspuesta(U)
    pSUt = multMat(pS,Ut)
    pX = multMat(V, pSUt)

    W = multMat(Y,pX)

    return W

def pinvHouseHolder (Q, R, Y):
    
    #CALCULO pX = Q (Rt)^(-1) => pX Rt = Q => R pXt = Qt(sist de eqs)
    Qt = traspuesta (Q)
    pXt = res_tri_matricial (R, Qt, inferior = False) #False xq R triangular superior
    pX = traspuesta (pXt)
    
    # CALCULO W = Y pX
    W = multMat (Y, pX)
    
    return W

def pinvGramSchmidt (Q, R, Y):
    
    #CALCULO pX = Q (Rt)^(-1) => pX Rt = Q => R pXt = Qt(sist de eqs)
    Qt = traspuesta (Q)
    pXt = res_tri_matricial (R, Qt, inferior = False) #False xq R triangular superior
    pX = traspuesta (pXt)
    
    # CALCULO W = Y pX
    W = multMat (Y, pX)
    
    return W

def esPseudoInversa(X, pX, tol= 1e-8):
    #verifico que no sean nulas
    if esVacia(X) or esVacia(pX):
        return False
    #para que sea pseudo inversa debe cumplir las 4 condiciones
    pXX = multMat(pX,X)
    XpXX = multMat(X, pXX)
    if not matricesIgualesTP(X, XpXX, tol):
        return False
    
    XpX = multMat(X,pX)
    pXXpX = multMat(pX,XpX)
    if not matricesIgualesTP(pXXpX,pX, tol):
        return False
    
    XpXt = traspuesta(XpX)
    if not matricesIgualesTP(XpXt, XpX, tol):
        return False
    
    pXXt = traspuesta(pXX)
    if not matricesIgualesTP(pXXt, pXX, tol):
        return False
    
    return True


'''"""calculo de variables"""
print("calculamos variables")
X_train, Y_train, X_val, Y_val = cargarDataset(carpeta)
print("variables conseguidas de carpeta")
X_trainT = traspuesta(X_train)
print("transpuesta conseguida")
X_trainX_trainT = multMat(X_train,X_trainT)
print("XXT conseguida")
L, _ = calculaCholesky(X_trainX_trainT)
print("cholesky calculada")

np.savez_compressed('datos_entrenamientoHastaCholesky.npz',
                   X_train=X_train,
                   Y_train=Y_train, 
                   X_val=X_val,
                   Y_val=Y_val,
                   L=L)

print("Variables guardadas en 'datos_entrenamientoHastaCholesky.npz'")
'''

def cargarDataset(carpeta, subset_size=None):
    # ubicados los archivos usando os
    ruta_train_cats = os.path.join(carpeta, 'train', 'cats', 'efficientnet_b3_embeddings.npy')
    ruta_train_dogs = os.path.join(carpeta, 'train', 'dogs', 'efficientnet_b3_embeddings.npy')
    ruta_val_cats = os.path.join(carpeta, 'val', 'cats', 'efficientnet_b3_embeddings.npy')
    ruta_val_dogs = os.path.join(carpeta, 'val', 'dogs', 'efficientnet_b3_embeddings.npy')

    # cargamos los archivos usando np.load
    train_cats = np.load(ruta_train_cats)
    train_dogs = np.load(ruta_train_dogs)
    val_cats = np.load(ruta_val_cats)
    val_dogs = np.load(ruta_val_dogs)

    # Si se especifica un tamaño de subconjunto, tomamos solo una parte
    if subset_size is not None:
        # Para entrenamiento: tomamos subset_size de gatos y subset_size de perros
        train_cats = train_cats[:, :subset_size]
        train_dogs = train_dogs[:, :subset_size]
        
        # Para validación: tomamos subset_size de gatos y subset_size de perros
        val_size = min(subset_size, val_cats.shape[1], val_dogs.shape[1])
        val_cats = val_cats[:, :val_size]
        val_dogs = val_dogs[:, :val_size]

    # concatenamos para crear las variables
    X_train = np.hstack([train_cats, train_dogs])
    X_val = np.hstack([val_cats, val_dogs])

    # creamos la etiqueta de entrenamiento
    Y_train_gatos = np.zeros((2, train_cats.shape[1]))
    Y_train_gatos[0,:] = 1

    Y_train_perros = np.zeros((2, train_dogs.shape[1]))
    Y_train_perros[1,:] = 1

    Y_train = np.hstack([Y_train_gatos, Y_train_perros])

    # creamos la etiqueta de validacion
    Y_val_gatos = np.zeros((2, val_cats.shape[1]))
    Y_val_gatos[0,:] = 1

    Y_val_perros = np.zeros((2, val_dogs.shape[1]))
    Y_val_perros[1,:] = 1

    Y_val = np.hstack([Y_val_gatos, Y_val_perros])

    return X_train, Y_train, X_val, Y_val

# Para pruebas rápidas con solo 50 ejemplos por categoría
# Para pruebas rápidas
X_train_small, Y_train_small, X_val_small, Y_val_small = cargarDataset(carpeta, subset_size=100)

print(f"X_train shape: {X_train_small.shape}")  # (1536, 200)
print(f"X_val shape: {X_val_small.shape}")      # (1536, 200)

X_train_smallT = traspuesta(X_train_small)
print(f"Dimensiones de X_train_smallT: {X_train_smallT.shape}")  # (200, 1536)

# Probar QR corregido
print("=== Gram-Schmidt Corregido ===")
QG, RG = QR_con_GSTP(X_train_smallT)
print(f"Q shape: {QG.shape}")  # (200, 200)
print(f"R shape: {RG.shape}")  # (200, 1536)

print("\n=== Householder Corregido ===")
QH, RH = QR_con_HHTP(X_train_smallT)
print(f"Q shape: {QH.shape}")  # (200, 200)
print(f"R shape: {RH.shape}")  # (200, 1536)

# Probar pseudo-inversas
print("\n=== Probando pseudo-inversas ===")
W_gs = pinvGramSchmidt(QG, RG, Y_train_small)
W_hh = pinvHouseHolder(QH, RH, Y_train_small)

print(f"W Gram-Schmidt shape: {W_gs.shape}")  # (2, 1536)
print(f"W Householder shape: {W_hh.shape}")   # (2, 1536)
