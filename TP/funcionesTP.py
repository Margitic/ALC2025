import os
import numpy as np
from Modulo import *

carpetaOriginal = os.path.dirname(os.path.abspath(__file__))
carpeta = os.path.join(carpetaOriginal, "cats_and_dogs")
#Primero cargamos los archivos embedidos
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

def QR_con_GSTP(A,tol=1e-12):
    m, n = A.shape
    if esVacia(A):
        return None
    Q = np.zeros((m,n))
    R = np.zeros((n,n))

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = dotProduct(Q[:, i], A[:, j])
            for k in range(m):
                v[k] -= R[i, j] * Q[k, i]
        normaV = norma(v, 2)
        
        if normaV < tol:
            R[j, j] = 0
            Q[:, j] = 0
        else:
            R[j, j] = normaV
            for k in range(n):
                Q[k, j] = v[k] / normaV
    
    return Q, R

"""calculo de variables"""
print("calculamos variables")
X_train, Y_train, X_val, Y_val = cargarDataset(carpeta)
print("variables conseguidas de carpeta")
X_trainT = traspuesta(X_train)
print("transpuesta conseguida")
X_trainX_trainT = multMat(X_train,X_trainT)
print("XXT conseguida")
L, _ = calculaCholesky(X_trainX_trainT)
print("cholesky calculada")
U, S, V = svd_reducida(X_train)
print("USV calculada")
QH, RH = QR_con_HH(X_trainT)
print("QR HH ")
QG, RG = QR_con_GSTP(X_trainT)
print("QR GS")
# asumimos matriz rectangular de rango fila completo
def pinvEcuacionesNormales(X,L,Y):

    Lt = traspuesta(L)
    Z = res_tri_matricial(L, X, inferior= True)
    Vt = res_tri_matricial(Lt, Z, inferior= False)  
    V = traspuesta(Vt)     
    W = multMat(Y,V)
# pense que habia que usar las pseudoinversa pero parece que no
    return W


#lo mejor que pude interpretar del eununciado, pregunte en discord pero nada
#o sea no debe ser asi porque es muy pavo sino, pero bue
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
    

np.savez_compressed('datos_entrenamiento.npz',
                   X_train=X_train,
                   Y_train=Y_train, 
                   X_val=X_val,
                   Y_val=Y_val,
                   L=L,
                   U=U,
                   S=S,
                   V=V,
                   QH=QH,
                   RH=RH,
                   QG=QG,
                   RG=RG)

print("Variables guardadas en 'datos_entrenamiento.npz'")