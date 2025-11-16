import numpy as np 
from alc import esVacia, traspuesta, diagRH,multMat

def svd_reducida(A, k="max", tol=1e-15):
    """
    Calcula la SVD reducida de una matriz A = U Σ Vᵀ
    
    Parámetros:
    A: matriz de m x n
    k: número de componentes a mantener ("max" para todas)
    tol: tolerancia para valores singulares cero
    
    Retorna:
    U: matriz m x k con columnas ortonormales
    S: vector de k valores singulares (diagonal de Σ)
    V: matriz n x k con columnas ortonormales
    """
    
    m, n = A.shape
    
    if esVacia(A):
        return np.zeros((m, 0)), np.array([]), np.zeros((n, 0))

    AT = traspuesta(A)
    
    #para ahorrar trabajar con matrices innecesariamente grandes chequeamos dimensiones
    if m >= n:
        M = multMat(AT, A)
        tamaño = n
    else:
        M = multMat(A, AT)
        tamaño = m

    # diagonalizamos para obtener autovalores y autovectores
    autovectores, autovalores = diagRH(M, tol)
    if autovectores is None:
        return None, None, None

    # extraemos los valores singulares (raíz de autovalores positivos)
    valores_singulares = []
    indices_validos = []
    
    for i in range(tamaño):
        autovalor = autovalores[i, i]
        if autovalor > tol:  
            valores_singulares.append(np.sqrt(autovalor))
            indices_validos.append(i)
    
    r = len(valores_singulares)  # el rango es igual a la cant de valores singulares
    
    # nos fijamos si hay truncamiento 
    if k != "max" and k < r:
        r = k
        valores_singulares = valores_singulares[:k]
        indices_validos = indices_validos[:k]
    
    if r == 0:
        return np.zeros((m, 0)), np.array([]), np.zeros((n, 0))

    S = np.array(valores_singulares)

   
    if m >= n :
        # calculamos primero V cuyas columnas corresponden a los autovectores de autovalor no nulo de AᵀA
        V = autovectores[:, indices_validos]
        
        # encontramos Û haciendo A V̂ = B = Û Σ̂. 
        B = multMat(A, V) 
        
        # normalizamos cada columna de B dividiendo por el valor singular correspondiente
        U = np.zeros((m, r))
        for j in range(r):
            U[:, j] = B[:, j] / S[j] 
                
    else:
        # calculamos primero U
        U = autovectores[:, indices_validos]
        
        # V = Aᵀ @ U @ Σ⁻¹
        B = multMat(AT, U)
        
        # las columnas de V son las columnas de B normalizadas (dividimos por el valor singular)
        ### puede ser que haya erro númerico y se tenga que usar norma 2 algo asi (matématicamente es correcto con lo de sigma_i)
        V = np.zeros((n, r))
        for j in range(r):
            V[:, j] = B[:, j] / S[j]  

    return U, S, V

# Tests L08

    
# Matrices al azar
def genera_matriz_para_test(m,n=2,tam_nucleo=0):
    if tam_nucleo == 0:
        A = np.random.random((m,n))
    else:
        A = np.random.random((m,tam_nucleo))
        A = np.hstack([A,A])
    return(A)

def test_svd_reducida_mn(A,tol=1e-15):
    m,n = A.shape
    hU,hS,hV = svd_reducida(A,tol=tol)
    nU,nS,nVT = np.linalg.svd(A)
    r = len(hS)+1
    assert np.all(np.abs(np.abs(np.diag(hU.T @ nU))-1)<10**r*tol), 'Revisar calculo de hat U en ' + str((m,n))
    assert np.all(np.abs(np.abs(np.diag(nVT @ hV))-1)<10**r*tol), 'Revisar calculo de hat V en ' + str((m,n))
    assert len(hS) == len(nS[np.abs(nS)>tol]), 'Hay cantidades distintas de valores singulares en ' + str((m,n))
    assert np.all(np.abs(hS-nS[np.abs(nS)>tol])<10**r*tol), 'Hay diferencias en los valores singulares en ' + str((m,n))

for m in [2,5,10,20]:
    for n in [2,5,10,20]:
        for _ in range(10):
            A = genera_matriz_para_test(m,n)
            test_svd_reducida_mn(A)


# Matrices con nucleo

m = 12
for tam_nucleo in [2,4,6]:
    for _ in range(10):
        A = genera_matriz_para_test(m,tam_nucleo=tam_nucleo)
        test_svd_reducida_mn(A)

# Tamaños de las reducidas
A = np.random.random((8,6))
for k in [1,3,5]:
    hU,hS,hV = svd_reducida(A,k=k)
    assert hU.shape[0] == A.shape[0], 'Dimensiones de hU incorrectas (caso a)'
    assert hV.shape[0] == A.shape[1], 'Dimensiones de hV incorrectas(caso a)'
    assert hU.shape[1] == k, 'Dimensiones de hU incorrectas (caso a)'
    assert hV.shape[1] == k, 'Dimensiones de hV incorrectas(caso a)'
    assert len(hS) == k, 'Tamaño de hS incorrecto'

print("corrió todo")