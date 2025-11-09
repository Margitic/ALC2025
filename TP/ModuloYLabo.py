import numpy as np


"Funciones auxiliares"

def esVacia (A):
    m = A.shape[0]
    n = A.shape[1]
    if m == 0 or n == 0:
        return True
    else:
        return False

def vecVacio (v):
    if len(v) == 0:
        return True
    else:
        return False

def auxNuevaMatriz(r, c):
    return np.array([[0 for _ in range(c)] for _ in range(r)], dtype=np.float64)

def identidad(n):
    I = np.zeros((n,n))
    for i in range(n):
        I[i,i] = 1

    return I

def fila(A, r):
    _, c = A.shape
    v = np.array([0 for _ in range(c)])
    for i in range(c):
        v[i] = A[r][i]
    return v

def columna(A, c):
    r, _ = A.shape
    v = np.array([0 for _ in range(r)])
    for i in range(r):
        v[i] = A[i][c]
    return v

def dotProduct(a, b):
    suma = 0
    for i in range(len(a)):
        suma += a[i] * b[i]
    return suma

def modulo(x):         
    xm = []
    for i in range(len(x)):
        xm.append(abs(x[i]))
    return xm

def traspuesta(A):
  n, m = A.shape
  res = np.zeros((m,n))

  for i in range(m):
    for j in range(n):
      res[i,j] = A[j, i]

  return res

def sumaFilasAbs(A):
    res = []
    for i in range(len(A)):
        c = 0
        for elem in A[i]:
            c += abs(elem)
        res.append(c)
    return res
    
def sumaColumnaAbs(A):
    return sumaFilasAbs(traspuesta(A))

def multMatVec(A,x):
    res = []
    for i in range(len(A)):
        v = 0
        for j in range(len(A[i])):
            v += x[j]*A[i][j]
        res.append(v)
    return np.array(res)

def multMat(A,B):
    m = len(A)      
    p = len(A[0])      
    r = len(B)        
    n = len(B[0])       
    if p != r:
        return None
    C = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            suma = 0.0
            for k in range(p):
                suma += A[i][k] * B[k][j]
            C[i, j] = suma
    return C

def outerProduct(v,u):
    m = len(v)
    n = len(u)
    A = np.zeros((m,n))
    for i in range(m):
        for j in range(n):
            A[i,j]=v[i]*u[j]
    return A

def signo(x):
  res = 1
  if x < 0:
    res = -1

  return res

def esSimetrica(A, tol):
    n, m = A.shape
    if n != m:
        return False
    T = traspuesta(A)
    for i in range(n):
        for j in range(m):
            if np.abs(A[i, j] - T[i, j]) > tol:
                return False
    return True

"  labo 1  "

e = (10**(-15))/2

def error(x,y):
    return abs(x -y)

def error_relativo(x,y):
    return error(x,y)/abs(x)

def errores(A,B):
    if esVacia(A) or esVacia(B):
        return False
    for i in range(len(A)):
        for j in range(len(A[i])):
            if error(A[i][j],B[i][j]) > e:
                return False
    return True

def matricesIguales(A,B):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    else:
        return errores(A, B)
    
" labo 2 "

def rota ( theta ):
    return np.array([[np.cos(theta), np.sin(theta) * -1], [np.sin(theta), np.cos(theta)]])

def escala(s):
    n = len(s)
    if n == 0: #Si el vec es vacio
        return np.array([[]])
    A = auxNuevaMatriz(n, n)
    for i in range(n):
        A[i][i] = s[i]
    return A

def rota_y_escala(theta ,s):
    return multMat(escala(s), rota(theta))

def afin(theta,s,b):
    rs = rota_y_escala(theta, s)
    T = auxNuevaMatriz(3,3)

    T[0][0] = rs[0][0]
    T[0][1] = rs[0][1]
    T[0][2] = b[0]

    T[1][0] = rs[1][0]
    T[1][1] = rs[1][1]
    T[1][2] = b[1]
    

    T[2][2] = 1

    return T

def trans_afin(v,theta,s,b):
    v_ = [v[0], v[1], float(1)]
    v_ = multMatVec(afin(theta, s, b), v_)

    return [v_[0], v_[1]]

"  labo 3  "

def norma(x,p):
    if vecVacio(x):
        return 0 #No se que devolver cuando es vacio :)
    res = 0
    if p == 'inf':
        return max(modulo(x))
    else:
        for i in range(len(x)):
            res += abs(x[i])**p
    return res**(1/p)

def normaliza(X,p):
    if vecVacio(X):
        return []
    res = []
    for i in range(len(X)):
        res.append(X[i]/norma(X[i],p))
    return res


def normaMatMC(A, q, p, Np):
    if esVacia(A):
        return 0, None
    maxNorma = 0
    maxVector = None
        
    for _ in range(Np):
        x_random = np.random.randn(len(A[0]))
        x_normalizado = x_random / norma(x_random, p)       
        
        Ax = multMatVec(A,x_normalizado)
        actual = norma(Ax,q)
        if actual > maxNorma:
            maxNorma = actual
            maxVector = x_normalizado
            
    return maxNorma, maxVector

    
def normaExacta(A, p=[1,'inf']):
    if esVacia(A):
        return 0
    if p == 1:
        return max(sumaColumnaAbs(A))
    elif p == 'inf':
        return max(sumaFilasAbs(A))
        
    
def condMC(A,p, Np):
    if esVacia(A):
        return 0
    normaA = normaMatMC(A, p, p, Np)
    normaInversa = normaMatMC(inversa(A), p, p, Np)
    return normaA[0]*normaInversa[0] 


def condExacta(A,p):
    return normaExacta(A,p)*normaExacta(inversa(A),p)

" labo 4 "

def calculaLU(A):
    cantOP = 0
    if A is None:
        return None, None, cantOP
    m = len(A)
    n = len(A[0])
    Ac = A.copy().astype('float64')

    if m != n or esVacia(A):
        return None, None, cantOP
    for c in range(m-1):
        pivot = Ac[c,c]
        if abs(pivot) < 1e-12:
            return None, None, 0
        for f in range(c+1, n):
            coef = Ac[f,c]/ pivot
            Ac[f,c] = coef
            cantOP +=1

            for k in range(c+1,n):
                Ac[f,k] = Ac[f,k] -coef * Ac[c,k]
                cantOP +=2

    for i in range(n):
        if abs(Ac[i,i]) < 1e-12:
            return None, None, 0
    
    L = np.zeros((n,n))
    U = np.zeros((n,n))

    for i in range(n):
        for j in range(n):
            if i > j:
                L[i,j] = Ac[i,j]
            elif i == j:
                L[i,j] = 1
                U[i,j] = Ac[i,j]
            else:
                U[i,j] = Ac[i,j]

    return L, U, cantOP

def res_tri(L, b, inferior=True):
    if vecVacio(b) or esVacia(L):
        return None
    n = len(b)
    x = np.zeros(n)
    
    if inferior:
        for i in range(n):
            suma = 0
            for j in range(i):
                suma += L[i,j] * x[j]
            x[i] = (b[i] - suma) / L[i,i]
    else: 
        for i in range(n-1, -1, -1):
            suma = 0
            for j in range(i+1, n):
                suma += L[i,j] * x[j]
            x[i] = (b[i] - suma) / L[i,i]
    
    return x

def inversa(A):
    L, U, _ = calculaLU(A)
    if L is None:
        return None
        
    n = len(A)
    Ai = np.zeros((n, n))
    
    for j in range(n):
        b = np.zeros(n)
        b[j] = 1
        y = res_tri(L, b, inferior=True)
        x = res_tri(U, y, inferior=False)
        for i in range(n):
            Ai[i,j] = x[i]
    
    return Ai

def calculaLDV(A):
    L, U, opLU = calculaLU(A) #ACA SE INCLUYE SI A ES VACIO
    if L is None:
        return None, None, None, opLU
        
    n = U.shape[0]
    D = np.zeros((n, n))
    V = np.zeros((n, n))
    
    for i in range(n):
        D[i,i] = U[i,i]
        for j in range(i, n):
            if abs(U[i,i]) > 1e-12:
                V[i,j] = U[i,j] / U[i,i]
            else:
                V[i,j] = 0
    
    return L, D, V

def esSDP(A, atol=1e-10):

    if esVacia(A):
        return False
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            if abs(A[i,j] - A[j,i]) > atol:
                return False
    
    result = calculaLDV(A)
    if result[0] is None:
        return False
    
    L, D, V = result
    
    for i in range(n):
        if D[i,i] <= atol:
            return False
            
    return True


" labo 5 "

def QR_con_GS(A,tol=1e-12,retorna_nops=False):
    m = len(A)
    n = len(A[0])
    if m != n or esVacia(A):
        return None
    Q = np.zeros((n,n))
    R = np.zeros((n,n))

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = dotProduct(Q[:, i], A[:, j])
            for k in range(n):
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


def QR_con_HH(A,tol=1e-12):
    """
    A una matriz de m x n (m>=n)
    tol la tolerancia con la que se filtran elementos nulos en R
    retorna matrices Q y R calculadas con reflexiones de Householder
    Si la matriz A no cumple m>=n, debe retornar None
    """
    m, n = A.shape

    if m < n or esVacia(A):
      return None

    R = A.copy().astype('float64')
    Q = identidad(m)

    for k in range(n):
      x = R[k:m, k]
      norma_x = norma(x, 2)

      if norma_x < tol:
        continue

      a = -signo(x[0])*norma_x                 # vector de HH u
      e = identidad(len(x))[:,0]
      u = x - a * e
      norma_u = norma(u, 2)

      if norma_u > tol:
        u = u / norma_u
        Hk = identidad(m-k) - 2*outerProduct(u, u)
        H = identidad(m)
        H[k:m, k:m] = Hk

        R = multMat(H, R)
        Q = multMat(Q, H)  #como H es HH es simétrica por lo tanto H = H^t

    return Q, R


def calculaQR(A, metodo='RH', tol=1e-12):
    if metodo == 'GS':
        return QR_con_GS(A, tol)
    elif metodo == 'RH':
        return QR_con_HH(A, tol)
    else:
        return None

" labo 6 "

def tl(A,tol, v):
    res = None
    w = multMatVec(A,v)
    norma_w = norma(w, 2)

    if norma_w > tol:
        res = w / norma_w
    else:
        res = np.array([0.0]*len(w)) # esto sería un vector nulo ¿?

    return res

def metpot2k (A, tol =1e-15,K=1000) : # matrices cuadradas
    if esVacia(A):
        return None
    n = A.shape[0]
    v = np.random.randn(n)
    w = tl(A,tol, tl(A, tol, v))
    e = dotProduct(w, v)                                      #mide convergencia (e ~ 1 si w y v tienen la misma dirección)
    k = 0

    while np.abs(e - 1) > tol and k < K:
        v = w
        w = tl(A,tol, tl(A, tol, v))
        e = dotProduct(w, v)
        k += 1

    lambda_ = dotProduct(w, multMatVec(A, w))                         # autovalor dominante

    return w , lambda_, k                                            #no se si se devuelve v o w ...

def diagRH (A, tol=1e-15,K=1000) :
    if esVacia(A):
        return None, None
    n = A.shape[0]

    if not(esSimetrica(A,tol)):
        return None

    v1, lambda1, _ = metpot2k(A, tol, K)
    e1 = identidad(len(v1))[:,0]

    if norma(e1-v1, 2) > tol:
        Hv1 = identidad(n) - (2*outerProduct(e1-v1, e1 -v1))/ norma(e1-v1, 2) ** 2
    else:
        Hv1 = identidad(n)                        # no se necesita reflexión al parecer ¿?

    if n == 2:                                  # caso base
        S = Hv1
        D = multMat(Hv1, multMat(A, Hv1))       # pues H es simetrica al ser HH =>  H = H^t

    else:

        B = multMat(Hv1, multMat(A, Hv1))
        C = B[1:n, 1:n]
        filas = C.shape[0]
        for i in range(filas):                  #esto elimina errores de redondeo que nos hacia perder matrices simetricas
            for j in range(i+1, filas):
              v = 0.5 * (C[i, j] + C[j, i])
              C[i, j] = v
              C[j, i] = v
        S_tilde, D_tilde = diagRH(C, tol, K)

        D = np.zeros((n, n))
        D[0, 0] = lambda1
        D[1:, 1:] = D_tilde

        aux = identidad(n)
        aux[1:, 1:] = S_tilde
        S = multMat(Hv1, aux)


    return S, D



" labo 7"

def transiciones_al_azar_continuas(n):
    A = np.random.rand(n,n)
    for j in range(n):
        c = A[:,j]
        A[:,j] = c / c.sum()
    return A

def transiciones_al_azar_uniformes(n,thres):
    A = np.random.rand(n,n)
    mask = A < thres
    A = np.where(mask,1.0,0.0)
    for j in range(n):
        c = A[:,j].sum()
        if c > 0:
            A[:,j] = A[:,j] / c
        else:
            A[:,j] = 1.0 / n
    return A

def nucleo(A,tol=1e-15):
    if esVacia(A):
        return None
    T = traspuesta(A)
    ATA = multMat(T,A)
    avecs, avals = diagRH(ATA)

    indice_nucleo = []                 # busco en que indice estan los avec con aval de modulo < tol
    for i in range(avals.shape[0]):
        lambda_i = avals[i,i]
        if np.abs(lambda_i) < tol:
            indice_nucleo.append(i)

    n = A.shape[1]
    k = len(indice_nucleo)

    if k == 0:
        Nucleo = np.zeros((0,n))   # o vacío idk
    else:
        Nucleo = np.zeros((n,k))

    for i, indice_Avec in enumerate(indice_nucleo):  #cada columna de nucleo es el avec que le corresponde a cada índice
        Nucleo[:, i] = avecs[:, indice_Avec]

    return Nucleo

def crea_rala(listado,m_filas,n_columnas,tol=1e-15):
    rala = {}
    if len(listado) ==0:
        return rala, (m_filas,n_columnas)
    for indice in range(len(listado[2])):
       i = listado[0][indice]
       j = listado[1][indice]
       valor = listado[2][indice]

       if abs(valor) > tol:
          rala[(i,j)] = valor
    
    return rala, (m_filas, n_columnas)


def multiplica_rala_vector(A,v):
    diccionario, (m, n) = A
    w = np.zeros(m)
    if n != len(v):
       return None

    for (i, j), value in diccionario.items():
            w[i] += value * v[j]
    return w

" labo 8"

def svd_reducida(A, k="max", tol=1e-15):
    m = len(A)
    n = len(A[0])
    if esVacia(A):
        return np.zeros((m, 0)), np.array([]), np.zeros((n, 0))

    AT = traspuesta(A)

    if m >= n:
        M = multMat(AT, A)    
    else:
        M = multMat(A, AT)     

    diag = diagRH(M, tol)
    if diag is None:
        return None, None, None
    S, D = diag

    vals = []
    vecs = []
    for i in range(len(D)):
        if np.abs(D[i][i]) > tol:
            sigma = D[i][i]**0.5
            vals.append(sigma)
            vecs.append([S[j][i] for j in range(len(S))])


    pares = sorted(zip(vals, vecs), key=lambda x: -x[0]) # ni idea, aca me ayude
    vals = [p[0] for p in pares]
    vecs = [p[1] for p in pares]


    if k != "max":
        vals = vals[:k]
        vecs = vecs[:k]
        
    Sigma = np.array(vals)
    r = len(Sigma)
    if r == 0:
        return np.zeros((m, 0)), np.array([]), np.zeros((n, 0))

    if m >= n:

        V = np.zeros((n, r))
        for j in range(r):
            for i in range(n):
                V[i][j] = vecs[j][i]

        B = multMat(A, V)
        Q, _ = QR_con_HH(B, tol)
        U = Q[:, :r]
    else:

        U = np.zeros((m, r))
        for j in range(r):
            for i in range(m):
                U[i][j] = vecs[j][i]
        B = multMat(AT, U)
        Q, _ = QR_con_HH(B, tol)
        V = Q[:, :r]

    return U, Sigma, V


########## funciones del tp

import os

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


def calculaCholesky(A, tol = 1e-10):
    if not esSDP(A,tol):
        return None
    # verificamos que la matris sea simetrica definida positiva para calcular cholesky
    L, D, _, _ = calculaLDV(A)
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
        return res_tri(A,B,inferior= True)
    X = np.zeros((n,m))
    #iteramos res_tri para resolver la matriz
    for j in range(m):
        X[:,j] = res_tri(A, B[:,j], inferior= inferior)
    
    return X
    

def pinvEcuacionesNormales(X,Y):
    if esVacia(X) or vecVacio(Y):
        return None
    n, p = X.shape
    m = Y.shape[0]
    Xt = traspuesta(X)
    #separamos en los casos dados por el algoritmo
    _, Sigma, _ = svd_reducida(X, k="max", tol=1e-15)
    # sabemos que el rango de una matriz es igual a la 
    #cantidad de valores singulares no nulos que tiene su svd
    rango = 0
    for s in range(len(Sigma)):
        if Sigma[s] > 1e-15:
            rango += 1

    if rango == p and n > p:
        XtX = multMat(Xt,X)
        # pX = multMat(inversa(XtX), Xt)
        R, Rt = calculaCholesky(XtX, tol = 1e-10)
        Z = res_tri_matricial(R, Xt, inferior= True)
        U = res_tri_matricial(Rt, Z, inferior= False)
        W = multMat(Y,U)

    elif rango == n and n < p:
        XXt = multMat(X,Xt)
        # pX = multMat(Xt, inversa(XXt))
        R, Rt = calculaCholesky(XXt, tol = 1e-10)
        Z = res_tri_matricial(R, X, inferior= True)
        Vt = res_tri_matricial(Rt, Z, inferior= False)  
        V = traspuesta(Vt)     
        W = multMat(Y,V)
    else:
        # pX = inversa(X)
        W = multMat(Y, inversa(X))
# pense que habia que usar las pseudoinversa pero parece que no
    return W


#lo mejor que pude interpretar del eununciado, pregunte en discord pero nada
#o sea no debe ser asi porque es muy pavo sino, pero bue
#calculamos la pseudo inversa con la descomposicion de vs
def pinvSVD(X, Y):
    if esVacia(X) or vecVacio(Y):
        return None
    
    U, S, V = svd_reducida(X, k="max", tol=1e-15)
    r = S.shape
    pS = np.zeros((r,r))
    for i in range(r):
        if abs(S[i]) > 1e-15:
            pS[i,i] = 1/S[i]

    Ut = traspuesta(U)
    pSUt = multMat(pS,Ut)
    pX = multMat(V, pSUt)

    W = multMat(Y,pX)

    return W

def pinvHouseHolder (X, Y):
    if esVacia(X) or vecVacio(Y):
        return None
    
    #QR de Xt
    Xt = traspuesta (X) #segun el enunciado entendi que esto era asi :)
    Q, R = QR_con_HH (Xt)
    
    #CALCULO pX = Q (Rt)^(-1) => pX Rt = Q => R pXt = Qt(sist de eqs)
    Qt = traspuesta (Q)
    pXt = res_tri_matricial (R, Qt, inferior = False) #False xq R triangular superior
    pX = traspuesta (pXt)
    
    # CALCULO W = Y pX
    W = multMat (Y, pX)
    
    return W

def pinvGramSchmidt (X, Y):
    if esVacia(X) or vecVacio(Y):
        return None
    
    #QR de Xt
    Xt = traspuesta (X) #segun el enunciado entendi que esto era asi :)
    Q, R = QR_con_GS (Xt)
    
    #CALCULO pX = Q (Rt)^(-1) => pX Rt = Q => R pXt = Qt(sist de eqs)
    Qt = traspuesta (Q)
    pXt = res_tri_matricial (R, Qt, inferior = False) #False xq R triangular superior
    pX = traspuesta (pXt)
    
    # CALCULO W = Y pX
    W = multMat (Y, pX)
    
    return W



# medio embole por como tuvimos que definir las funciones del labo 1
# con tol por fuera
#editamos las funciones que ya teniamos para incluir un tol variable

def erroresTP(A,B,tol):
    if esVacia(A) or esVacia(B):
        return False
    for i in range(len(A)):
        for j in range(len(A[i])):
            if error(A[i][j],B[i][j]) > tol:
                return False
    return True

def matricesIgualesTP(A,B, tol):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    else:
        return erroresTP(A, B, tol)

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
    



