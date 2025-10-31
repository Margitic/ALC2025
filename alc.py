import numpy as np


"Funciones auxiliares"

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
    U = []
    for i in range(len(A[0])):
        fila = []
        for j in range(len(A)):
            fila.append(A[j][i])
        U.append(fila)
    return U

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

def esSimetrica(A, tol=1e-10):
    n = len(A)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i,j] - A[j,i]) > tol:
                return False
    return True

"  labo 1  "

e = (10**(-15))/2

def error(x,y):
    return abs(x -y)

def error_relativo(x,y):
    return error(x,y)/abs(x)

def errores(A,B):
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
    res = 0
    if p == 'inf':
        return max(modulo(x))
    else:
        for i in range(len(x)):
            res += abs(x[i])**p
    return res**(1/p)

def normaliza(X,p):
    res = []
    for i in range(len(X)):
        res.append(X[i]/norma(X[i],p))
    return res


def normaMatMC(A, q, p, Np):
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
    if p == 1:
        return max(sumaColumnaAbs(A))
    elif p == 'inf':
        return max(sumaFilasAbs(A))
        
    
def condMC(A,p, Np):
    normaA = normaMatMC(A, p, p, Np)
    normaInversa = normaMatMC(inversa(A), p, p, Np)
    return normaA[0]*normaInversa[0] 


def condExacta(A,p):
    return normaExacta(A,p)*normaExacta(inversa(A),p)

" labo 4 "

def calculaLU(A):
    cantOP = 0
    m = len(A)
    n = len(A[0])
    Ac = A.copy().astype('float64')

    if m != n:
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
    L, U, opLU = calculaLU(A)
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
    
    return L, D, V, opLU

def esSDP(A, atol=1e-10):
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            if abs(A[i,j] - A[j,i]) > atol:
                return False
    
    result = calculaLDV(A)
    if result[0] is None:
        return False
    
    L, D, V, _ = result
    
    for i in range(n):
        if D[i,i] <= atol:
            return False
            
    return True


" labo 5 "

def QR_con_GS(A,tol=1e-12,retorna_nops=False):
    m = len(A)
    n = len(A[0])
    if m != n:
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

    if m < n:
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
def metpot2k(A,tol=1e-15,K=1000):
  n = len(A)
  v = np.random.randn(n)
  v = v / norma(v,2)
  vt = multMatVec(A,v)
  vt = vt / norma(vt,2)
  e = dotProduct(v,vt)
  k = 0
  while abs(e-1) > tol and k < K:
     v = vt.copy()
     vt = multMatVec(A,v)
     vt = vt / norma(vt,2)
     e = dotProduct(v,vt)
     k += 1
  Av = multMatVec(A,vt)
  autovalor = dotProduct(vt,Av)
  return v, autovalor, k

def diagRH(A, tol=1e-15, K=1000):
    """
    Diagonalización de matrices simétricas usando reflectores de Householder
    Implementación recursiva basada en el algoritmo del laboratorio 06
    """
    # Verificar que la matriz es simétrica
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i,j] - A[j,i]) > 1e-10:
                return None
    
    # Caso base: matriz 1x1
    if n == 1:
        return np.eye(1), A
    
    # Paso 1: Encontrar el autovector dominante usando metpot2k
    v1, lambda1, _ = metpot2k(A, tol, K)
    
    # Paso 2: Construir el reflector de Householder
    e1 = np.zeros(n)
    e1[0] = 1.0
    
    # Calcular el vector para el reflector (versión estable)
    u = v1.copy()
    if u[0] >= 0:
        u = u + np.linalg.norm(u) * e1
    else:
        u = u - np.linalg.norm(u) * e1
    
    u_norm = np.linalg.norm(u)
    
    if u_norm < 1e-12:
        H = np.eye(n)
    else:
        u = u / u_norm
        # Construir H = I - 2*u*u^T
        H = np.eye(n) - 2 * np.outer(u, u)
    
    # Paso 3: Aplicar transformación de similitud B = H * A * H^T
    H_T = H.T
    B = H @ A @ H_T
    
    # Extraer la submatriz A_red (eliminando primera fila y columna)
    A_red = B[1:, 1:]
    
    # Paso 4: Llamada recursiva para diagonalizar A_red
    S_red, D_red = diagRH(A_red, tol, K)
    
    # Paso 5: Construir las matrices completas
    # Matriz de autovectores completa
    S_completa = np.eye(n)
    S_completa[1:, 1:] = S_red
    
    # Aplicar la transformación de Householder acumulada
    S_final = H_T @ S_completa
    
    # Matriz diagonal completa
    D_completa = np.zeros((n, n))
    D_completa[0, 0] = lambda1  # Primer autovalor
    
    # Insertar autovalores de la submatriz reducida
    for i in range(n-1):
        D_completa[i+1, i+1] = D_red[i, i]
    
    return S_final, D_completa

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

def svd_reducida(A, k="max", tol=1e-15):
    m = len(A)
    n = len(A[0])
    if m == 0 or n == 0:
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
        if D[i][i] > tol:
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
# dejo los tests solo por si queres chequear


def sonIguales(x,y,atol=1e-08):
  return np.allclose(error(x,y),0,atol=atol)

assert(not sonIguales(1,1.1))
assert(sonIguales(1,1 + np.finfo('float64').eps))
assert(not sonIguales(1,1 + np.finfo('float32').eps))
assert(not sonIguales(np.float16(1),np.float16(1) + np.finfo('float32').eps))
assert(sonIguales(np.float16(1),np.float16(1) + np.finfo('float16').eps,atol=1e-3))

assert(np.allclose(error_relativo(1,1.1),0.1))
assert(np.allclose(error_relativo(2,1),0.5))
assert(np.allclose(error_relativo(-1,-1),0))
assert(np.allclose(error_relativo(1,-1),2))

assert(matricesIguales(np.diag([1,1]),np.eye(2)))
assert(matricesIguales(np.linalg.inv(np.array([[1,2],[3,4]]))@np.array([[1,2],[3,4]]),np.eye(2)))
assert(not matricesIguales(np.array([[1,2],[3,4]]).T,np.array([[1,2],[3,4]])))

# Tests para rota
assert np.allclose(rota(0), np.eye(2))
assert np.allclose(rota(np.pi / 2), np.array([[0, -1], [1, 0]]))
assert np.allclose(rota(np.pi), np.array([[-1, 0], [0, -1]]))

# Tests para escala
assert np.allclose(escala([2, 3]), np.array([[2, 0], [0, 3]]))
assert np.allclose(escala([1, 1, 1]), np.eye(3))
assert np.allclose(escala([0.5, 0.25]), np.array([[0.5, 0], [0, 0.25]]))

# Tests para rota_yescala
assert np.allclose(rota_y_escala(0, [2, 3]), np.array([[2, 0], [0, 3]]))
assert np.allclose(rota_y_escala(np.pi / 2, [1, 1]), np.array([[0, -1], [1, 0]]))
assert np.allclose(rota_y_escala(np.pi, [2, 2]), np.array([[-2, 0], [0, -2]]))

# Tests para afin
assert np.allclose(
    afin(0, [1, 1], [1, 2]),
    np.array([
        [1, 0, 1],
        [0, 1, 2],
        [0, 0, 1]
    ])
)

assert np.allclose(
    afin(np.pi / 2, [1, 1], [0, 0]),
    np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1]
    ])
)

assert np.allclose(
    afin(0, [2, 3], [1, 1]),
    np.array([
        [2, 0, 1],
        [0, 3, 1],
        [0, 0, 1]
    ])
)

# Tests para transafin
assert (np.allclose(
    trans_afin(np.array([1, 0]), np.pi / 2, [1, 1], [0, 0]),
    np.array([0, 1])
))

assert (np.allclose(
    trans_afin(np.array([1, 1]), 0, [2, 3], [0, 0]),
    np.array([2, 3])
))
assert (np.allclose(
    trans_afin(np.array([1, 0]), np.pi / 2, [3, 2], [4, 5]),
    np.array([4, 7])
))

# Tests norma
assert(np.allclose(norma(np.array([1,1]),2),np.sqrt(2)))
assert(np.allclose(norma(np.array([1]*10),2),np.sqrt(10)))
assert(norma(np.random.rand(10),2)<=np.sqrt(10))
assert(norma(np.random.rand(10),2)>=0)


# Tests normaliza
for x in normaliza([np.array([1]*k) for k in range(1,11)],2):
    assert(np.allclose(norma(x,2),1))
for x in normaliza([np.array([1]*k) for k in range(2,11)],1):
    assert(not np.allclose(norma(x,2),1) )
for x in normaliza([np.random.rand(k) for k in range(1,11)],'inf'):
    assert( np.allclose(norma(x,'inf'),1) )

# Test normaMC

nMC = normaMatMC(A=np.eye(2),q=2,p=1,Np=100000)
assert(np.allclose(nMC[0],1,atol=1e-3))
assert(np.allclose(np.abs(nMC[1][0]),1,atol=1e-3) or np.allclose(np.abs(nMC[1][1]),1,atol=1e-3))
assert(np.allclose(np.abs(nMC[1][0]),0,atol=1e-3) or np.allclose(np.abs(nMC[1][1]),0,atol=1e-3))

nMC = normaMatMC(A=np.eye(2),q=2,p='inf',Np=100000)
assert(np.allclose(nMC[0],np.sqrt(2),atol=1e-3))
assert(np.allclose(np.abs(nMC[1][0]),1,atol=1e-3) and np.allclose(np.abs(nMC[1][1]),1,atol=1e-3))
A = np.array([[1,2],[3,4]])
nMC = normaMatMC(A=A,q='inf',p='inf',Np=1000000)
assert(np.allclose(nMC[0],normaExacta(A,'inf'),rtol=2e-1)) 

# Tests normaExacta

assert(np.allclose(normaExacta(np.array([[1,-1],[-1,-1]]),1),2))
assert(np.allclose(normaExacta(np.array([[1,-2],[-3,-4]]),1),6))
assert(np.allclose(normaExacta(np.array([[1,-2],[-3,-4]]),'inf'),7))
assert(normaExacta(np.array([[1,-2],[-3,-4]]),2) is None)
assert(normaExacta(np.random.random((10,10)),1)<=10)
assert(normaExacta(np.random.random((4,4)),'inf')<=4)

# Test condMC

A = np.array([[1,1],[0,1]])
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaMatMC(A,2,2,10000)
normaA_ = normaMatMC(A_,2,2,10000)
condA = condMC(A,2,10000)
assert(np.allclose(normaA[0]*normaA_[0],condA,atol=1e-3))

A = np.array([[3,2],[4,1]])
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaMatMC(A,2,2,10000)
normaA_ = normaMatMC(A_,2,2,10000)
condA = condMC(A,2,10000)
assert(np.allclose(normaA[0]*normaA_[0],condA,atol=1e-3))

# Test condExacta

A = np.random.rand(10,10)
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaExacta(A,1)
normaA_ = normaExacta(A_,1)
condA = condExacta(A,1)
assert(np.allclose(normaA*normaA_,condA))

A = np.random.rand(10,10)
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaExacta(A,'inf')
normaA_ = normaExacta(A_,'inf')
condA = condExacta(A,'inf')
assert(np.allclose(normaA*normaA_,condA))

# Tests LU

L0 = np.array([[1,0,0],[0,1,0],[1,1,1]])
U0 = np.array([[10,1,0],[0,2,1],[0,0,1]])
A =  L0 @ U0
L,U,nops = calculaLU(A)
assert(np.allclose(L,L0))
assert(np.allclose(U,U0))


L0 = np.array([[1,0,0],[1,1.001,0],[1,1,1]])
U0 = np.array([[1,1,1],[0,1,1],[0,0,1]])
A =  L0 @ U0
L,U,nops = calculaLU(A)
assert(not np.allclose(L,L0))
assert(not np.allclose(U,U0))
assert(np.allclose(L,L0,atol=1e-3))
assert(np.allclose(U,U0,atol=1e-3))
assert(nops == 13)

L0 = np.array([[1,0,0],[1,1,0],[1,1,1]])
U0 = np.array([[1,1,1],[0,0,1],[0,0,1]])
A =  L0 @ U0
L,U,nops = calculaLU(A)
assert(L is None)
assert(U is None)
assert(nops == 0)

## Tests res_tri

A = np.array([[1,0,0],[1,1,0],[1,1,1]])
b = np.array([1,1,1])
assert(np.allclose(res_tri(A,b),np.array([1,0,0])))
b = np.array([0,1,0])
assert(np.allclose(res_tri(A,b),np.array([0,1,-1])))
b = np.array([-1,1,-1])
assert(np.allclose(res_tri(A,b),np.array([-1,2,-2])))
b = np.array([-1,1,-1])
assert(np.allclose(res_tri(A,b,inferior=False),np.array([-1,1,-1])))

A = np.array([[3,2,1],[0,2,1],[0,0,1]])
b = np.array([3,2,1])
assert(np.allclose(res_tri(A,b,inferior=False),np.array([1/3,1/2,1])))

A = np.array([[1,-1,1],[0,1,-1],[0,0,1]])
b = np.array([1,0,1])
assert(np.allclose(res_tri(A,b,inferior=False),np.array([1,1,1])))

# Test inversa

ntest = 10
iter = 0
while iter < ntest:
    A = np.random.random((4,4))
    A_ = inversa(A)
    if not A_ is None:
        assert(np.allclose(np.linalg.inv(A),A_))
        iter += 1

# Matriz singular devería devolver None
A = np.array([[1,2,3],[4,5,6],[7,8,9]])
assert(inversa(A) is None)




# Test LDV:

L0 = np.array([[1,0,0],[1,1.,0],[1,1,1]])
D0 = np.diag([1,2,3])
V0 = np.array([[1,1,1],[0,1,1],[0,0,1]])
A =  L0 @ D0  @ V0
L,D,V,nops = calculaLDV(A)
assert(np.allclose(L,L0))
assert(np.allclose(D,D0))
assert(np.allclose(V,V0))

L0 = np.array([[1,0,0],[1,1.001,0],[1,1,1]])
D0 = np.diag([3,2,1])
V0 = np.array([[1,1,1],[0,1,1],[0,0,1.001]])
A =  L0 @ D0  @ V0
L,D,V,nops = calculaLDV(A)
assert(np.allclose(L,L0,1e-3))
assert(np.allclose(D,D0,1e-3))
assert(np.allclose(V,V0,1e-3))

# Tests SDP

L0 = np.array([[1,0,0],[1,1,0],[1,1,1]])
D0 = np.diag([1,1,1])
A = L0 @ D0 @ L0.T
assert(esSDP(A))

D0 = np.diag([1,-1,1])
A = L0 @ D0 @ L0.T
assert(not esSDP(A))

D0 = np.diag([1,1,1e-16])
A = L0 @ D0 @ L0.T
assert(not esSDP(A))

L0 = np.array([[1,0,0],[1,1,0],[1,1,1]])
D0 = np.diag([1,1,1])
V0 = np.array([[1,0,0],[1,1,0],[1,1+1e-10,1]]).T
A = L0 @ D0 @ V0
assert(not esSDP(A))


# --- Matrices de prueba ---
A2 = np.array([[1., 2.],
               [3., 4.]])

A3 = np.array([[1., 0., 1.],
               [0., 1., 1.],
               [1., 1., 0.]])

A4 = np.array([[2., 0., 1., 3.],
               [0., 1., 4., 1.],
               [1., 0., 2., 0.],
               [3., 1., 0., 2.]])

# --- Funciones auxiliares para los tests ---
def check_QR(Q,R,A,tol=1e-10):
    # Comprueba ortogonalidad y reconstrucción
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=tol)
    assert np.allclose(Q @ R, A, atol=tol)

# --- TESTS PARA QR_by_GS2 ---
Q2,R2 = QR_con_GS(A2)
check_QR(Q2,R2,A2)

Q3,R3 = QR_con_GS(A3)
check_QR(Q3,R3,A3)

Q4,R4 = QR_con_GS(A4)
check_QR(Q4,R4,A4)

# --- TESTS PARA QR_by_HH ---
Q2h,R2h = QR_con_GS(A2)
check_QR(Q2h,R2h,A2)

Q3h,R3h = QR_con_HH(A3)
check_QR(Q3h,R3h,A3)

Q4h,R4h = QR_con_HH(A4)
check_QR(Q4h,R4h,A4)

# --- TESTS PARA calculaQR ---
Q2c,R2c = calculaQR(A2,metodo='RH')
check_QR(Q2c,R2c,A2)

Q3c,R3c = calculaQR(A3,metodo='GS')
check_QR(Q3c,R3c,A3)

Q4c,R4c = calculaQR(A4,metodo='RH')
check_QR(Q4c,R4c,A4)

# Tests metpot2k

S = np.vstack([
    np.array([2,1,0])/np.sqrt(5),
    np.array([-1,2,5])/np.sqrt(30),
    np.array([1,-2,1])/np.sqrt(6)
              ]).T

# Pedimos que pase el 95% de los casos
exitos = 0
for i in range(100):
    D = np.diag(np.random.random(3)+1)*100
    A = S@D@S.T
    v,l,_ = metpot2k(A,1e-15,1e5)
    if np.abs(l - np.max(D))< 1e-8:
        exitos += 1
assert exitos > 95


#Test con HH
exitos = 0
for i in range(100):
    v = np.random.rand(9)
    #v = np.abs(v)
    #v = (-1) * v
    ixv = np.argsort(-np.abs(v))
    D = np.diag(v[ixv])
    I = np.eye(9)
    H = I - 2*np.outer(v.T, v)/(np.linalg.norm(v)**2)   #matriz de HouseHolder

    A = H@D@H.T
    v,l,_ = metpot2k(A, 1e-15, 1e5)
    #max_eigen = abs(D[0][0])
    if abs(l - D[0,0]) < 1e-8:         
        exitos +=1
assert exitos > 95



# Tests diagRH
D = np.diag([1,0.5,0.25])
S = np.vstack([
    np.array([1,-1,1])/np.sqrt(3),
    np.array([1,1,0])/np.sqrt(2),
    np.array([1,-1,-2])/np.sqrt(6)
              ]).T

A = S@D@S.T
SRH,DRH = diagRH(A,tol=1e-15,K=1e5)
assert np.allclose(D,DRH)
assert np.allclose(np.abs(S.T@SRH),np.eye(A.shape[0]),atol=1e-7)



# Pedimos que pase el 95% de los casos
exitos = 0
for i in range(100):
    A = np.random.random((5,5))
    A = 0.5*(A+A.T)
    S,D = diagRH(A,tol=1e-15,K=1e5)
    ARH = S@D@S.T
    e = normaExacta(ARH-A,p='inf')
    if e < 1e-5: 
        exitos += 1
assert exitos >= 95

def es_markov(T,tol=1e-6):
    """
    T una matriz cuadrada.
    tol la tolerancia para asumir que una suma es igual a 1.
    Retorna True si T es una matriz de transición de Markov (entradas no negativas y columnas que suman 1 dentro de la tolerancia), False en caso contrario.
    """
    n = T.shape[0]
    for i in range(n):
        for j in range(n):
            if T[i,j]<0:
                return False
    for j in range(n):
        suma_columna = sum(T[:,j])
        if np.abs(suma_columna - 1) > tol:
            return False
    return True

def es_markov_uniforme(T,thres=1e-6):
    """
    T una matriz cuadrada.
    thres la tolerancia para asumir que una entrada es igual a cero.
    Retorna True si T es una matriz de transición de Markov uniforme (entradas iguales a cero o iguales entre si en cada columna, y columnas que suman 1 dentro de la tolerancia), False en caso contrario.
    """
    if not es_markov(T,thres):
        return False
    # cada columna debe tener entradas iguales entre si o iguales a cero
    m = T.shape[1]
    for j in range(m):
        non_zero = T[:,j][T[:,j] > thres]
        # all close
        close = all(np.abs(non_zero - non_zero[0]) < thres)
        if not close:
            return False
    return True


def esNucleo(A,S,tol=1e-5):
    """
    A una matriz m x n
    S una matriz n x k
    tol la tolerancia para asumir que un vector esta en el nucleo.
    Retorna True si las columnas de S estan en el nucleo de A (es decir, A*S = 0. Esto no chequea si es todo el nucleo
    """
    for col in S.T:
        res = A @ col
        if not np.allclose(res,np.zeros(A.shape[0]), atol=tol):
            return False
    return True

## TESTS
# transiciones_al_azar_continuas
# transiciones_al_azar_uniformes
for i in range(1,100):
    T = transiciones_al_azar_continuas(i)
    assert es_markov(T), f"transiciones_al_azar_continuas fallo para n={i}"
    
    T = transiciones_al_azar_uniformes(i,0.3)
    assert es_markov_uniforme(T), f"transiciones_al_azar_uniformes fallo para n={i}"
    # Si no atajan casos borde, pueden fallar estos tests. Recuerden que suma de columnas DEBE ser 1, no valen columnas nulas.
    T = transiciones_al_azar_uniformes(i,0.01)
    assert es_markov_uniforme(T), f"transiciones_al_azar_uniformes fallo para n={i}"
    T = transiciones_al_azar_uniformes(i,0.01)
    assert es_markov_uniforme(T), f"transiciones_al_azar_uniformes fallo para n={i}"
    
# nucleo
A = np.eye(3)
S = nucleo(A)
assert S.shape[0]==0, "nucleo fallo para matriz identidad"
A[1,1] = 0
S = nucleo(A)
msg = "nucleo fallo para matriz con un cero en diagonal"
assert esNucleo(A,S), msg
assert S.shape==(3,1), msg
assert abs(S[2,0])<1e-2, msg
assert abs(S[0,0])<1e-2, msg

v = np.random.random(5)
v = v / np.linalg.norm(v)
H = np.eye(5) - np.outer(v, v)  # proyección ortogonal
S = nucleo(H)
msg = "nucleo fallo para matriz de proyeccion ortogonal"
assert S.shape==(5,1), msg
v_gen = S[:,0]
v_gen = v_gen / np.linalg.norm(v_gen)
assert np.allclose(v, v_gen) or np.allclose(v, -v_gen), msg

# crea rala
listado = [[0,17],[3,4],[0.5,0.25]]
A_rala_dict, dims = crea_rala(listado,32,89)
assert dims == (32,89), "crea_rala fallo en dimensiones"
assert A_rala_dict[(0,3)] == 0.5, "crea_rala fallo"
assert A_rala_dict[(17,4)] == 0.25, "crea_rala fallo"
assert len(A_rala_dict) == 2, "crea_rala fallo en cantidad de elementos"

listado = [[32,16,5],[3,4,7],[7,0.5,0.25]]
A_rala_dict, dims = crea_rala(listado,50,50)
assert dims == (50,50), "crea_rala fallo en dimensiones con tol"
assert A_rala_dict.get((32,3)) == 7
assert A_rala_dict[(16,4)] == 0.5
assert A_rala_dict[(5,7)] == 0.25

listado = [[1,2,3],[4,5,6],[1e-20,0.5,0.25]]
A_rala_dict, dims = crea_rala(listado,10,10)
assert dims == (10,10), "crea_rala fallo en dimensiones con tol"
assert (1,4) not in A_rala_dict
assert A_rala_dict[(2,5)] == 0.5
assert A_rala_dict[(3,6)] == 0.25
assert len(A_rala_dict) == 2

# caso borde: lista vacia. Esto es una matriz de 0s
listado = []
A_rala_dict, dims = crea_rala(listado,10,10)
assert dims == (10,10), "crea_rala fallo en dimensiones con lista vacia"
assert len(A_rala_dict) == 0, "crea_rala fallo en cantidad de elementos con lista vacia"

# multiplica rala vector
listado = [[0,1,2],[0,1,2],[1,2,3]]
A_rala = crea_rala(listado,3,3)
v = np.random.random(3)
v = v / np.linalg.norm(v)
res = multiplica_rala_vector(A_rala,v)
A = np.array([[1,0,0],[0,2,0],[0,0,3]])
res_esperado = A @ v
assert np.allclose(res,res_esperado), "multiplica_rala_vector fallo"

A = np.random.random((5,5))
A = A * (A > 0.5) 
listado = [[],[],[]]
for i in range(5):
    for j in range(5):
        listado[0].append(i)
        listado[1].append(j)
        listado[2].append(A[i,j])
        
A_rala = crea_rala(listado,5,5)
v = np.random.random(5)
assert np.allclose(multiplica_rala_vector(A_rala,v), A @ v)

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
