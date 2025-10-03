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
    n = len(B[0])
    if n != m:
        return None
    C = np.zeros((m,n))
    for i in range(m):
        for j in range(n):
            for k in range(len(B)):
                C[i,j] += A[i][k]*B[k][j]
    return C

def outerProduct(v,u):
    m = len(v)
    n = len(u)
    A = np.zeros((m,n))
    for i in range(m):
        for j in range(n):
            A[i,j]=v[i]*u[j]
    return A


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


def reflectorHH(v):
    normaV = norma(v,2)
    signo = -1
    if v[0] > 0:
        signo = 1
    u = v + signo*normaV*identidad(len(v))[:,0]
    u = u / norma(u,2)
    return u

def QR_con_HH(A,tol=1e-12):
    m = len(A)
    n = len(A[0])
    Q = identidad(m)
    R = A.copy()
    for j in range(min(m,n)):
        v = R[j:, j].copy()
        norm_v = norma(v, 2)
        
        if norm_v < tol:
            continue
        u = reflectorHH(v)
        H = identidad(m)
        H[j:, j:] = H[j:, j:] - 2 * outerProduct(u, u)
        R = multMat(H, R)
        Q = multMat(Q, traspuesta(H))
    
    return Q, R

def calculaQR(A, metodo='RH', tol=1e-12):
    if metodo == 'GS':
        return QR_con_GS(A, tol)
    elif metodo == 'RH':
        return QR_con_HH(A, tol)
    else:
        return None
    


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




