import numpy as np
import os              
import sys
sys.setrecursionlimit(4000)
""""
GRUPO: MatricialesIPYNB
Integrantes: 
- Melian Giuliana Micaela 1260/24

- Muhafra Micaela Abril 1327/24

- Margitic Francisco 118/24
"""

"Funciones auxiliares"

def esVacia (A):
    """
    Parámetros:
    A: matriz de n x m

    Retorna: True si es matriz vacía, sino False.
    """
    #chequeamos si alguna dimensión es cero
    m = A.shape[0]
    n = A.shape[1]
    if m == 0 or n == 0:
        return True
    else:
        return False

def vecVacio (v):
    """
    Parámetros:
    v: vector 

    Retorna: True si es un vector vacío
    """
    #chequeamos si la longitud es cero
    if len(v) == 0:
        return True
    else:
        return False

def identidad(n):
    """
    Parámetros:
    n: número entero no negativo

    Retorna: matriz identidad de nxn
    """
    I = np.zeros((n,n))
    for i in range(n):
        I[i,i] = 1

    return I

def dotProduct(a, b):
    """
    Parámetros:
    a: vector de R^n
    b: vector de R^n

    Retorna: el producto punto entre a y b
    """
    # usando zip iteramos directamente en los componentes de a,b
    return sum(ai * bi for ai, bi in zip(a, b))

def modulo(x):
    """
    Parámetro:
    x: vector

    Retorna: una lista de |xi| de las componentes de x
    """         
    xm = []
    for i in range(len(x)):
        xm.append(abs(x[i]))
    return xm

def traspuesta(A):
    """
    Parámetros:
    A: matriz de n x m

    Retorna: matriz traspuesta de A
    """
    n, m = A.shape
    At = np.zeros((m,n))
    #recorremos cada fila una única vez y la colocamos como columna en At
    for j in range(n):
        fila = A[j]   
        for i in range(m):
            At[i, j] = fila[i]
    return At

def sumaFilasAbs(A):
    """
    Parámetros:
    A: matriz n x m

    Retorna: una lista donde cada elemento es la suma de los componentes(en módulo) de cada fila
    """
    # creamos lista vacía
    res = []
    for i in range(len(A)):
        # inicializamos la suma de la fila actual
        suma = 0
        for elem in A[i]:
            # sumamos el valor absoluto de cada elemento
            suma += abs(elem)
        # agregamos a la lista
        res.append(suma)
    return res
    
def sumaColumnaAbs(A):
    """
    Parámetros:
    A: matriz n x m

    Retorna: una lista donde cada elemento es la suma de los componentes(en módulo) de cada columna
    """
    # trasponemos la matriz y aplicamos sumaFilsAbs
    return sumaFilasAbs(traspuesta(A))

def multMatVec(A,x):
    """
    Parámetros:
    A: matriz de n x m
    x: vector de R^m

    Retorna: vector b de R^n
    """
    if esVacia(A) or vecVacio(x):  
        return None 
    
    n, m = A.shape
    #chequeamos dimensiones
    if m != len(x):
        return None
    
    # creamos vector b
    b = np.zeros(n)
    
    # para cada fila de A, calculamos el producto punto con x
    for i in range(n):
        Ai = A[i]
        b[i] = sum(aj *xj for aj, xj in zip(Ai, x))
    # misma lógica que en dotProduct, usamos zip para aprovechar rendimiento
    return b

def multMat(A,B):
    """
    Parámetros:
    A: matriz n x p
    B: matriz de p x n

    Retorna: la matriz C resultante de multiplicar a A por B, None si no se puede multiplicar.
    """
    m = len(A)      
    p = len(A[0])      
    r = len(B)        
    n = len(B[0]) 

    # chequeo dimensiones
    if p != r:
        return None
    # creamos matriz de mxn
    C = np.zeros((m, n))

    #recorremos las filas de A
    for i in range(m):
        Ai = A[i, :]
        Ci = C[i, :]
        for k in range(p):
            Ci += Ai[k]*B[k, :]
    return C

def outerProduct(v,u):
    """
    Parámetros:
    v: vector de R^m
    u: vector de R^n

    Retorna: matriz A de m x n donde cada elemento A[i,j] = v[i] * u[j]
    """
    v = np.array(v)
    u = np.array(u) #forzamos conversion a np array 
    return v[:, None] * u[None, :]
    # convertimos a v en un vector columna y a u en vector fila
    # haciendolo de esta manera aprovechamos como numpy trata a los arrays
    #(numpy usa C internamente por lo que esto reduce mucho tiempo de cálculo)

def signo(x):
  """
  Parámetro:
  x: número

  Retorna: 1 si x es positivo o -1 si es negativo
  """
  res = 1
  if x < 0:
    res = -1

  return res

def esSimetrica(A, tol):
    """
    Parámetros:
    A: matriz de n x n
    tol: tolerancia para comparar elementos

    Retorna: True si A es simétrica, en caso contrario False.
    """
    n, m = A.shape
    # chequeamos dimensiones
    if n != m:
        return False
    
    #verificando asi nos ahorramos revisar toda la matriz
    #(redundante pues si A[i,j] = A[j,i] entonces A[j,i] = A[i,j])
    # verificamos que la diferencia en módulo entre cada elemento sea menor a la tolerancia
    for i in range(n):
        for j in range(i+1, n):
            if np.abs(A[i, j] - A[j, i]) > tol:
                return False
    return True

"  labo 1  "

tol = (10**(-15))/2

def error(x,y):
    """
    Parámetros: 
    x: número
    y: número

    Retorna: el error de aproximar x usando y en float64.
    """
    return abs(x -y)

def error_relativo(x,y):
    """
    Parámetros: 
    x: número
    y: número

    Retorna: el error relativo de aproximar x usando y en float64.
    """
    return error(x,y)/abs(x)

def errores(A,B,tol):
    """
    Parámetros: 
    A: matriz de n x m
    B: matriz de n x m 
    tol: tolerancia para que 2 numeros sean iguales

    Retorna: True si los valores de A y B son iguales. En caso contrario, False.
    """
    if esVacia(A) or esVacia(B):
        return False
    
    #chequeamos que el error entre el valor de A y B de cada posición sea menor que la tolerancia dada

    for i in range(len(A)):
        for j in range(len(A[i])):
            if error(A[i][j],B[i][j]) > tol:
                return False
    return True

def matricesIguales(A,B):
    """
    Parámetros: 
    A: matriz de n x m 
    B: matriz de p x q

    Retorna: True si ambas matrices son iguales, en caso contrario False.
    """
    # chequeo de dimensiones
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    # chequeo de valores
    else:
        return errores(A, B,tol)    
    
" labo 2 "

def rota ( theta ):
    """
    Parámetro: 
    theta: ángulo

    Retorna: matriz 2x2 que rota un vector dado en un ángulo theta
    """
    return np.array([[np.cos(theta), np.sin(theta) * -1], [np.sin(theta), np.cos(theta)]])

def escala(s):
    """
    Parámetro:
    s: tira de números

    Retorna: Matriz A de n x n donde n es el tamaño de s. La matriz escala la componente i de un vector
             de R^n en un factor s[i].
    """
    n = len(s)
    # si el vector es vacío
    if n == 0: 
        return np.array([[]])
    # creamos la matriz A 
    A = np.zeros((n,n))
    # escalamos cada elemento de la diagonal en s[i]
    for i in range(n):
        A[i][i] = s[i]
    return A

def rota_y_escala(theta ,s):
    """
    Parámetros:
    theta: ángulo
    s: tira de números

    Retorna: matriz de 2x2 que rota el vector en un ángulo theta y luego lo escala en un factor s
    """
    # multiplicamos a derecha la matriz que rota y luego la matriz que escala
    return multMat(escala(s), rota(theta))

def afin(theta,s,b):
    """
    Parámetros:
    theta: ángulo
    s: tira de números en R^2
    b: vector en R^2

    Retorna: una matriz 3x3 que rota el vector en un ángulo theta ,luego lo escala en un factor s
             y lo mueve en un valor fijo b
    """
    #creamos rs la matriz que escala y rota, y T la matriz de la transformación afín
    rs = rota_y_escala(theta, s)
    T = np.zeros((3,3))

    # ubicamos los valores en la matriz T
    # en la esquina superior izquierda 2x2 la matriz rs
    T[0][0] = rs[0][0]
    T[0][1] = rs[0][1]
    T[1][0] = rs[1][0]
    T[1][1] = rs[1][1]
    
    #columna de traslación 
    T[0][2] = b[0]
    T[1][2] = b[1]
    
    # escala homogénea
    T[2][2] = 1

    return T

def trans_afin(v,theta,s,b):
    """
    Parámetros:
    v: vector en R^2
    theta: ángulo
    s: tira de números en R^2
    b: vector en R^2
    
    Retorna: el vector w resultante de aplicar la transformación afín a v
    """
    # extendemos el vector v a coordenadas homogéneas
    v_ = [v[0], v[1], float(1)]
    # aplicamos la transformación afín a v
    v_ = multMatVec(afin(theta, s, b), v_)
    
    #devolvemos las primeras dos coordenadas (las cartesianas)
    return [v_[0], v_[1]]

"  labo 3  "

def norma(x,p):
    """
    Parámetros:
    x: vector en R^n
    p: orden de la norma

    Retorna: Retorna la norma p de x, si x es vacio, devuelve cero.
    """    
    if vecVacio(x):
        return None 
    res = 0
    if p == 'inf':
        return max(modulo(x))
    else:
        for i in range(len(x)):
            res += abs(x[i])**p
    return res**(1/p)

def normaliza(X,p):
    """
    Parámetros:
    X: Lista de vectores no vacíos
    p: orden de la norma

    Retorna: Una lista de tamaño n, con cada vector normalizado con la norma p
    """
    if vecVacio(X):
        return []
    res = []
    for i in range(len(X)):
        res.append(X[i]/norma(X[i],p))
    return res


def normaMatMC(A, q, p, Np):
    """
    Parámetros:
    A: matriz de n x m
    q: uno de los 2 ordenes de la norma matricial
    p: uno de los dos ordenes de la norma matricial
    np: cantidad de vectores X generados al azar para calcular la norma

    Retorna: la norma || · ||q,p de de A con Np vectores (x) al azar (||A||q,p = max {||Ax||q} con x/||x||p = 1.
             el vector con el que se consiguió la norma recien mencionada
    """
    if esVacia(A):
        return 0, None
    maxNorma = 0
    maxVector = None
        
    for _ in range(Np):
        x_random = np.random.randn(len(A[0]))             # generamos vectores aleatorios y los normalizamos en norma p
        x_normalizado = x_random / norma(x_random, p)       
        
        Ax = multMatVec(A,x_normalizado)                  # calculamos A·x y su norma q
        actual = norma(Ax,q)
        if actual > maxNorma:                             # actualizamos máximo si encontramos norma mayor
            maxNorma = actual
            maxVector = x_normalizado
            
    return maxNorma, maxVector

    
def normaExacta(A, p=[1,'inf']):
    """
    Parámetros:
    A: matriz en R^m x R^n
    p: orden de la norma (1 o infinito)

    Retorna: La norma p de A.
    """
    if esVacia(A):
        return 0
    if p == 1:
        return max(sumaColumnaAbs(A))    
    elif p == 'inf':
        return max(sumaFilasAbs(A))
        
    
def condMC(A,p, Np):
    """
    Parámetros:
    A: matriz de R^m x R^n
    p: orden de la norma (||A||p,p)

    Retorna: El numero de condicion de A usando la norma inducida p.
    """
    if esVacia(A):
        return 0
    normaA = normaMatMC(A, p, p, Np)
    normaInversa = normaMatMC(inversa(A), p, p, Np)
    return normaA[0]*normaInversa[0] 


def condExacta(A,p):
    """
    Parámetros:
    A: matriz de R^m x R^n
    p: orden de la norma (||A||p,p,), (p es 1 o infinito)

    Retorna: El numero de condicion de A con la norma p.
    """
    return normaExacta(A,p)*normaExacta(inversa(A),p)

" labo 4 "

def calculaLU(A):
    """
    Parámetros:
    A: matriz de n x n 

    Retorna:
    L: matriz n x n triangular inferior con 1s en diagonal
    U: matriz n x n triangular superior  
    cantOP: conteo de operaciones aritméticas
    """
    if A is None: # Si A es None no existe descomposición
        return None, None, 0
    
    # inicializamos variables
    cantOP = 0
    m, n = A.shape
    Ac = A.copy().astype('float64')

    if m != n or esVacia(A): # si A no es cuadrada o si es vacía no existe descomposición
        return None, None, cantOP
    
    # eliminación gaussiana
    for c in range(n - 1):  # para cada columna (excepto la última)
        # chequeamos que el elemento pivote (diagonal) no sea cero
        pivot = Ac[c,c]
        if abs(pivot) < 1e-12:
            return None, None, 0
        
        # para cada fila debajo del pivote actual
        for f in range(c+1, n):
            coef = Ac[f,c]/ pivot   # calculamos el multiplicador para hacer cero el elemento debajo del pivote
            Ac[f,c] = coef          # guardamos en posición futura de L
            cantOP +=1
           
            base = Ac[c, c+1:]      # elementos a la derecha del pivote
            filaf = Ac[f, c+1:]     # fila actual (derecha)
            largo = len(base) 
            # actualizamos cada elemento restante en la fila f
            for k in range(largo): 
                filaf[k] -= coef * base[k]   
                cantOP +=2

    # chequea que ningún elemento de la diagonal de U sea cero (sino falló la descomposición)
    for i in range(n): 
        if abs(Ac[i,i]) < 1e-12:
            return None, None, 0

    # armamos las matrices L y U 
    L = np.zeros((n,n)) 
    U = np.zeros((n,n)) 

    for i in range(n): 
        for j in range(n):
            if i > j:
                L[i,j] = Ac[i,j]
            elif i == j:
                L[i,j] = 1.0
                U[i,j] = Ac[i,j]
            else:
                U[i,j] = Ac[i,j]

    return L, U, cantOP 

def res_tri(L, b, inferior=True):
    """
    Parámetros:
    L: matriz triangular superior o inferior n x n
    b: vector de R^n
    inferior=True, determina si L es inferior o superior

    Retorna: La solucion al sistema Lx = b.
    """
    if vecVacio(b) or esVacia(L):
        return None
    n = len(b)
    x = np.zeros(n)
    
    if inferior: # Si L es inferior: sustitución hacia adelante

        for i in range(n):                                # se avanza desde arriba hacia abajo.
            fila = L[i]
            pivote = fila[i]

            # Si algun pivote es cero la descomposición no tiene sentido 
            if abs(pivote) < 1e-15: 
                return None
            suma = sum(a * xi for a, xi in zip(fila[:i], x[:i]))
            x[i] = (b[i] - suma) / pivote

    else:  # Si L es superior: sustitución hacia atrás
        for i in range(n-1, -1, -1):                       # se avanza desde abajo hacia arriba.
            fila = L[i]
            pivote = fila[i]
            if abs(pivote) < 1e-15:
                return None
            suma = sum(a * xi for a, xi in zip(fila[i+1:], x[i+1:]))
            x[i] = (b[i] - suma) / pivote
    
    return x

def inversa(A):
    """
    Parámetros:
    A: matriz de R^n x R^n

    Retorna: La inversa de A usando LU.
    """
    L, U, _ = calculaLU(A) 
    if L is None: #chequea que A sea invertible
        return None
        
    n = len(A)
    Ai = np.zeros((n, n))

    # calcula cada una de las columnas de la inversa de A, resolviendo A*xj = ej (donde ej es el canónico j)
    for j in range(n): 
        b = np.zeros(n)
        b[j] = 1
        y = res_tri(L, b, inferior=True)              # resulve L*yj = ej
        x = res_tri(U, y, inferior=False)             # resuelvo U*xj = yj
        for i in range(n):                            # agrego la columna recién calculada
            Ai[i,j] = x[i]
    
    return Ai

def calculaLDV(A):
    """
    Parámetros:
    A: matriz de n x n

    Retorna: La descomposicion LDV de A (L es la misma que en LU, D y V resultan de aplicar LU a Ut)
    L: matriz triangular inferior n x n
    D: matriz diagonal            n x n
    V: matriz triangular superior n x n
    Si no se puede factorizar retorna None
    """
    L, U, opLU = calculaLU(A)             # acá se incluye si A es vacío
    if L is None:
        return None, None, None

    # inicializamos variables
    n = U.shape[0]
    D = np.zeros((n, n))
    V = np.zeros((n, n))
    
    for i in range(n):                    # separo D (la diagonal de U) de V
        pivote = U[i,i] 
        D[i,i] = pivote                   # asignamos el pivote a la matriz diagonal D

        #si pivote es distinto de 0 divido los elementos siguientes sobre este y los agrego a V
        for j in range(i, n):
            if abs(pivote) > 1e-12:
                V[i,j] = U[i,j] / pivote  
            else:
                V[i,j] = 0                # en caso de pivote cero
    
    return L, D, V 

def esSDP(A, atol=1e-10):
    """
    Parámetros:
    A: matriz de R^n x R^n
    atol: tolerancia para que 2 números sean iguales

    Retorna: Un booleano que indica si A es Simétrica Definida Positiva
    """
    if esVacia(A):
        return False
    
    n, m = A.shape
    if n != m: #Si a no es cuadrada no es SDP
        return False
    
    for i in range(n): #Chequeamos que A sea simétrica
        for j in range(n):
            if abs(A[i,j] - A[j,i]) > atol:
                return False
    
    result = calculaLDV(A) #Si no existe descomposición LDV entonces A no es SDP
    if result[0] is None:
        return False
    
    L, D, V = result
    
    #Verificado lo anterior, A es SDP sii los elementos de D de la descomposición LDV de A son positivos (>0)
    for i in range(n): 
        if D[i,i] <= atol:
            return False
            
    return True


" labo 5 "

def QR_con_GS(A,tol=1e-12):
    """
    Parámetros:
    A: matriz de n x n
    tol: la tolerancia con la que se filtran elementos nulos en R
    Retorna: matrices Q (ortogonal) y R (triangular superior) calculadas con Gram Schmidt. 
            Si la matriz A no es de n x n, devuelve None
    """
    m, n = A.shape

    # chequeamos que A sea cuadrada y no vacía
    if m != n or esVacia(A):
        return None
    # creamos matrices Q y R con las dimensiones de A
    Q = np.zeros((n,n))
    R = np.zeros((n,n))
    
    for j in range(n):                     
        v = A[:, j].copy()                 # en v guardamos la columna j de A y la ortogonalizamos
        for i in range(j):                 # restamos las proyecciones sobre las columnas anteriores de Q
            R[i, j] = dotProduct(Q[:, i], A[:, j])            # cuánto se proyecta v sobre Q[:,i]
            for k in range(n):
                v[k] -= R[i, j] * Q[k, i]                     # restamos esa proyección de v

        normaV = norma(v, 2)                                  # calculamos la norma de v
        
        if normaV < tol:
            R[j, j] = 0
            Q[:, j] = 0
        # columnas li: en R guardamos la norma y normalizamos cada columna de Q
        else:
            R[j, j] = normaV
            for k in range(n):
                Q[k, j] = v[k] / normaV
    
    return Q, R


def QR_con_HH(A,tol=1e-12):
    """
    Parámetros:
    A: una matriz de m x n (m>=n)
    tol: la tolerancia con la que se filtran elementos nulos en R
    Retorna: matrices Q y R calculadas con reflexiones de Householder.
             Si la matriz A no cumple m>=n, debe retornar None
    """
    A = np.array(A, dtype=float)
    m, n = A.shape
    # chequeamos que A tenga más o igual filas que columnas
    if m < n or esVacia(A):
      return None

    # inicializamos variables
    R = A.copy()
    Q = identidad(m)

    # para cada columna k, creamos una reflexión de Householder
    for k in range(n):
      x = R[k:m, k]
      norma_x = norma(x, 2)                       # calculamos la norma 2 de x

      # si la norma es menor a la tolerancia, la salteamos
      if norma_x < tol:
        continue
    
      # calculamos el vector de reflexión u 
      a = -signo(x[0])*norma_x                     # signo opuesto para evitar cancelación catastrófica
      e = np.zeros(len(x))                 # vector canónico e1
      e[0] = 1.0
      u = x - a * e
      norma_u = norma(u, 2)
      
      if norma_u > tol:
        u = u / norma_u                             #normalizamos u
        
        # aplicamos reflexión a R
        for j in range(k,n):
            col = R[k:m, j]
            dot = dotProduct(u, col)          # calculamos ut * col_j
            R[k:m, j] = col - 2* dot* u       # aplicamos H = I - 2uuᵀ: H·col_j = col_j - 2(uᵀ·col_j)u
        
        # aplicamos reflexión a Q (acumulando las transformaciones)
        for i in range(m):
            fila = Q[i, k:m]
            dot = dotProduct(fila, u)
            Q[i, k:m] = fila - 2* dot * u
            
    return Q, R


def calculaQR(A, metodo='RH', tol=1e-12):
    """
    Parámetros:
    A: una matriz de n x n
    tol:la tolerancia con la que se filtran elementos nulos en R
    metodo = [ 'RH', 'GS'] para realizar la factorización

    Retorna: matrices Q y R calculadas con el metodo correcto.
             Si el metodo no esta entre las opciones , retorna None
    """
    if metodo == 'GS':
        return QR_con_GS(A, tol)
    elif metodo == 'RH':
        return QR_con_HH(A, tol)
    else:
        return None

" labo 6 "

def tl(A,tol, v):
    """
    Parámetros:
    A: matriz n x n
    tol: tolerancia para considerar si la norma es cero 
    v: vector
    Retorna:
    res: Av normalizado (si norma > tol) o vector nulo (si norma <= tol)
    """
    res = None
    w = multMatVec(A,v)
    # calculamos norma de Av
    norma_w = norma(w, 2)

    # si es mayor a la tolerancia lo normalizamos, sino res es vector nulo
    if norma_w > tol:
        res = w / norma_w
    else:
        res = np.zeros(len(w))

    return res

def metpot2k (A, tol =1e-15,K=1000) : 
    """
    Parámetros:
    A: matriz de n x n
    tol: la tolerancia en la diferencia entre un paso y el siguiente de la estimacion del autovector .
    K :número máximo de iteraciones a realizarse.

    Retorna: vector v, autovalor lambda_ y numero de iteracion realizadas k
    """
    n,m = A.shape
    # chequeamos dimensiones
    if esVacia(A) or n != m:          
        return np.zeros(n), 0.0, 0
    n = A.shape[0]
    v = np.random.randn(n)                    # generamos vector incial aleatorio
    v_tilde = tl(A,tol, tl(A, tol, v))              # aplicamos dos veces la transformacion lineal        
    iteraciones = 0
    
    if norma(v_tilde,2) < tol:                     ### agregué esto nomas 
        return np.zeros(n), 0.0, 0
    
    e = dotProduct(v_tilde, v)                      # medimos convergencia (e ≈ 1 si v_tilde y v tienen la misma dirección) 
    # iteramos hasta que la dirección del autovector converja o lleguemos al máximo
    while np.abs(e - 1) > tol and iteraciones < K:
        v = v_tilde                                 # actualizamos el vector anterior
        v_tilde = tl(A,tol, tl(A, tol, v))          # aplicamos A^2 nuevamente
        e = dotProduct(v_tilde, v)
        iteraciones += 1
    
    # calculamos el autovalor dominante
    Av_tilde = multMatVec(A, v_tilde)
    lambda_ = dotProduct(v_tilde, Av_tilde)    

    return v_tilde , lambda_, iteraciones                                         

def diagRH (A, tol=1e-15,K=1000) :
    """
    Parámetros:
    A: matriz simetrica de n x n
    tol: tolerancia en la diferencia entre un paso y el siguiente de la estimacion del autovector .
    K: número máximo de iteraciones a realizarse

    Retorna: matriz de autovectores S y matriz de autovalores D, tal que A = S D St
             Si la matriz A no es simetrica , devuelve None
    """
    if esVacia(A):
        return None, None
    n = A.shape[0]

    if not(esSimetrica(A,tol)):
        return None
    # obtenemos el autovalor dominante y su autovector asociado
    v1, lambda1, _ = metpot2k(A, tol, K)
    e1 = identidad(len(v1))[:,0] # vector canónico e1

    # construimos Hv1 reflexión de Householder que alinea v1 con e1.
    # si la norma 2 de e1-v1 es menor a la tolerancia no se necesita reflexión.
    if norma(e1-v1, 2) > tol:
        Hv1 = identidad(n) - (2*outerProduct(e1-v1, e1 -v1))/ norma(e1-v1, 2) ** 2
    else:
        Hv1 = identidad(n)   
    if n == 1:
        return np.array([[1.0]]), np.array([[A[0,0]]])                 

    if n == 2:                                 
        S = Hv1
        D = multMat(Hv1, multMat(A, Hv1))        # pues H es simetrica al ser HH =>  H = H^t
        return S, D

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

        # juntamos los resultados para obtener D y S 
        D = np.zeros((n, n))
        D[0, 0] = lambda1
        D[1:, 1:] = D_tilde

        aux = identidad(n)
        aux[1:, 1:] = S_tilde
        S = multMat(Hv1, aux) # aplicamos transformación de Householder


    return S, D

" labo 7"

def transiciones_al_azar_continuas(n):
    """
    Parámetros:
    n:cantidad de filas (columnas) de la matriz de transición.

    Retorna: matriz T de n x n normalizada por columnas, y con entradas al azar en el intervalo [0,1]
    """
    # creamos matriz con entradas entre 0 y 1
    T = np.random.rand(n,n)

    # normalizamos cada columna dividiendo por la suma total de sus elementos
    for j in range(n):
        c = T[:,j]
        T[:,j] = c / c.sum()
    return T

def transiciones_al_azar_uniformes(n,thres):
    """
    Parámetros:
    n: cantidad de filas (columnas) de la matriz de transición
    thres: probabilidad de que una entrada sea distinta de cero.

    Retorna: matriz T de n x n normalizada por columnas. El elemento i,j es distinto de cero si el nro generado
    al azar para i,j es menor o igual a thres. Todos los elementos de la columna j son iguales (a 1 sobre el nro 
    de elementos distintos de cero en la columna).
    """
    # creamos matriz aleatoria n×n con valores entre 0 y 1
    T = np.random.rand(n,n)
    
    mask = T < thres
    # 1.0 donde mask=True y 0.0 donde mask=False
    T = np.where(mask,1.0,0.0)
    # normalizamos las columnas
    for j in range(n):
        c = sum(T[:,j])
        if c > 0:                                # si hay elementos no nulos, distribuimos 
            T[:,j] = T[:,j] / c
        else:                                    # si toda la columna suma cero
            T[:,j] = 1.0 / n                   
    return T

def nucleo(A,tol=1e-15):
    """
    Calcula el núcleo de la matriz A diagonalizando At@A , usando el método diagRH. El núcleo corresponde a los
    autovectores de autovalor con modulo<= tol .

    Parámetros:
    A: matriz de m x n
    tol: tolerancia para asumir que un vector esta en el núcleo.

    Retorna:los autovectores como una matriz de n x k, con k el numero de autovectores en el núcleo.
    """
    if esVacia(A):
        return None
    T = traspuesta(A)

    #calculamos ATA porque al ser una matriz simétrica podemos calcular sus avecs y avals con diagRH
    ATA = multMat(T,A)
    avecs, avals = diagRH(ATA)
    
    # identificamos autovectores asociados a autovalores cercanos a cero
    indice_nucleo = []                 
    for i in range(avals.shape[0]):
        lambda_i = avals[i,i]
        if np.abs(lambda_i) < tol:
            indice_nucleo.append(i)

    n = A.shape[1]
    k = len(indice_nucleo)
    
    # si no hay ningún autovector en el núcleo devolvemos el vector nulo
    if k == 0:
        Nucleo = np.zeros((0,n))   
    else:
        Nucleo = np.zeros((n,k))
    
    # cada columna i de la matriz Núcleo es el autovector que le corresponde a indice_nucleo[i]
    for i, indice_Avec in enumerate(indice_nucleo): 
        Nucleo[:, i] = avecs[:, indice_Avec]

    return Nucleo

def crea_rala(listado,m_filas,n_columnas,tol=1e-15):
    """
    Parámetros:
    listado: lista con [filas, columnas, valores] donde:
             - listado[0]: lista de índices de fila i
             - listado[1]: lista de índices de columna j  
             - listado[2]: lista de valores A[i,j]
             Idealmente, el listado debe incluir únicamente posiciones correspondientes a valores distintos de cero.
    m_filas: cant de filas de A
    n_columnas: cant de columnas de A
    tol: tolerancia para filtrar elementos

    Retorna una lista con:
    rala: Diccionario {(i , j):A ij} que representa los elementos no nulos de la matriz A. Los elementos con 
    módulo menor a tol deben descartarse por default.
    Tupla (m filas ,n columnas) que permita conocer las dimensiones de la matriz.
    """
    rala = {}
    if len(listado) ==0:
        return rala, (m_filas,n_columnas)
    # recorremos los elementos del listado
    for indice in range(len(listado[2])):
       i = listado[0][indice]
       j = listado[1][indice]
       valor = listado[2][indice]
       # solo guardamos en el diccionario los elementos con módulo mayor a tol
       if abs(valor) > tol:
          rala[(i,j)] = valor
    
    return rala, (m_filas, n_columnas)

def multiplica_rala_vector(A,v):
    """
    Parámetros: matriz rala creada con crea rala y un vector v.

    Retorna: vector w resultado de multiplicar A con v
    """
    diccionario, (m, n) = A
    # creamos vector w
    w = np.zeros(m)
    # chequeamos compatibilidad de dimensiones
    if n != len(v):
       return None
    # multiplicamos cada valor (A[i,j]) del diccionario por v[j]
    for (i, j), value in diccionario.items():
            w[i] += value * v[j]
    return w

" labo 8"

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
    m = len(A)
    n = len(A[0])
    if esVacia(A):
        return np.zeros((m, 0)), np.array([]), np.zeros((n, 0))

    AT = traspuesta(A)
    #para ahorrar trabajar con matrices innecesariamente grandes chequeamos dimensiones
    if m >= n:
        M = multMat(AT, A)    
    else:
        M = multMat(A, AT)     
    # diagonalizamos para obtener autovalores y autovectores
    diag = diagRH(M, tol)
    if diag is None:
        return None, None, None
    S, D = diag

    vals = []
    vecs = []
    for i in range(len(D)):
        if np.abs(D[i][i]) > tol:
            sigma = np.sqrt(D[i][i])
            vals.append(sigma)
            vecs.append([S[j][i] for j in range(len(S))])

    # Ordenamos los pares autovalor autovector de menor a mayor
    pares = sorted(zip(vals, vecs), key=lambda x: -x[0]) 
    vals = [p[0] for p in pares]
    vecs = [p[1] for p in pares]

    # verificamos si k esta truncado
    if k != "max":
        vals = vals[:k]
        vecs = vecs[:k]
        
    Sigma = np.array(vals)
    r = len(Sigma)
    if r == 0:
        return np.zeros((m, 0)), np.array([]), np.zeros((n, 0))

    if m >= n: 
        # calculamos primero V
        V = np.zeros((n, r))
        for j in range(r):
            for i in range(n):
                V[i][j] = vecs[j][i]

        B = multMat(A, V)
        Q, _ = QR_con_HH(B, tol)
        U = Q[:, :r]
    else:
        # calculamos primero U
        U = np.zeros((m, r))
        for j in range(r):
            for i in range(m):
                U[i][j] = vecs[j][i]
        B = multMat(AT, U)
        Q, _ = QR_con_HH(B, tol)
        V = Q[:, :r]

    return U, Sigma, V

"""                                    Trabajo Práctico: Red Neuronal Lineal                              """


" Sección de funciones auxiliares "

# Editamos la función del labo 1 para que pueda recibir un tol de parámetro

def matricesIgualesTP(A,B, tol):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    else:
        return errores(A, B, tol)   

# Tenemos una función para resolver matrices triangulares multiplicadas por un vector
# creamos una versión que resuelva para matrices también

def res_tri_matricial(A, B, inferior=True):
    """
    Versión para matrices triangulares rectangulares
    Parámetros:
    A: matriz triangular (m x n)
    B: matriz (m x p)  

    Retorna:
    X: matriz (n x p)
    """
    if esVacia(A) or esVacia(B):
        return None
    
    m, n = A.shape
    p = B.shape[1]
    
    # chequeamos compatibilidad de dimensiones
    if B.shape[0] != m:
        return None
    
    # inicializamos matriz solución X
    X = np.zeros((n, p))
    
    if inferior:
        # Triangular inferior: sustitución hacia adelante
        for i in range(min(m, n)):
            for j in range(p):                                 # para cada columna de B (cada sistema)
                suma = 0.0
                for k in range(i):
                    suma += A[i, k] * X[k, j]
                if abs(A[i, i]) < 1e-15:                       # verificamos pivote no nulo
                    X[i, j] = 0.0
                else:
                    X[i, j] = (B[i, j] - suma) / A[i, i]       # despejamos X[i,j]
    else:
        # Triangular superior: sustitución hacia atrás (análogo al anterior caso)
        for i in range(min(m, n)-1, -1, -1):
            for j in range(p):
                suma = 0.0
                for k in range(i+1, min(m, n)):
                    suma += A[i, k] * X[k, j]
                if abs(A[i, i]) < 1e-15:
                    X[i, j] = 0.0
                else:
                    X[i, j] = (B[i, j] - suma) / A[i, i]
    
    return X
    
def calculaCholesky(A, tol = 1e-10):
    """
    Parámetros:
    A: matriz n x n
    tol: tolerancia para comparar dos números

    Retorna: R y Rt de la descomposción de Cholesky de A
    """
    if not esSDP(A,tol):
        return None
    
    # verificamos que la matriz sea simétrica definida positiva para calcular cholesky
    L, D, _ = calculaLDV(A)

    # factorizacion Cholesky, A = R.Rt, R = L.(D**1/2)
    n = D.shape[0]
    for i in range(n):
        D[i,i] = (D[i,i])**0.5
    R = multMat(L,D)
    Rt = traspuesta(R)

    return R, Rt

def QR_con_GSTP(A,tol=1e-12):
    """
    Parámetros:
    A: matriz de m x n con m >= n
    tol: la tolerancia con la que se filtran elementos nulos en R
    Retorna: matrices Q (ortogonal) y R (triangular superior) calculadas con Gram Schmidt. 
    """
    m, n = A.shape

    # creamos matrices Q y R con las dimensiones de A
    Q = np.zeros((m,n))
    R = np.zeros((n,n))
    
    for j in range(n):                     
        v = A[:, j].astype(float).copy()             # en v guardamos la columna j de A y la ortogonalizamos
        for i in range(j):                           # restamos las proyecciones sobre las columnas anteriores de Q
            R[i, j] = dotProduct(Q[:, i], A[:, j])   # cuánto se proyecta v sobre Q[:,i]
            v -= R[i, j] * Q[:, i]                   # restamos esa proyección de v

        normaV = norma(v, 2)                         # calculamos la norma de v
        
        if normaV < tol:
            R[j, j] = 0
            Q[:, j] = 0
        # columnas li: en R guardamos la norma y normalizamos cada columna de Q
        else:
            R[j, j] = normaV
            Q[:, j] = v / normaV
    
    return Q, R

# Versiones que fuerzan casteo a float32

def multMatVecTP(A, x):
    """
    Parámetros:
    A: matriz de n x m
    x: vector de R^m

    Retorna: vector b de R^n
    """
    if esVacia(A) or vecVacio(x):  
        return None 
    
    n, m = A.shape
    if m != len(x):
        return None
    
    # Convertir a float32
    A = A.astype(np.float32)
    x = x.astype(np.float32)
    
    
    b = np.zeros(n, dtype=np.float32)
    
    for i in range(n):
        b[i] = dotProduct(A[i, :], x)  
    
    return b

def multMatTP(A, B):
    """
    Parámetros:
    A: matriz n x p
    B: matriz de p x n

    Retorna: la matriz C resultante de multiplicar a A por B, None si no se puede multiplicar.
    """
    # Convertir a float32
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    
    m = A.shape[0]      
    p = A.shape[1]      
    r = B.shape[0]        
    n = B.shape[1] 

   
    if p != r:
        return None
    
    
    C = np.zeros((m, n), dtype=np.float32)

 
    for i in range(m):
 
        Ai = A[i, :]  
        Ci = C[i, :]
        for k in range(p):
            
            Ci += Ai[k] * B[k, :]
    return C

def tlTP(A, tol, v):
    """
    Parámetros:
    A: matriz n x n
    tol: tolerancia para considerar si la norma es cero 
    v: vector
    Retorna:
    res: Av normalizado (si norma > tol) o vector nulo (si norma <= tol)
    """
    # Convertir a float32
    A = A.astype(np.float32)
    v = v.astype(np.float32)
    
    w = multMatVecTP(A, v)

    norma_w = norma(w, 2)  

    if norma_w > tol:
        res = w / norma_w
    else:
        res = np.zeros(len(w), dtype=np.float32)
    return res

def metpot2kTP(A, tol=1e-05, K=50): 
    """
    Parámetros:
    A: matriz de n x n
    tol: la tolerancia en la diferencia entre un paso y el siguiente de la estimacion del autovector.
    K: número máximo de iteraciones a realizarse.

    Retorna: vector v, autovalor lambda_ y numero de iteracion realizadas k
    """
    A = A.astype(np.float32)
    
    n, m = A.shape
    if esVacia(A) or n != m:          
        return np.zeros(n, dtype=np.float32), 0.0, 0
    
    v = np.random.randn(n).astype(np.float32)  
    v_tilde = tlTP(A, tol, tlTP(A, tol, v))         
    iteraciones = 0
    
    if norma(v_tilde, 2) < tol: 
        return np.zeros(n, dtype=np.float32), 0.0, 0
    
    e = np.dot(v_tilde, v)  
    
    while np.abs(e - 1) > tol and iteraciones < K:
        v = v_tilde
        v_tilde = tlTP(A, tol, tlTP(A, tol, v))
        e = dotProduct(v_tilde, v) 
        iteraciones += 1
    
   
    Av_tilde = multMatVecTP(A, v_tilde)
    lambda_ = dotProduct(v_tilde, Av_tilde)  

    return v_tilde, lambda_, iteraciones

def diagRHTP(A, tol=1e-05, K=50):
    """
    Parámetros:
    A: matriz simetrica de n x n
    tol: tolerancia en la diferencia entre un paso y el siguiente de la estimacion del autovector.
    K: número máximo de iteraciones a realizarse

    Retorna: matriz de autovectores S y matriz de autovalores D, tal que A = S D St
             Si la matriz A no es simetrica, devuelve None
    """
    if esVacia(A):
        return None, None
    
    # Convertir a float32
    A = A.astype(np.float32)
    n = A.shape[0]

    if not esSimetrica(A, tol):
        return None
    
    v1, lambda1, _ = metpot2kTP(A, tol, K)  
    e1 = np.eye(n, dtype=np.float32)[:, 0]  #

    
    diferencia = e1 - v1
    norma_diferencia = norma(diferencia, 2)  
    
    if norma_diferencia > tol:

        Hv1 = np.eye(n, dtype=np.float32) - (2 * outerProduct(diferencia, diferencia)) / (norma_diferencia ** 2)
    else:
        Hv1 = np.eye(n, dtype=np.float32)   
        
    if n == 1:
        return np.array([[1.0]], dtype=np.float32), np.array([[A[0,0]]], dtype=np.float32)                 

    if n == 2:                                 
        S = Hv1
        temp = multMatTP(A, Hv1)
        D = multMatTP(Hv1, temp)
        return S, D

    else:
        
        temp1 = multMatTP(A, Hv1)
        B = multMatTP(Hv1, temp1)
        

        C = B[1:, 1:]  
  
        for i in range(C.shape[0]):
            for j in range(i + 1, C.shape[1]):
                avg = 0.5 * (C[i, j] + C[j, i])
                C[i, j] = avg
                C[j, i] = avg
                
        S_tilde, D_tilde = diagRHTP(C, tol, K)

        D = np.zeros((n, n), dtype=np.float32)
        D[0, 0] = lambda1
        D[1:, 1:] = D_tilde

        aux = np.eye(n, dtype=np.float32)
        aux[1:, 1:] = S_tilde  
        S = multMatTP(Hv1, aux)

    return S, D

def svd_reducidaTP(A, k="max", tol=1e-05):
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
    A = A.astype(np.float32)
    m, n = A.shape
    
    if esVacia(A):
        return (np.zeros((m, 0), dtype=np.float32), 
                np.array([], dtype=np.float32), 
                np.zeros((n, 0), dtype=np.float32))

    AT = traspuesta(A)
    
    if m >= n:
        M = multMatTP(AT, A)    
    else:
        M = multMatTP(A, AT)     
        
    diag = diagRHTP(M, tol)
    if diag is None:
        return None, None, None
        
    S, D = diag

    vals = []
    vecs = []
    
    
    for i in range(D.shape[0]):
        if abs(D[i, i]) > tol:  
            sigma = np.sqrt(D[i, i])  
            vals.append(sigma)
            vecs.append(S[:, i])  

    if vals:
        indices = np.argsort(vals)[::-1]  
        vals = [vals[i] for i in indices]
        vecs = [vecs[i] for i in indices]

    
    if k != "max" and len(vals) > k:
        vals = vals[:k]  
        vecs = vecs[:k]  
        
    Sigma = np.array(vals, dtype=np.float32)
    r = len(Sigma)
    
    if r == 0:
        return (np.zeros((m, 0), dtype=np.float32), 
                np.array([], dtype=np.float32), 
                np.zeros((n, 0), dtype=np.float32))

    
    if m >= n: 
        
        V = np.column_stack(vecs).astype(np.float32)  
        B = multMatTP(A, V)
        
        U = B / Sigma.reshape(1, -1)  
    else:
        
        U = np.column_stack(vecs).astype(np.float32)  
        B = multMatTP(AT, U)
        
        V = B / Sigma.reshape(1, -1)  

    return U, Sigma, V


" Funciones principales "

#Primero cargamos los archivos embebidos
carpetaOriginal = os.path.dirname(os.path.abspath(__file__))
carpeta = os.path.join(carpetaOriginal, "cats_and_dogs")

# 1

def cargarDataset(carpeta, subset_size=None):
    """
    Parámetros:
    Carpeta: contiene el dataset de los embeddings

    Retorna:
    X_train: matriz de embeddings de entrenamiento
    Y_train: matriz de targets de entrenamiento
    X_val:  matriz de embeddings de validación
    Y_val: matriz de targets de validación
    """
    # ubicamos los archivos usando os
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
    #obtenemos asi [1,0]t para gatos y [0,1]t para perros

    return X_train, Y_train, X_val, Y_val

# 2

# Asumimos matriz m x n con n < p de rango fila completo

def pinvEcuacionesNormales(X,L,Y):
    """
    Calcula W usando las ecuaciones normales

    Parámetros:
    X: matriz de embeddings de entrenamiento  (n x p con n < p de rg(X) = n)
    L: L de Cholesky de XXt (estamos en el caso (2) del algoritmo pues X de rango completo)
    Y: matriz m x p de targets de entrenamiento

    Retorna: W
    """
    # Resolvemos V (XXt) = Xt,
    #  reemplazamos XXt por su descomposición Cholesky obteniendo :
    # V(LLt) = xt, si trasponemos de ambos lados =>  LLt Vt = X
    Lt = traspuesta(L)
    # resolvemos el sistema triangula
    Z = res_tri_matricial(L, X, inferior= True)
    # asi llegamos a Lt Vt = Z
    Vt = res_tri_matricial(Lt, Z, inferior= False)  
    # si despejamos nuevamente obtenemos Vt 
    V = traspuesta(Vt) 
    # trasponemos Vt, luego W = YV    
    W = multMat(Y,V)

    return W

# 3

def pinvSVD(U, S, V, Y):
    """
    Calcula W usando la descomposición SVD de X_train

    Parámetros:
    U, S, V: descomposición svd de matriz X_train n x p con n < p, 
    rango(X_train) = n (rango completo)
    Y: matriz m x p de targets de entrenamiento

    Retorna: W 
    """
    # r es la cantidad de valores singulares
    r = len(S)
    # pS es la pseudoinversa de S (contiene los valores singulares), 
    # se obtiene reemplazando los elementos 
    # no nulos S[i] en la diagonal por 1/S[i]
    pS = np.zeros((r,r))
    for i in range(r):
        if abs(S[i]) > 1e-15:
            pS[i,i] = 1.0 / S[i]
    # para obtener W resolvemos  W = Y @ V @ pS @ UT
    Ut = traspuesta(U)
    pSUt = multMat(pS,Ut)
    pX = multMat(V, pSUt)

    W = multMat(Y,pX)

    return W

# 4

def pinvHouseHolder(Q, R, Y):
    """
    Calcula W usando la descomposición QR HH de Xt

    Parámetros:
    Q, R: descomposición QR via housholder de Xt ( X es n x p con n < p de rg(X) = n)
    Y: matriz m x p de targets de entrenamiento

    Retorna: W
    """
    _, n = R.shape
    # Reducimos las matrices Q y R: 
    # como las últimas filas de R son 0s, sólo usamos las 
    # primeras n columnas de Q y primeras n filas de R
    Q_reducida = Q[:, :n]
    R_reducida = R[:n, :]
    Qt_reducida = traspuesta(Q_reducida)
    # Llamamos pX a la pseudoinversa de X y resolvemos pX @ Rt = Q
    pXt = res_tri_matricial(R_reducida, Qt_reducida, inferior=False)
    # obtenemos pXt, como necesitamos pX trasponemos
    pX = traspuesta(pXt)
    # luego W = Y @ pX
    W = multMat(Y, pX)
    
    return W

def pinvGramSchmidt(Q, R, Y):
    """
    Calcula W usando la descomposición QR Gram Schmidt de Xt

    Parámetros:
    Q, R: descomposición QR GS de Xt ( X es n x p con n < p de rg(X) = n)
    Y: matriz m x p de targets de entrenamiento

    Retorna: W
    """
    # Llamamos pX a la pseudoinversa de X y resolvemos pX @ Rt = Q
    Qt = traspuesta(Q)
    # si trasponemos de ambos lados => R @ pXt = Qt
    pXt = res_tri_matricial(R, Qt, inferior=False)
    # obtenemos pXt, como necesitamos pX trasponemos
    pX = traspuesta(pXt)
    # luego W = Y @ pX
    W = multMat(Y, pX)
    
    return W

# 5
def esPseudoInversa(X, pX, tol= 1e-8):
    """
    Parámetros:
    X: matriz n x p
    pX: matriz p x n
    tol: tolerancia para comparar números

    Retorna: True si las dos matrices cumplen las 4 condiciones de Moore-Penrose, sino False.
    """
    # verifico que no sean nulas
    if esVacia(X) or esVacia(pX):
        return False
    
    # para que sea pseudo inversa debe cumplir las 4 condiciones
    # 1)  X @ pX @ X = X
    pXX = multMat(pX,X)
    XpXX = multMat(X, pXX)
    if not matricesIgualesTP(X, XpXX, tol):
        return False
    # 2)  pX @ X @ pX = pX
    XpX = multMat(X,pX)
    pXXpX = multMat(pX,XpX)
    if not matricesIgualesTP(pXXpX,pX, tol):
        return False
    # 3)  (X @ pX)t = X @ pX
    XpXt = traspuesta(XpX)
    if not matricesIgualesTP(XpXt, XpX, tol):
        return False
    # 4)  (pX @ X)t = pX @ X
    pXXt = traspuesta(pXX)
    if not matricesIgualesTP(pXXt, pXX, tol):
        return False
    
    return True

" Análisis sobre los distintos métodos para obtener W "

def crear_matriz_de_confusion(Y_pred, Y_val):
    """
    Parámetros:
    Y_pred : matriz de etiquetas de predicciones que se obtiene al aplicar W al set de validación (W @ X_val)
    Y_val: matriz de etiquetas de validación

    Retorna: matriz 2x2 donde se deben contar los casos etiquetados correctamente y aquellos incorrectos
             para las dos clases
    """
    cant_muestras = Y_pred.shape[1]  # en nuestro caso Y_pred e Y_val tienen las mismas dimensiones 2x1000
    M = np.zeros((2,2))

    # Convertimos las predicciones y las etiquetas reales en clases.
    # Clasificamos en 0 (clase positiva: gato) y 1 (clase negativa: perro) determinados por el índice con el
    # mayor valor en cada columna
    
    for i in range(cant_muestras):

        # determinamos clase real
        if Y_val[0,i] > Y_val[1,i]:         
            real = 0   
        else:
            real = 1
        
        # determinamos clase pred
        if Y_pred[0,i] >= Y_pred[1,i]:               # en caso de empate(muy raro) va al primer índice como np.argmax
           pred =  0
        else:
           pred = 1  
        
        # Vamos contando los siguientes casos en la matriz:
        # M[0,0] = TP gatos que fueron clasificados correctamente
        # M[0,1] = FN gatos que fueron incorrectamente clasificados como perros
        # M[1,0] = FP perros que fueron incorrectamente clasificados como gatos
        # M[1,1] = TN perros que fueron clasificados correctamente

        M[real, pred] += 1
        
    return M

def calcular_metricas(M, nombre_metodo):
    """
    Parámetros:
    M: matriz de confusión 2 x 2
    nombre_metodo: método con el cual se obtuvo la W tal que W @ X_val = Y_pred

    Retorna:
       dict: Diccionario con las siguientes métricas de evaluación:
        - 'Método': nombre del método utilizado
        - 'Accuracy': precisión global del clasificador
        - 'Precision_Gatos': precisión para la clase gatos
        - 'Precision_Perros': precisión para la clase perros  
        - 'Recall_Gatos': recall para la clase gatos
        - 'Recall_Perros': recall para la clase perros
        - 'F1_Gatos': F1-score para la clase gatos
        - 'F1_Perros': F1-score para la clase perros
        - 'TP': verdaderos positivos
        - 'FN': falsos negativos
        - 'FP': falsos positivos
        - 'TN': verdaderos negativos
    """
    TP = M[0,0]
    FN = M[0,1]
    FP = M[1,0]
    TN = M[1,1]
    
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision_gatos = TP / (TP + FP) if (TP + FP) > 0 else 0
    precision_perros = TN / (TN + FN) if (TN + FN) > 0 else 0
    recall_gatos = TP / (TP + FN) if (TP + FN) > 0 else 0
    recall_perros = TN / (TN + FP) if (TN + FP) > 0 else 0
    
    # F1-score para cada clase
    f1_gatos = 2 * (precision_gatos * recall_gatos) / (precision_gatos + recall_gatos) if (precision_gatos + recall_gatos) > 0 else 0
    f1_perros = 2 * (precision_perros * recall_perros) / (precision_perros + recall_perros) if (precision_perros + recall_perros) > 0 else 0
    
    return {
        'Método': nombre_metodo,
        'Accuracy': accuracy,
        'Precision_Gatos': precision_gatos,
        'Precision_Perros': precision_perros,
        'Recall_Gatos': recall_gatos,
        'Recall_Perros': recall_perros,
        'F1_Gatos': f1_gatos,
        'F1_Perros': f1_perros,
        'TP': TP, 'FN': FN, 'FP': FP, 'TN': TN
    }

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

# TESTS LU
print("TESTS calculaLU")

L0 = np.array([[1,0,0],
               [0,1,0],
               [1,1,1]])

U0 = np.array([[10,1,0],
               [0,2,1],
               [0,0,1]])

A =  L0 @ U0
L,U,nops = calculaLU(A)
assert(np.allclose(L,L0))
assert(np.allclose(U,U0))


L0 = np.array([[1,0,0],
               [1,1.001,0],
               [1,1,1]])

U0 = np.array([[1,1,1],
               [0,1,1],
               [0,0,1]])
A =  L0 @ U0
L,U,nops = calculaLU(A)
assert(not np.allclose(L,L0))
assert(not np.allclose(U,U0))
assert(np.allclose(L,L0,atol=1e-3))
assert(np.allclose(U,U0,atol=1e-3))
assert(nops == 13)

L0 = np.array([[1,0,0],
               [1,1,0],
               [1,1,1]])

U0 = np.array([[1,1,1],
               [0,0,1],
               [0,0,1]])

A =  L0 @ U0
L,U,nops = calculaLU(A)
assert(L is None)
assert(U is None)
assert(nops == 0)

assert(calculaLU(None) == (None, None, 0))

assert(calculaLU(np.array([[1,2,3],[4,5,6]])) == (None, None, 0))

print("-----ÉXITO!!!!\n")


## TESTS res_tri
print("TESTS res_tri")

A = np.array([[1,0,0],
              [1,1,0],
              [1,1,1]])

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
print("-----ÉXITO!!!!\n")


# Test inversa
print("TESTS inversa")

def esSingular(A):
    try:
        np.linalg.inv(A)
        return False
    except:
        return True

# Por que no siempre es invertible, hacemos varios tests
ntest = 10
for i in range(ntest):
    A = np.random.random((4,4))
    A_ = inversa(A)
    if not esSingular(A):
        inversaConNumpy = np.linalg.inv(A)
        assert(A_ is not None)
        assert(np.allclose(inversaConNumpy,A_))
    else: 
        assert(A_ is None)

# Matriz singular devería devolver None
A = np.array([[1,2,3],[4,5,6],[7,8,9]])
assert(inversa(A) is None)

print("-----ÉXITO!!!!\n")



# Test LDV:
print("TESTS calculaLDV")

L0 = np.array([[1,0,0],[1,1.,0],[1,1,1]])
D0 = np.diag([1,2,3])
V0 = np.array([[1,1,1],[0,1,1],[0,0,1]])
A =  L0 @ D0 @ V0
L,D,V = calculaLDV(A)
assert(np.allclose(L,L0))
assert(np.allclose(D,D0))
assert(np.allclose(V,V0))


L0 = np.array([[1,0,0],[1,1.001,0],[1,1,1]])
D0 = np.diag([3,2,1])
V0 = np.array([[1,1,1],[0,1,1],[0,0,1.001]])
A =  L0 @ D0  @ V0
L,D,V = calculaLDV(A)
assert(np.allclose(L,L0,1e-3))
assert(np.allclose(D,D0,1e-3))
assert(np.allclose(V,V0,1e-3))

print("-----ÉXITO!!!!\n")

# TESTS SDP
print("TESTS esSDP")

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

L0 = np.array([[1,0,0],
               [1,1,0],
               [1,1,1]])
D0 = np.diag([1,1,1])
V0 = np.array([[1,0,0],
               [1,1,0],
               [1,1+1e-3,1]]).T
A = L0 @ D0 @ V0
assert(esSDP(A,1e-3))

print("-----ÉXITO!!!!\n")
print("---FINALIZADO LABO 4!---")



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