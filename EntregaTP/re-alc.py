import numpy as np
import os              
import sys
sys.setrecursionlimit(6000)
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
    q: uno de los 2 órdenes de la norma matricial
    p: uno de los dos órdenes de la norma matricial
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
        v = A[:, j].copy()                            # en v guardamos la columna j de A y la ortogonalizamos
        for i in range(j):                            # restamos las proyecciones sobre las columnas anteriores de Q
            R[i, j] = dotProduct(Q[:, i], A[:, j])    # cuánto se proyecta v sobre Q[:,i]
            for k in range(n):
                v[k] -= R[i, j] * Q[k, i]             # restamos esa proyección de v

        normaV = norma(v, 2)                          # calculamos la norma de v
        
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
    A: una matriz de m x n 
    tol: la tolerancia con la que se filtran elementos nulos en R
    Retorna: matrices Q y R calculadas con reflexiones de Householder.
    """
    A = np.array(A, dtype=float)
    m, n = A.shape
    
    if esVacia(A):
      return None

    # inicializamos variables
    minimo = min(m,n)
    R = A.copy()
    Q = identidad(m)

    # para cada columna k, creamos una reflexión de Householder
    for k in range(minimo):
      x = R[k:m, k]
      norma_x = norma(x, 2)                        # calculamos la norma 2 de x

      # si la norma es menor a la tolerancia, la salteamos
      if norma_x < tol:
        continue
    
      # calculamos el vector de reflexión u 
      a = -signo(x[0])*norma_x                     # signo opuesto para evitar cancelación catastrófica
      e = np.zeros(len(x))                         # vector canónico e1
      e[0] = 1.0
      u = x - a * e
      norma_u = norma(u, 2)
      
      if norma_u > tol:
        u = u / norma_u                             # normalizamos u
        
        # aplicamos reflexión a R
        for j in range(k,n):
            col = R[k:m, j]
            dot = dotProduct(u, col)                # calculamos ut * col_j
            R[k:m, j] = col - 2* dot* u             # aplicamos H = I - 2uuᵀ: H·col_j = col_j - 2(uᵀ·col_j)u
        
        # aplicamos reflexión a Q (acumulando las transformaciones)
        for i in range(m):
            fila = Q[i, k:m]
            dot = dotProduct(fila, u)
            Q[i, k:m] = fila - 2* dot * u
    
    # Devolvemos version reducida
    Q_reducida = Q[:, :minimo]
    R_reducida = R[:minimo, :]
            
    return Q_reducida, R_reducida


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
    tol: la tolerancia en la diferencia entre un paso y el siguiente de la estimación del autovector .
    K :número máximo de iteraciones a realizarse.

    Retorna: vector v, autovalor lambda_ y numero de iteracion realizadas k
    """
    n,m = A.shape
    # chequeamos dimensiones
    if esVacia(A) or n != m:          
        return np.zeros(n), 0.0, 0
    n = A.shape[0]
    v = np.random.randn(n)                          # generamos vector incial aleatorio
    v_tilde = tl(A,tol, tl(A, tol, v))              # aplicamos dos veces la transformación lineal        
    iteraciones = 0
    
    if norma(v_tilde,2) < tol:                      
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
    tol: tolerancia en la diferencia entre un paso y el siguiente de la estimación del autovector .
    K: número máximo de iteraciones a realizarse

    Retorna: matriz de autovectores S y matriz de autovalores D, tal que A = S D St
             Si la matriz A no es simétrica , devuelve None
    """
    if esVacia(A):
        return None, None
    n = A.shape[0]

    if not(esSimetrica(A,tol)):
        return None
    # obtenemos el autovalor dominante y su autovector asociado
    v1, lambda1, _ = metpot2k(A, tol, K)
    e1 = identidad(len(v1))[:,0]                 # vector canónico e1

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

        # esto elimina errores de redondeo que nos hacia perder matrices simetricas
        filas = C.shape[0]
        for i in range(filas):                  
            for j in range(i+1, filas):
              v = 0.5 * (C[i, j] + C[j, i])
              C[i, j] = v
              C[j, i] = v

        # diagonalizamos C
        S_tilde, D_tilde = diagRH(C, tol, K)

        # juntamos los resultados para obtener D y S 
        D = np.zeros((n, n))
        D[0, 0] = lambda1
        D[1:, 1:] = D_tilde

        aux = identidad(n)
        aux[1:, 1:] = S_tilde
        S = multMat(Hv1, aux)                   # aplicamos transformación de Householder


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

    # calculamos ATA porque al ser una matriz simétrica podemos calcular sus avecs y avals con diagRH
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
    # para ahorrar trabajar con matrices innecesariamente grandes chequeamos dimensiones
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
    # recorremos D y vamos guardando los valores singulares no nulos en vals y sus respectivos vectores en vecs
    for i in range(len(D)):
        if np.abs(D[i][i]) > tol:
            sigma = np.sqrt(D[i][i])
            vals.append(sigma)
            vecs.append([S[j][i] for j in range(len(S))])

    # ordenamos los pares autovalor autovector de mayor a menor
    pares = sorted(zip(vals, vecs), key=lambda x: -x[0]) 
    vals = [p[0] for p in pares]
    vecs = [p[1] for p in pares]

    # verificamos si k está truncado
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
        # usamos QR para normalizar las columnas de B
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

"""                                    Trabajo Práctico: Red Neuronal Lineal                                   """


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

    Retorna: R de la descomposción de Cholesky de A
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

    return R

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
    
    # calculamos norma de Av
    w = multMatVecTP(A, v)
    norma_w = norma(w, 2)  
    
    # si es mayor a la tolerancia lo normalizamos, sino res es vector nulo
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
    
    # chequeamos dimensiones
    n, m = A.shape
    if esVacia(A) or n != m:          
        return np.zeros(n, dtype=np.float32), 0.0, 0
    
    v = np.random.randn(n).astype(np.float32)               # generamos vector incial aleatorio
    v_tilde = tlTP(A, tol, tlTP(A, tol, v))                 # aplicamos dos veces la transformación lineal 
    iteraciones = 0
    
    if norma(v_tilde, 2) < tol: 
        return np.zeros(n, dtype=np.float32), 0.0, 0
    
    e = np.dot(v_tilde, v)                                  # medimos convergencia (e ≈ 1 si v_tilde y v tienen la misma dirección)
    
    # iteramos hasta que la dirección del autovector converja o lleguemos al máximo
    while np.abs(e - 1) > tol and iteraciones < K:
        v = v_tilde                                         # actualizamos el vector anterior
        v_tilde = tlTP(A, tol, tlTP(A, tol, v))             # aplicamos A^2 nuevamente
        e = dotProduct(v_tilde, v)                          
        iteraciones += 1
    
    # calculamos el autovalor dominante
    Av_tilde = multMatVecTP(A, v_tilde)
    lambda_ = dotProduct(v_tilde, Av_tilde)  

    return v_tilde, lambda_, iteraciones

# Luego de varias pruebas, llegamos a que los mínimos valores que dan buenos resultados son tol = 1e-05 y K = 50.
# Estos fueron los parámetros usados para calcular la descomposición SVD de X_train con todos sus autovalores 
# del subset de 500 perros y 500 gatos (matriz 1536 x 1000).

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
    # obtenemos el autovalor dominante y su autovector asociado
    v1, lambda1, _ = metpot2kTP(A, tol, K)  
    # vector canónico
    e1 = np.eye(n, dtype=np.float32)[:, 0]     

    # construimos Hv1 reflexión de Householder que alinea v1 con e1.
    # si la norma 2 de e1-v1 es menor a la tolerancia no se necesita reflexión.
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
        D = multMatTP(Hv1, temp)              # pues H es simetrica al ser HH =>  H = H^t
        return S, D

    else:
        
        temp1 = multMatTP(A, Hv1)
        B = multMatTP(Hv1, temp1)
        
        C = B[1:, 1:]  
        #esto elimina errores de redondeo que nos hacía perder matrices simétricas
        for i in range(C.shape[0]):
            for j in range(i + 1, C.shape[1]):
                avg = 0.5 * (C[i, j] + C[j, i])
                C[i, j] = avg
                C[j, i] = avg
                
        S_tilde, D_tilde = diagRHTP(C, tol, K)
        # juntamos los resultados para obtener D y S
        D = np.zeros((n, n), dtype=np.float32)
        D[0, 0] = lambda1
        D[1:, 1:] = D_tilde

        aux = np.eye(n, dtype=np.float32)
        aux[1:, 1:] = S_tilde  
        S = multMatTP(Hv1, aux)                # aplicamos transformación de Householder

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
    # para ahorrar trabajar con matrices innecesariamente grandes chequeamos dimensiones
    if m >= n:
        M = multMatTP(AT, A)    
    else:
        M = multMatTP(A, AT)     

    # diagonalizamos para obtener autovalores y autovectores   
    diag = diagRHTP(M, tol)
    if diag is None:
        return None, None, None
        
    S, D = diag

    vals = []
    vecs = []
    
    # recorremos D y vamos guardando los valores singulares no nulos en vals y sus respectivos vectores en vecs
    for i in range(D.shape[0]):
        if abs(D[i, i]) > tol:  
            sigma = np.sqrt(abs(D[i, i]))  
            vals.append(sigma)
            vecs.append(S[:, i])  
    # ordenamos autovalores y autovectores de mayor a menor
    if vals:
        indices = np.argsort(vals)[::-1]  
        vals = [vals[i] for i in indices]
        vecs = [vecs[i] for i in indices]

    # verificamos si k esta truncado
    if k != "max" and len(vals) > k:
        vals = vals[:k]  
        vecs = vecs[:k]  

    # Sigma array de valores singulares    
    Sigma = np.array(vals, dtype=np.float32)
    r = len(Sigma)
    
    if r == 0:
        return (np.zeros((m, 0), dtype=np.float32), 
                np.array([], dtype=np.float32), 
                np.zeros((n, 0), dtype=np.float32))

    if m >= n: 
        # calculamos primero V
        # usamos np.column_stack para unir más rápido los autovectores
        V = np.column_stack(vecs).astype(np.float32)  
        B = multMatTP(A, V)
        # normalizamos las columnas de B dividiendo por Sigma
        U = B / Sigma.reshape(1, -1)  
    else:
        # calculamos primero U
        U = np.column_stack(vecs).astype(np.float32)  
        B = multMatTP(AT, U)
        
        V = B / Sigma.reshape(1, -1)  

    return U, Sigma, V

def svd_completaTP(A, tol=1e-05):
    """
    Calcula la descomposición SVD completa de una matriz A
    
    Parámetros:
    A: matriz de m x n
    tol: tolerancia para valores singulares cero
    
    Retorna:
    U: matriz m x m ortogonal
    Sigma: matriz m x n diagonal con valores singulares
    V: matriz n x n ortogonal
    """
    A = A.astype(np.float32)
    m, n = A.shape
    
    if esVacia(A):
        return (np.eye(m, dtype=np.float32),
                np.zeros((m, n), dtype=np.float32),
                np.eye(n, dtype=np.float32))
    
    # aprovechamos SVD reducida para obtener las bases iniciales
    U_red, S_red, V_red = svd_reducidaTP(A, k="max", tol=tol)
    r = len(S_red)  # cantidad de valores singulares no nulos
    
    # completamos U (m x m)
    if U_red.shape[1] == m:
        U = U_red.astype(np.float32)
    else:
        # creamos la matriz aumentada (U_red | I) para completar la base
        identidad_m = identidad(m).astype(np.float32)
        # tomamos solo las columnas necesarias de la identidad
        columnas_faltantes = m - U_red.shape[1]
        identidad_complemento = identidad_m[:, :columnas_faltantes].astype(np.float32)
        
        # agrupamos U con las columnas restantes de identidad
        U_complete = np.hstack([U_red, identidad_complemento]).astype(np.float32)
        
        # ortogonalizamos usando GS
        U, _ = QR_con_GSTP(U_complete, tol)
        U = U.astype(np.float32)
    
    # completamos V (n x n)
    if V_red.shape[1] == n:
        V = V_red.astype(np.float32)
    else:
        # creamos la matriz aumentada (V_red | I) para completar la base
        identidad_n = identidad(n).astype(np.float32)
        # tomamos solo las columnas necesarias de la identidad
        columnas_faltantes = n - V_red.shape[1]
        identidad_complemento = identidad_n[:, :columnas_faltantes].astype(np.float32)
        
        # agrupamos V con las columnas restantes de identidad
        V_complete = np.hstack([V_red, identidad_complemento]).astype(np.float32)
        
        # ortogonalizamos usando GS
        V, _ = QR_con_GSTP(V_complete, tol)
        V = V.astype(np.float32)
    
    # construimos la matriz Sigma
    Sigma = np.zeros((m, n), dtype=np.float32)
    for i in range(min(r, m, n)):
        Sigma[i, i] = S_red[i]
    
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

'''# Asumimos matriz m x n con n < p de rango fila completo
Version vieja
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
    # resolvemos el sistema triangular
    Z = res_tri_matricial(L, X, inferior= True)
    # asi llegamos a Lt Vt = Z
    Vt = res_tri_matricial(Lt, Z, inferior= False)  
    # si despejamos nuevamente obtenemos Vt 
    V = traspuesta(Vt) 
    # trasponemos Vt, luego W = YV    
    W = multMat(Y,V)

    return W
'''
def pinvEcuacionesNormales(X, L, Y):
    """
    Calcula W usando las ecuaciones normales

    Parámetros:
    X: matriz de embeddings de entrenamiento n x p rango completo
    L: L de Cholesky según el caso que corresponda
    Y: matriz m x p de targets de entrenamiento

    Retorna: W
    """
    if esVacia(X) or esVacia(Y):
        return None
    n, p = X.shape
    m = Y.shape[1]
    if m != p:
        return None

    if n > p:
        # resolvemos (XtX) U = Xt
        # reemplazamos XtX por su descomposición Cholesky
        # LLt U = Xt
        Xt = traspuesta(X)
        Z = res_tri_matricial(L, Xt, inferior= True)
        Lt = traspuesta(L)
        U = res_tri_matricial(Lt, Z, inferior= False)
        W = multMat(Y,U)

    elif n < p:
        # Resolvemos V (XXt) = Xt,
        # reemplazamos XXt por su descomposición Cholesky obteniendo :
        # V(LLt) = xt, si trasponemos de ambos lados =>  LLt Vt = X
        Lt = traspuesta(L)
        # resolvemos el sistema triangular
        Z = res_tri_matricial(L, X, inferior= True)
        # asi llegamos a Lt Vt = Z
        Vt = res_tri_matricial(Lt, Z, inferior= False)  
        # si despejamos nuevamente obtenemos Vt 
        V = traspuesta(Vt) 
        # trasponemos Vt, luego W = YV    
        W = multMat(Y,V)
    else:
        '''opción A
        # pX = inversa(X)
        Xinv = inversa(X)
        W = multMat(Y, Xinv)
        '''
        #opción B
        #resolvemos el sistema WX = Y, si trasponemos de ambos lados XtWt = Yt
        Xt = traspuesta(X)
        Yt = traspuesta(Y)
        #Usamos QR para descomponer Xt = QR
        Q, R = QR_con_GSTP(Xt)
        # QRWt = Yt
        # Q matriz ortogonal por lo tanto Q-1 = Qt
        Qt = traspuesta(Q)
        QtYt = multMat(Qt, Yt)
        # RWt = QtYt
        Wt = res_tri_matricial(R, QtYt, inferior=False)
        W = traspuesta(Wt)

    return W
# 3
'''
version vieja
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
'''

def pinvSVD(U, S, V, Y):
    """
    Calcula W usando la descomposición SVD de X_train
    
    Parámetros:
    U: matriz n x n de la SVD de X (n x p) con n < p y rango completo
    S: matriz n x p con los valores singulares
    V: matriz p x p de la SVD de X
    Y: matriz m x p de targets de entrenamiento
    
    Retorna: W de tamaño m x n
    """
    n = min(S.shape)
    
    # construimos sigma como matriz diagonal n x n con los valores singulares
    Sigma1 = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        Sigma1[i, i] = S[i, i]

    # pS es la pseudoinversa de Sigma1 (contiene los valores singulares), se obtiene reemplazando los elementos 
    # no nulos Sigma1[i,i] en la diagonal por 1/Sigma1[i,i]
    pS = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        if abs(Sigma1[i,i]) > 1e-15:
            pS[i, i] = 1.0 / Sigma1[i,i]
    
    # U = [U1 U2] donde U1 = U (ya que U es n x n)
    # V = [V1 V2] donde V1 son las primeras n columnas, V2 las restantes p-n columnas
    V1 = V[:, :n]   # V1: p x n

    # para obtener W resolvemos W = Y @ pX donde pX = V1 @ pS @ Ut
    VpS = multMat(V1, pS)  # p x n
    Ut = traspuesta(U)  
    pX = multMat(VpS, Ut) 
    W = multMat(Y, pX)  
    
    return W
# 4
'''
version vieja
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
'''

def pinvHouseHolder(Q, R, Y):
    """
    Calcula W usando la descomposición QR HH de Xt

    Parámetros:
    Q, R: descomposición QR via housholder de Xt ( X es n x p con n < p de rg(X) = n)
    Y: matriz m x p de targets de entrenamiento

    Retorna: W
    """
    Qt = traspuesta(Q)
    # Llamamos pX a la pseudoinversa de X y resolvemos pX @ Rt = Q
    # si trasponemos de ambos lados => R @ pXt = Qt
    pXt = res_tri_matricial(R, Qt, inferior=False)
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

