import numpy as np
import os #Para el TP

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
    # sin necesidad de indexar elementos (pitonico....)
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
    #recorremos cada fila una unica vez y la colocamos como columna en At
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

    if esVacia(A) or vecVacio(x):  ### chequearrrrr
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
    # misma logica que en dotProduct, usamos zip para aprovechar rendimiento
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
    """m = len(v)
    n = len(u)
    # creamos matriz A de m x n
    A = np.zeros((m,n))
    # generamos todas las combinaciones v[i] × u[j]
    for i in range(m):
        for j in range(n):
            A[i,j]=v[i]*u[j]
    return A"""
    v = np.array(v)
    u = np.array(u) #forzamos conversion a np array 
    return v[:, None] * u[None, :]
    # convertimos a v en un vector columna y a u en vector fila
    # haciendolo de esta manera aprovechamos como numpy trata a los arrays
    #(numpy usa C internamente por lo que esto reduce mucho tiempo de calculo)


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
        return errores(A, B,tol)     ### le agregué el parámetro de tol a errores que de igual manera era aux asi la reutilizamos
    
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
    X: Lista de vectores => array de R^n x R^m (CHEQUEAR)
    p: orden de la norma

    Retorna: Una lista de tamaño n, con cada vector normalizado.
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
        x_random = np.random.randn(len(A[0]))
        x_normalizado = x_random / norma(x_random, p)       
        
        Ax = multMatVec(A,x_normalizado)
        actual = norma(Ax,q)
        if actual > maxNorma:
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

    Retorna: El numero de condicion de A con la norma inducida p.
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
    CHEQUEAR, LOS COMENTARIOS NO QUEDARON MUY BIEN :(
    Parámetros:
    A: matriz de R^n x R^n

    Retorna: La decomposicion LU de A (L triangular inferior con 1s en la diagonal, U triangular superior, ambas de nxn) 
    """
    if A is None: #Si A es None no existe descomposicion
        return None, None, 0
    
    # inicializo variables
    cantOP = 0
    m, n = A.shape
    Ac = A.copy().astype('float64')

    if m != n or esVacia(A): #si A no es cuadrada o si es vacia no existe descomposicion
        return None, None, cantOP
    
    for c in range(n - 1): 
        #chequeo que el elemento que voy a usar de pivot (va a dividir) no sea nulo, si lo fuera no existe descomposicion LU
        pivot = Ac[c,c]
        if abs(pivot) < 1e-12:
            return None, None, 0
        #"triangulo la matriz", para cada pivot hago que todos los elementos debajo de este sean cero
        #=> para el pivot en la posicion [c,c] de Ac, para toda fila f debajo del pivot mi coeficiente es: Ac[f,c]/pivot
        #y uso el coeficiente para restar la fila f - la fila c* coeficiente
        for f in range(c+1, n):
            coef = Ac[f,c]/ pivot #calcula coeficiente
            Ac[f,c] = coef #guarda el coeficiente en el lugar del pivot
            cantOP +=1
            base = Ac[c, c+1:] #base es la parte de la fila del pivote que es relevante (todo lo anterior son ceros x el armado de la funcion
            filaf = Ac[f, c+1:] # fialf es la parte relevante de las filas por debajo del pivot (de las filas a modificar)
            largo = len(base) #la cantidad de elementos que tienen mis 2 tramos de fila
            for k in range(largo): #le resta a todas las filas debajo del pivot la multiplicacion de la fila del pivot por el coeficiente (coef)
                filaf[k] -= coef * base[k]
                cantOP +=2

    for i in range(n): #Chequea que ningun elemento de la diagonal de U sea cero (sino fallo la descomposicion)
        if abs(Ac[i,i]) < 1e-12:
            return None, None, 0

    # Inicializo las matrices L y U con ceros
    L = np.zeros((n,n)) 
    U = np.zeros((n,n)) 

    for i in range(n): #Armos las matrices L y U con los valores que estan actualmente en Ac, tal que L y U cumplan con las condiciones para que la decomposicion se valida
        for j in range(n):
            if i > j:
                L[i,j] = Ac[i,j]
            elif i == j:
                L[i,j] = 1.0
                U[i,j] = Ac[i,j]
            else:
                U[i,j] = Ac[i,j]

    return L, U, cantOP #devuelvo L, U y la cantidad de operaciones que me tomo hacer la descomposicion

def res_tri(L, b, inferior=True):
    """
    Parámetros:
    L: matriz triangular superior o inferior NO SE SI ES DE R^n x R^n O SI PUEDE SER RECTANGILAR
    b: vector de R^n
    inferior=True, determina si L es inferior o superior

    Retorna: La solucion al sistema Lx = b.
    """
    if vecVacio(b) or esVacia(L):
        return None
    n = len(b)
    x = np.zeros(n)
    
    if inferior: #Calcula si L es triangular inferior
        for i in range(n): #para cada fila calcula x, usando los datos de las filas anteriores
            fila = L[i]
            pivote = fila[i]
            if abs(pivote) < 1e-15: # Si algun pivote es cero la descomposicion no tiene sentido 
                return None
            suma = sum(a * xi for a, xi in zip(fila[:i], x[:i]))
            x[i] = (b[i] - suma) / pivote
    else:  #Calcula para L triangular superior (analogo)
        for i in range(n-1, -1, -1):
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
    
    for j in range(n): # con el for calcula cada una de las columndas de la inversa de A, resolviendo A*xj = ej (donde ej es el canonico j) (recuerdo que A = LU)
        b = np.zeros(n)
        b[j] = 1
        y = res_tri(L, b, inferior=True) #resulve L*yj = ej
        x = res_tri(U, y, inferior=False) #resuelvo U*xj = yj
        for i in range(n):#agrego la columna recien calculada
            Ai[i,j] = x[i]
    
    return Ai

def calculaLDV(A):
    """
    Parámetros:
    A: matriz de R^n x R^n

    Retorna: La descomposicion LDV de A, A = LDV. (DV = U para la descomposicion LU de A) y la cantidad de operaciones que toma
    """
    L, U, opLU = calculaLU(A) #ACA SE INCLUYE SI A ES VACIO, calculo A = LU
    if L is None:
        return None, None, None, opLU

    #inicializo variables
    n = U.shape[0]
    D = np.zeros((n, n))
    V = np.zeros((n, n))
    
    for i in range(n): #Separo D (la diagonal de U) de V
        pivote = U[i,i] #para cada fila f, tomo U[f,f], elemento de la diagonal de U que va a ir a la diagonal en [f,f] de D
        D[i,i] = pivote
        for j in range(i, n): #Luego si el elemento no es cero, divido los elementos siguientes sobre este y los agrego a V, sino, agrego un cero a V
            if abs(pivote) > 1e-12:
                V[i,j] = U[i,j] / pivote
            else:
                V[i,j] = 0
    
    return L, D, V #Devulvo la descomposicion LDV de A (cant ops noooooo)

def esSDP(A, atol=1e-10):
    """
    Parámetros:
    A: matriz de R^n x R^n
    atol, tolerancia para que 2 numeros sean iguales

    Retorna: Un booleano que indica si A es Simétrica Definida Positiva
    """
    if esVacia(A):
        return False
    
    n, m = A.shape
    if n != m: #Si a no es cuadrada no es SDP
        return False
    
    for i in range(n): #Chequeo que A sea simetrica
        for j in range(n):
            if abs(A[i,j] - A[j,i]) > atol:
                return False
    
    result = calculaLDV(A) #Si no existe descomposicion LDV entonces A no es SDP
    if result[0] is None:
        return False
    
    L, D, V = result
    
    for i in range(n): #Verificado lo anterior, A es SDP sii los elementos de D de la descomposicion LDV de A son positivos (>0)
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
        
        ### si la normaV < tol es columna ld (CHEQUEAR lo de devolver matrices nxr y n_ops etc)
        # pq si hay caso ld está mal que haya col de ceros en una ortogonal ¿?
        # se supone que trabajamos en rango completo anywayss 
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
        
        for j in range(k,n):
            col = R[k:m, j]
            dot = dotProduct(u, col)
            R[k:m, j] = col - 2* dot* u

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
        res = np.array([0.0]*len(w)) 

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
        return None
    n = A.shape[0]
    v = np.random.randn(n)                    # generamos vector incial aleatorio
    w = tl(A,tol, tl(A, tol, v))              # aplicamos dos veces la transformacion lineal
    e = dotProduct(w, v)                      # medimos convergencia (e ≈ 1 si w y v tienen la misma dirección)         
    k = 0

    # iteramos hasta que la dirección del autovector converja o lleguemos al máximo
    while np.abs(e - 1) > tol and k < K:
        v = w                                 # actualizamos el vector anterior
        w = tl(A,tol, tl(A, tol, v))          # aplicamos A^2 nuevamente
        e = dotProduct(w, v)
        k += 1
    
    # calculamos el autovalor dominante
    lambda_ = dotProduct(w, multMatVec(A, w))    

    return w , lambda_, k                                           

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
        return None, None
    
    # obtenemos el autovalor dominante y su autovector asociado
    v1, lambda1, _ = metpot2k(A, tol, K)
    e1 = identidad(len(v1))[:,0]                # vector canónico e1

    # construimos Hv1 reflexión de Householder que alinea v1 con e1.
    # si la norma 2 de e1-v1 es menor a la tolerancia no se necesita reflexión.
    if norma(e1-v1, 2) > tol:
        Hv1 = identidad(n) - (2*outerProduct(e1-v1, e1 -v1))/ norma(e1-v1, 2) ** 2 
    else:
        Hv1 = identidad(n)                        
    
    # caso base
    if n == 2:                                 
        S = Hv1
        D = multMat(Hv1, multMat(A, Hv1))       # aplicamos Hv1 (como es simétrica al ser HH : Hv1 = Hv1^t)

    else:
    # paso recursivo
        B = multMat(Hv1, multMat(A, Hv1))
        C = B[1:n, 1:n]                         # submatriz (n-1) x (n-1) 
        filas = C.shape[0]
        for i in range(filas):                  # elimina errores de redondeo para no perder la simetría
            for j in range(i+1, filas):
              v = 0.5 * (C[i, j] + C[j, i])
              C[i, j] = v
              C[j, i] = v
        S_tilde, D_tilde = diagRH(C, tol, K)    # diagonalizamos C
        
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
    ### máscara booleana: True donde el valor aleatorio < thres ( sería <= no?? )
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

    if m >= n : # calculamos primero V
        V = autovectores[:, indices_validos]
        B = multMat(A, V)                                    # encontramos Û haciendo A V̂ = B = Û Σ̂. 
        U = np.zeros((m, r))                                 # normalizamos cada columna de B dividiendo 
        for j in range(r):                                   # por el valor singular correspondiente
            U[:, j] = B[:, j] / S[j]     

    else:       # calculamos primero U 
        U = autovectores[:, indices_validos]
        B = multMat(AT, U)                                   # V = Aᵀ @ U @ Σ⁻¹
        V = np.zeros((n, r))                                 # las columnas de V son las columnas de B normalizadas 
        for j in range(r):
            V[:, j] = B[:, j] / S[j]  

    return U, S, V

"""Funciones del Trabajo Práctico"""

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

def res_tri_matricial(A, B, inferior=True):
    """
    Versión para matrices triangulares rectangulares
    A: matriz triangular (m x n)
    B: matriz (m x p)  
    Devuelve X: matriz (n x p)
    """
    if esVacia(A) or esVacia(B):
        return None
    
    m, n = A.shape
    p = B.shape[1]
    
    if B.shape[0] != m:
        return None
    
    X = np.zeros((n, p))
    
    if inferior:
        # Triangular inferior
        for i in range(min(m, n)):
            for j in range(p):
                suma = 0.0
                for k in range(i):
                    suma += A[i, k] * X[k, j]
                if abs(A[i, i]) < 1e-15:
                    X[i, j] = 0.0
                else:
                    X[i, j] = (B[i, j] - suma) / A[i, i]
    else:
        # Triangular superior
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

# Editamos la funcion del labo 1 para que pueda recibir un tol de parametro
def matricesIgualesTP(A,B, tol):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    else:
        return errores(A, B, tol)  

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
        v = A[:, j].astype(float).copy()                 # en v guardamos la columna j de A y la ortogonalizamos
        for i in range(j):                 # restamos las proyecciones sobre las columnas anteriores de Q
            R[i, j] = dotProduct(Q[:, i], A[:, j])            # cuánto se proyecta v sobre Q[:,i]
            v -= R[i, j] * Q[:, i]                     # restamos esa proyección de v

        normaV = norma(v, 2)                                  # calculamos la norma de v
        
        ### si la normaV < tol es columna ld (CHEQUEAR lo de devolver matrices nxr y n_ops etc)
        # pq si hay caso ld está mal que haya col de ceros en una ortogonal ¿?
        # se supone que trabajamos en rango completo anywayss 
        if normaV < tol:
            R[j, j] = 0
            Q[:, j] = 0
        # columnas li: en R guardamos la norma y normalizamos cada columna de Q
        else:
            R[j, j] = normaV
            Q[:, j] = v / normaV
    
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

def pinvHouseHolder(Q, R, Y):
    """
    Calcula W usando la descomposición QR de xt
    Q, R, Y
    Devuelve W
    """
    _, n = R.shape
    Q_reducida = Q[:, :n]
    R_reducida = R[:n, :]
    Qt_reducida = traspuesta(Q_reducida)

    pXt = res_tri_matricial(R_reducida, Qt_reducida, inferior=False)
    pX = traspuesta(pXt)
    W = multMat(Y, pX)
    
    return W

def pinvGramSchmidt(Q, R, Y):
    """
    Calcula W usando la descomposición QR de xt
    Q, R, Y
    Devuelve W
    """
    Qt = traspuesta(Q)
    pXt = res_tri_matricial(R, Qt, inferior=False)
    pX = traspuesta(pXt)
    W = multMat(Y, pX)
    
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

def calcular_metricas_completas(M, nombre_metodo):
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
