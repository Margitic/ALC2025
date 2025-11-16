import numpy as np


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
    m, n = A.shape
    # chequeamos que A tenga más o igual filas que columnas
    if m < n or esVacia(A):
      return None

    # inicializamos variables
    R = A.copy().astype('float64')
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
      e = identidad(len(x))[:,0]                   # vector canónico e1
      u = x - a * e
      norma_u = norma(u, 2)
      
      if norma_u > tol:
        u = u / norma_u                             #normalizamos u
        Hk = identidad(m-k) - 2*outerProduct(u, u)  # creamos Hk matriz de Householder para la submatriz
        H = identidad(m)                            # matriz de Householder completa
        H[k:m, k:m] = Hk

        #aplicamos la transformación a R y Q
        R = multMat(H, R)
        Q = multMat(Q, H)                           #como H es HH es simétrica por lo tanto H = H^t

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

''' funciones de labo 3 que cumplen con los tests brindados de tupla
    si se usa esta resolucion hay que modificar el test de labo6, diagRH

"  labo 3  "

def norma(x,p):
    """
    Parámetros:
    x: vector en R^n
    p: orden de la norma

    Retorna: Retorna la norma p de x, si x es vacio, devuelve cero.
    """
    if vecVacio(x):
        return 0 ###No se que devolver cuando es vacio :)
    res = 0
    if p == 'inf':
        return max(modulo(x)) #devuelve la norma infinito
    else:
        for i in range(len(x)): #suma el modulo de cada coordenada de x elevada a p
            res += abs(x[i])**p
    return res**(1/p) #toma la raiz de la suma anterior y la devuelve

def normaliza(X,p):
    """
    Parámetros:
    X: Lista de vectores => array de R^n x R^m (CHEQUEAR)
    p: orden de la norma

    Retorna: Una lista de tamaño n, con cada vector normalizado.
    """
    if vecVacio(X):
        return []
    res = [] #crea una lista vacia
    for i in range(len(X)):# agrega a la lista cada uno de los vectores de X normalizado (si xi esta en X, en su lugar devuelve |xi|/||xi||p)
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
    if esVacia(A): #si A es vacia no hay norma
        return 0, None
    maxNorma = 0
    maxVector = None
        
    for _ in range(Np): 
        x_random = np.random.randn(len(A[0])) #creo un vector generado al azar
        x_normalizado = x_random / norma(x_random, p) #lo normalizo

        Ax = multMatVec(A,x_normalizado) #Multiplico A por el vector normalizado
        actual = norma(Ax,q) #calculo la norma q de Ax
        if actual > maxNorma: #busco el maximo de las normas q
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
    res = []
    if p != [1,'inf']:
        return None
    else: 
         res.append(max(sumaColumnaAbs(A)))
         res.append(max(sumaFilasAbs(A)))
    return res
        
    
def condMC(A,p):
    """
    Parámetros:
    A: matriz de R^m x R^n
    p: orden de la norma (||A||p,p)

    Retorna: El numero de condicion de A con la norma inducida p.
    """
    if esVacia(A):
        return 0
    normaA = normaMatMC(A, p, p, 10000) 
    normaInversa = normaMatMC(inversa(A), p, p, 10000)
    return normaA[0]*normaInversa[0] #devuelve cond(A) usando la normaMAtMC


def condExacta(A,p):
    """
    Parámetros:
    A: matriz de R^m x R^n
    p: orden de la norma (||A||p,p,), (p es 1 o infinito)

    Retorna: El numero de condicion de A con la norma p.
    """
    if p == 1:
        return normaExacta(A,p=[1,'inf'])[0]*normaExacta(inversa(A),p=[1,'inf'])[0] #devuelve cond(A) usando normaExacta
    elif p == 'inf':
        return normaExacta(A,p=[1,'inf'])[1]*normaExacta(inversa(A),p=[1,'inf'])[1]
    else:
        return None
    
# Tests norma
print("TESTS NORMA")
assert(np.allclose(norma(np.array([0,0,0,0]),1), 0))
assert(np.allclose(norma(np.array([4,3,-100,-41,0]),"inf"), 100))
assert(np.allclose(norma(np.array([1,1]),2),np.sqrt(2)))
assert(np.allclose(norma(np.array([1]*10),2),np.sqrt(10)))
assert(norma(np.random.rand(10),2)<=np.sqrt(10))
assert(norma(np.random.rand(10),2)>=0)

print("------ÉXITO!!!!\n")

# Tests normaliza
print("TEST NORMALIZA")

# caso borde
# print("---TEST NORMALIZA NULO")
# test_borde = normaliza([np.array([0,0,0,0])],2)
# assert(len(test_borde) == 1)
# assert(np.allclose(test_borde[0],np.array([0,0,0,0])))
# print("------ÉXITO!!!!")

# normaliza norma 2
print("---TEST NORMALIZA 2")
test_n2 = normaliza([np.array([1]*k) for k in range(1,11)],2)
assert(len(test_n2) != 0)
for x in test_n2:
    assert(np.allclose(norma(x,2),1))
print("------ÉXITO!!!!")

# normaliza norma 1
print("---TEST NORMALIZA 1")
test_n1 = normaliza([np.array([1]*k) for k in range(2,11)],1)
assert(len(test_n1) != 0)
for x in test_n1:
    assert(np.allclose(norma(x,1),1))
print("------ÉXITO!!!!")

# normaliza norma inf
print("---TEST NORMALIZA INF")
test_nInf = normaliza([np.random.rand(k) for k in range(1,11)],'inf')
assert(len(test_nInf) != 0)
for x in test_nInf:
    assert(np.allclose(norma(x,'inf'),1))

print("------ÉXITO!!!!\n")

# Tests normaExacta
print("TEST normaExacta")

assert(np.allclose(normaExacta(np.array([[1,-1],[-1,-1]]))[0],2))
assert(np.allclose(normaExacta(np.array([[1,-1],[-1,-1]]))[1],2))
assert(np.allclose(normaExacta(np.array([[1,-2],[-3,-4]]))[0] ,6))
assert(np.allclose(normaExacta(np.array([[1,-2],[-3,-4]]))[1],7))
assert(normaExacta(np.array([[1,-2],[-3,-4]]),2) is None)
assert(normaExacta(np.random.random((10,10)))[0] <=10)
assert(normaExacta(np.random.random((4,4)))[1] <=4)

print("------ÉXITO!!!!\n")

# Test normaMatMC
print("TEST normaMatMC")

nMC = normaMatMC(A=np.eye(2),q=2,p=1,Np=100000)
assert(np.allclose(nMC[0],1,atol=1e-3))
assert(np.allclose(np.abs(nMC[1][0]),1,atol=1e-3) or np.allclose(np.abs(nMC[1][1]),1,atol=1e-3))
assert(np.allclose(np.abs(nMC[1][0]),0,atol=1e-3) or np.allclose(np.abs(nMC[1][1]),0,atol=1e-3))

nMC = normaMatMC(A=np.eye(2),q=2,p='inf',Np=100000)
assert(np.allclose(nMC[0],np.sqrt(2),atol=1e-3))
assert(np.allclose(np.abs(nMC[1][0]),1,atol=1e-3) and np.allclose(np.abs(nMC[1][1]),1,atol=1e-3))

A = np.array([[1,2],[3,4]])
nMC = normaMatMC(A=A,q='inf',p='inf',Np=1000000)
assert(np.allclose(nMC[0],normaExacta(A)[1],rtol=1e-1)) 

print("------ÉXITO!!!!\n")

# Test condMC
print("TEST condMC")

A = np.array([[1,1],[0,1]])
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaMatMC(A,2,2,10000)
normaA_ = normaMatMC(A_,2,2,10000)
condA = condMC(A,2)
assert(np.allclose(normaA[0]*normaA_[0],condA,atol=1e-2))

A = np.array([[3,2],[4,1]])
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaMatMC(A,2,2,10000)
normaA_ = normaMatMC(A_,2,2,10000)
condA = condMC(A,2)
assert(np.allclose(normaA[0]*normaA_[0],condA,atol=1e-2))

print("------ÉXITO!!!!\n")

# Test condExacta
print("TEST condExacta")

A = np.random.rand(10,10)
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaExacta(A)[0]
normaA_ = normaExacta(A_)[0]
condA = condExacta(A,1)
assert(np.allclose(normaA*normaA_,condA))

A = np.random.rand(10,10)
A_ = np.linalg.solve(A,np.eye(A.shape[0]))
normaA = normaExacta(A)[1]
normaA_ = normaExacta(A_)[1]
condA = condExacta(A,'inf')
assert(np.allclose(normaA*normaA_,condA))

print("------ÉXITO!!!!\n")

print("---FINALIZADO LABO 3!---")

'''