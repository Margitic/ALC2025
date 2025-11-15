import numpy as np
from Modulo import *
from funcionesTP import *

# Cargar las matrices W desde el archivo
    #W ecuaciones normales
datos_en = np.load('pesos_ecuaciones_normales.npz') #Datos de las ecuaciones normales
W_en_cargada = datos_en['W'] #W de las ecuaciones normales ya guardada

    #W gram Schmidt
datos_gs = np.load('pesos_gram_schmidt.npz') #Datos de Gram-Schmidt
W_gs_cargada = datos_gs['W'] #W de las ecuaciones normales ya guardada


#cargar el archivo xval usando el punto 1 del TP
Xt, Yt, X_val, Y_val = cargarDataset (carpeta)

# O para el archivo con múltiples matrices
# datos = np.load('todas_las_matrices_W.npz')
# W_ecuaciones_cargada = datos['W_ecuaciones']
# W_svd_cargada = datos['W_svd']  # etc.

print(f"W de ecuaciones normales cargada - Dimensiones: {W_en_cargada.shape}")
print(f"W de Gram-Schmidt cargada - Dimensiones: {W_gs_cargada.shape}")

#Calculamos las predicciones Y de cada método
    #Y_pred de ecuaciones normales
Y_pred_en = multMat (W_en_cargada, X_val)
print(f"Y de ecuaciones normales calculada - Dimensiones:  {Y_pred_en.shape}")

    #Y_pred de Gram-Schmidt
Y_pred_gs = multMat (W_gs_cargada, X_val)
print(f"Y de Gram-Schmidt calculada - Dimensiones:  {Y_pred_gs.shape}")

#Guardamos las predicciones Y
    #Archivo ecuaciones normales
nombre_archivo_en = 'Y_pred_en.npz' #El nombre del archivo donde guardaremos la Y de prediccion de las ecuaciones normales
#Guardamos el resultado de Y_pred de las ecuaciones normales
np.savez(
    nombre_archivo_en,
    Y_pred=Y_pred_en
)
print(f"Matriz de predicciones de ecuaciones normales guardada como: {nombre_archivo_en}")

    #Archivo Gram-Schmidt
nombre_archivo_gs = 'Y_pred_gs.npz' #El nombre del archivo donde guardaremos la Y de prediccion de Gram-Schmidt
#Guardamos el resultado de Y_pred de las ecuaciones normales
np.savez(
    nombre_archivo_gs,
    Y_pred=Y_pred_gs
)
print(f"Matriz de predicciones de Gram-Schmidt guardada como: {nombre_archivo_gs}")

