import numpy as np
from Modulo import *
from funcionesTP import *

# Cargar las matrices W desde el archivo
    #W ecuaciones normales
datos_en = np.load('pesos_ecuaciones_normales.npz') #Datos de las ecuaciones normales
W_en_cargada = datos_en['W'] #W de las ecuaciones normales ya guardada

    #W Gram Schmidt
datos_gs = np.load('pesos_gram_schmidt.npz') #Datos de Gram-Schmidt
W_gs_cargada = datos_gs['W'] #W generada con Gram-Schmidt con QR ya guardada

    #W House Holder
datos_hh = np.load('pesos_householder.npz') #Datos de Gram-Schmidt
W_hh_cargada = datos_hh['W'] #W generada con HouseHolder con QR ya guardada


#cargar el archivo xval usando el punto 1 del TP
Xt, Yt, X_val, Y_val = cargarDataset (carpeta)

print(f"W de ecuaciones normales cargada - Dimensiones: {W_en_cargada.shape}")
print(f"W de Gram-Schmidt cargada - Dimensiones: {W_gs_cargada.shape}")
print(f"W de HouseHolder cargada - Dimensiones: {W_hh_cargada.shape}")

#Calculamos las predicciones Y de cada método
    #Y_pred de ecuaciones normales
Y_pred_en = multMat (W_en_cargada, X_val)
print(f"Y de ecuaciones normales calculada - Dimensiones:  {Y_pred_en.shape}")

    #Y_pred de Gram-Schmidt
Y_pred_gs = multMat (W_gs_cargada, X_val)
print(f"Y de Gram-Schmidt calculada - Dimensiones:  {Y_pred_gs.shape}")

    #Y_pred de HouseHolder
Y_pred_hh = multMat (W_hh_cargada, X_val)
print(f"Y de HouseHolder calculada - Dimensiones:  {Y_pred_hh.shape}")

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
#Guardamos el resultado de Y_pred de QR con Gram-Schmidt
np.savez(
    nombre_archivo_gs,
    Y_pred=Y_pred_gs
)
print(f"Matriz de predicciones de Gram-Schmidt guardada como: {nombre_archivo_gs}")

    #Archivo HouseHolder
nombre_archivo_gs = 'Y_pred_hh.npz' #El nombre del archivo donde guardaremos la Y de prediccion de HouseHolder
#Guardamos el resultado de Y_pred de QR con HouseHolder
np.savez(
    nombre_archivo_hh,
    Y_pred=Y_pred_hh
)
print(f"Matriz de predicciones de HouseHolder guardada como: {nombre_archivo_gs}")

