#Matriz de confusión
import numpy as np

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

def analisis_MDC(M):  # solo para ir guardando las cosas que hay que analizar creo ¿?

    TP = M[0,0]
    FN = M[0,1]
    FP = M[1,0]
    TN = M[1,1]

    accuracy = (TP + TN) / (TP + TN + FP + FN)   # porcentaje total de clasificaciones correctas
    precision_gatos = TP / (TP + FP)             # cuantos de las pred eran realmente gatos
    precision_perros = TN / (TN + FN)            # cuantos de las pred eran realmente perros
    reconocimiento_gatos = TP / (TP + FN)        # cant de gatos reales que identificamos
    reconocimiento_perros = TN / (TN + FP)       # cant de perros reales que identificamos
    # hay que chequear la división por cero i guess

    return accuracy, precision_gatos, precision_perros, reconocimiento_gatos, reconocimiento_perros
    
    # cuando tengamos las matrices de confusion de los 4 métodos, habría que ver cual tiene mejor accuracy, si alguno
    # es mejor para perros o para gatos etc..