#Matriz de confusión
import numpy as np

def crear_matriz_de_confusion(Y_pred, Y_val):
    """
    Parámetros:
    Y_pred : las predicciones que se obtienen al aplicar W al set de validación (W @ X_val)
    Y_val: las etiquetas correctas

    Retorna: matriz 2x2 donde se deben contar los casos etiquetados correctamente y aquellos incorrectos
             para las dos clases
    """
    cant_pred = Y_pred.shape[1]
    etiquetas_pred = []
    M = np.zeros((2,2))

    # convertimos las predicciones en clases (elegimos aquella con mayor valor)
    # clase gato (positivo - 0) y clase perro (negativo- 1)

    for i in range(cant_pred):         ### creo que se puede hacer esto con argmax ¿?
        if Y_pred[0,i] > Y_pred[1,i]:
            etiquetas_pred.append(0)   
        else:
            etiquetas_pred.append(1)   
    
    # convertimos las etiquetas reales a clases (asi con np es más eficiente pero no se si se puede usar idk)
    etiquetas_real = np.argmax(Y_val, axis=0)   # [0, 1, 0, 1, ...]
    
    # creamos tuplas y aprovechamos a usar los índices para sumar los casos.
    # M[0,0] = TP gatos que fueron clasificados correctamente
    # M[0,1] = FN gatos que fueron incorrectamente clasificados como perros
    # M[1,0] = FP perros que fueron incorrectamente clasificados como gatos
    # M[1,1] = TN perros que fueron clasificados correctamente

    for real, pred in zip(etiquetas_real, etiquetas_pred):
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