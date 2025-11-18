import numpy as np
import os 

def cargarDataset(carpeta, subset_size=None):
    # ubicados los archivos usando os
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

    return X_train, Y_train, X_val, Y_val


# Probar con un conjunto muy pequeño primero
X_train, Y_train, X_val, Y_val = cargarDataset(carpeta, subset_size=100)

X_trainT = traspuesta(X_train)

# Probar QR con el subconjunto pequeño  
Q, R = QR_con_HHTP(X_trainT)  # También necesita transposición