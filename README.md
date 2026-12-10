# Red Neuronal Lineal: clasificación de perros y gatos con pseudoinversas

Trabajo Práctico 2 de **Álgebra Lineal Computacional** (2.º cuatrimestre 2025), Licenciatura en Ciencias de Datos, FCEN – UBA.

Una capa lineal `W` clasifica imágenes de perros y gatos a partir de *embeddings* de EfficientNet. Los pesos se calculan resolviendo el problema de mínimos cuadrados

```
min_W ‖Y − W·X‖²   →   W = Y·X⁺
```

donde `X⁺` es la pseudoinversa de Moore-Penrose de la matriz de embeddings. El foco del trabajo es **implementar desde cero** las descomposiciones matriciales (sin usar las funciones de `numpy.linalg` en las implementaciones propias) y comparar cuatro formas de calcular `X⁺`.

**Grupo MatricialesIPYNB:** Giuliana Micaela Melian, Micaela Abril Muhafra y Francisco Margitic.

## Métodos implementados

| Método | Funciones principales en `alc.py` |
|---|---|
| Ecuaciones normales con Cholesky | `calculaCholesky`, `pinvEcuacionesNormales` |
| SVD | `svd_reducidaTP`, `svd_completaTP`, `pinvSVD` |
| QR con Gram-Schmidt | `QR_con_GSTP`, `pinvGramSchmidt` |
| QR con Householder | `QR_con_HH`, `pinvHouseHolder` |

Además: `cargarDataset` (lectura de embeddings), `esPseudoInversa` (verifica las 4 condiciones de Moore-Penrose), `crear_matriz_de_confusion` y `calcular_metricas`.

## Resultados

Evaluación sobre 1000 embeddings de validación (500 gatos y 500 perros).

| Método | Accuracy | Recall gatos | Recall perros |
|---|---|---|---|
| Ecuaciones normales (Cholesky) | 68,4 % | 66,8 % | 70,0 % |
| QR con Gram-Schmidt | 68,4 % | 66,8 % | 70,0 % |
| QR con Householder | 68,4 % | 66,8 % | 70,0 % |
| SVD (entrenada con la mitad del train) | 68,0 % | 67,6 % | 68,4 % |

Los cuatro métodos dan resultados prácticamente idénticos. Esto es esperable: si `X⁺` es única, cualquier método estable debe devolver la misma matriz. Además, los embeddings de EfficientNet resultaron bien condicionados (número de condición ≈ 383), por lo que las ecuaciones normales y Gram-Schmidt no sufrieron problemas de estabilidad.

La diferencia real está en el **tiempo de cómputo**:

| Método | Descomposición | Cálculo de W |
|---|---|---|
| Ecuaciones normales (Cholesky) | ≈ 16 min | ≈ 28 min |
| QR con Gram-Schmidt | ≈ 15 min | ≈ 22 min |
| QR con Householder | ≈ 31 min | ≈ 19 min |
| SVD (mitad del train) | ≈ 2 h 28 min | ≈ 6 s |

Nuestra SVD resultó el cuello de botella (por las llamadas recursivas de `diagRH`), así que la entrenamos con un subconjunto de 500 gatos y 500 perros. Estimamos que descomponer el train completo llevaría unas 10 horas. El análisis completo está en la *Síntesis final* del notebook.

## Estructura del repositorio

```
ALC2025/
├── alc.py                      # Biblioteca con todas las funciones del TP y del laboratorio (versión de la reentrega)
├── Matriciales.ipynb           # Notebook: evaluación, matrices de confusión, métricas, tiempos y síntesis
├── cats_and_dogs/              # Embeddings de EfficientNet (train/ y val/, cada una con cats/ y dogs/)
├── W_calculadas_menos_SVD.npz  # Pesos W precalculados con Cholesky, Gram-Schmidt y Householder
├── docs/
│   ├── enunciado_tp2c2025.pdf
│   ├── slides_presentacion_TP.pdf
│   └── cambios_reentrega.txt   # Cambios realizados para la reentrega
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo

1. Clonar el repositorio e instalar dependencias:
   ```bash
   git clone https://github.com/Margitic/ALC2025.git
   cd ALC2025
   pip install -r requirements.txt
   ```
2. Abrir `Matriciales.ipynb` desde la carpeta del repo. El notebook ya incluye los gráficos y resultados guardados, así que se puede leer directamente en GitHub sin ejecutar nada.
3. Para reproducirlo: la segunda celda de código recalcula todas las `W` desde cero con las implementaciones propias, lo que lleva varias horas (sobre todo la SVD). Los pesos de Cholesky, Gram-Schmidt y Householder están guardados en `W_calculadas_menos_SVD.npz` y se pueden cargar con `np.load` para evitar ese cálculo.

## Dataset

Embeddings de EfficientNet-B3 precalculados para imágenes de perros y gatos, provistos por la cátedra: 1536 dimensiones por imagen. El train tiene 2000 imágenes y la validación 1000. Están incluidos en `cats_and_dogs/` para que el notebook corra sin pasos extra.

## Reentrega

Los cambios hechos tras la devolución de la primera entrega están descriptos en [`docs/cambios_reentrega.txt`](docs/cambios_reentrega.txt): `calculaCholesky` devuelve una sola matriz, `pinvEcuacionesNormales` contempla los tres casos del algoritmo 1, se implementó `svd_completaTP`, `QR_con_HH` acepta matrices anchas y devuelve la versión reducida, y se agregaron tablas de métricas.

## Tecnologías

Python · NumPy (solo para estructuras de datos y comparación) · Matplotlib · Seaborn · Jupyter Notebook
