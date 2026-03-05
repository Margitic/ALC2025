import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# Suponiendo que ya tienes el diccionario residuos_dict con los residuos de cada dataset
# Ejemplo de estructura: residuos_dict = {'200g.txt': array(...), '150g.txt': array(...), ...}

# Crear figura con 2 filas y 3 columnas
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()  # Convertir a lista unidimensional

# Iterar sobre los elementos del diccionario
for i, (señal, residuos) in enumerate(residuos_dict.items()):
    ax = axes[i]
    # Histograma normalizado (densidad)
    ax.hist(residuos, bins=5, edgecolor='black', alpha=0.7, density=True)
    # Curva normal ajustada a los residuos
    mu, std = np.mean(residuos), np.std(residuos)
    x_norm = np.linspace(min(residuos), max(residuos), 100)
    y_norm = norm.pdf(x_norm, mu, std)
    ax.plot(x_norm, y_norm, 'r-', label='Normal ajustada')
    # Etiquetas y título
    ax.set_xlabel('Residuos [s$^2$]', fontsize=12)
    ax.set_ylabel('Densidad', fontsize=12)
    ax.set_title(f'Residuos - {señal}', fontsize=14)
    ax.grid(True, linestyle=':', color='lightgray')
    ax.legend(fontsize=10)

# Ocultar el sexto subplot si hay menos de 6 datasets
if len(residuos_dict) < len(axes):
    axes[-1].axis('off')

plt.tight_layout()
plt.show()
