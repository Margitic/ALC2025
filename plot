#%% Segunda parte: graficar todos los ajustes superpuestos

# Diccionario de parámetros iniciales (ya definido antes, pero lo repito para claridad)
parametros_iniciales_dict = {
    '200g.txt': [3, 1.6, 1, 0],
    '150g.txt': [2, 1.6, 1, 0.15],
    '80g.txt':  [2, 2, 2, 2],
    '40g.txt':  [1, 1, 1.5, 1],
    '100g.txt': [2, 1.6, 2, 0.15],
}

eje_x = []          # tiempos de cada dataset (para graficar)
eje_y_opt = []      # parámetros ajustados
nombres = []        # nombres para la leyenda

for señal in datos.keys():
    a, b = 200, 300
    print(f"Procesando {señal}...")
    x_datos = datos[señal][:, 0][a:b]
    y_datos = datos[señal][:, 1][a:b]
    p0 = parametros_iniciales_dict[señal]

    # Ajuste con curve_fit
    popt, pcov = curve_fit(modelo, x_datos, y_datos, p0=p0)
    
    # Guardamos resultados
    eje_x.append(x_datos)
    eje_y_opt.append(popt)      # parámetros óptimos
    nombres.append(señal)

# Graficar todas las curvas juntas
plt.figure(figsize=(12, 8))
colores = ['purple', 'red', 'blue', 'green', 'orange']

for i, (x, params, nombre) in enumerate(zip(eje_x, eje_y_opt, nombres)):
    y_ajustado = modelo(x, *params)
    plt.plot(x, y_ajustado, color=colores[i], linewidth=1.5, label=f'm = {nombre}')

plt.ylabel('Señal [V]', fontsize=14)
plt.xlabel('Tiempo [s]', fontsize=14)
plt.legend(loc='best', fontsize=10)
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
