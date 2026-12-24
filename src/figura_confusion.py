"""Dibuja la matriz de confusión de un modelo de segmentación semántica.

Uso:
    python src/figura_confusion.py resultados/pointnet2_propio_150/confusion_mejor.csv \
        --salida resultados/figura_confusion_propio.pdf

Cada fila (clase real) se normaliza para sumar 100 %, por lo que la diagonal
es el porcentaje de puntos de cada clase clasificados correctamente.

Los dientes se ordenan siguiendo la arcada, de modo que las confusiones
entre dientes vecinos quedan junto a la diagonal. Una fila en gris indica
que la clase no aparece en el conjunto evaluado.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

# Orden de los dientes a lo largo de cada arcada.
ORDEN = (
    ["encia"]
    + [str(d) for d in (*range(18, 10, -1), *range(21, 29))]
    + [str(d) for d in (*range(48, 40, -1), *range(31, 39))]
)

def leer_confusion(ruta):
    """Lee la matriz (filas: reales, columnas: predichas) en el orden de ORDEN."""
    with open(ruta, newline="", encoding="utf-8") as fichero:
        filas = list(csv.reader(fichero))

    columnas = filas[0][1:]
    etiquetas = [fila[0] for fila in filas[1:]]

    if columnas != etiquetas or sorted(columnas) != sorted(ORDEN):
        raise ValueError(f"Las clases de {ruta} no son las esperadas.")

    matriz = np.array([[int(v) for v in fila[1:]] for fila in filas[1:]])
    indices = [columnas.index(etiqueta) for etiqueta in ORDEN]

    return matriz[np.ix_(indices, indices)]


def dibujar(matriz, ruta_salida, umbral):
    """Dibuja la matriz normalizada por filas y guarda la figura."""
    totales = matriz.sum(axis = 1, keepdims = True)

    porcentajes = np.full(matriz.shape, np.nan)
    np.divide(100 * matriz, totales, out = porcentajes, where = totales > 0)

    fig, ax = plt.subplots(figsize = (9, 8.4))

    # La escala no lineal hace visibles los errores pequeños.
    mapa = plt.get_cmap("Blues").copy()
    mapa.set_bad("#dddddd")

    imagen = ax.imshow(
        porcentajes, cmap = mapa, norm = PowerNorm(0.5, vmin = 0, vmax = 100)
    )

    # Escribir los valores a partir del umbral.
    for i, j in zip(*np.where(np.nan_to_num(porcentajes) >= umbral)):
        valor = porcentajes[i, j]
        ax.text(
            j, i, f"{valor:.0f}",
            ha = "center", va = "center", fontsize = 7,
            color = "white" if valor > 35 else "black"
        )

    nombres = ["Encía"] + ORDEN[1:]
    ax.set_xticks(range(len(ORDEN)), nombres, rotation = 90, fontsize = 8)
    ax.set_yticks(range(len(ORDEN)), nombres, fontsize = 8)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    # Separar la encía y las dos arcadas.
    for posicion in (0.5, 16.5):
        ax.axhline(posicion, color = "#555555", linewidth = 0.8)
        ax.axvline(posicion, color = "#555555", linewidth = 0.8)

    barra = fig.colorbar(imagen, ax = ax, fraction = 0.046, pad = 0.02)
    barra.set_ticks([0, 1, 5, 10, 25, 50, 75, 100])
    barra.set_label("Puntos de la clase real (%)")

    fig.tight_layout()

    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(ruta_salida, dpi = 200, bbox_inches = "tight")
    plt.close(fig)

    print(f"Figura guardada en {ruta_salida}")


def main():
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])

    parser.add_argument("confusion", type = Path, help = "confusion_mejor.csv del experimento")
    parser.add_argument("--salida", type = Path, required = True, help = "ruta de salida de la figura")
    parser.add_argument(
        "--umbral", type = float, default = 2.0,
        help = "porcentaje mínimo para escribir el valor (por defecto, 2)"
    )

    args = parser.parse_args()

    dibujar(leer_confusion(args.confusion), args.salida, args.umbral)


if __name__ == "__main__":
    main()