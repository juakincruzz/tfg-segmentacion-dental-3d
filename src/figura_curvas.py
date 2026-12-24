"""Dibuja las curvas de pérdida de PointNet++ con los dos splits.

Uso:
    python src/figura_curvas.py resultados/pointnet2_propio_150/registro.csv \
        resultados/pointnet2_oficial_150/registro.csv  \
        --salida resultados/figura_curvas.png

Panel izquierdo: pérdida de entrenamiento por época.
Panel derecho: pérdida de validación por época.

Los dos paneles comparten la escala vertical, que es logarítmica, para
poder comparar ambas pérdidas y detectar el sobreajuste.

En el panel de validación se marcan la época con menor pérdida (círculo)
y la del modelo seleccionado, con el mayor mIoU sin terceros molares (rombo).
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# Colores y estilos de línea para distinguir los splits.
ESTILOS = {
    "propio": {
        "color": "#2a78d6",
        "linestyle": "-",
        "label": "Split propio",
    },
    "oficial": {
        "color": "#eb6834",
        "linestyle": "--",
        "label": "Split oficial",
    }
}

COLUMNAS = ("perdida_train", "perdida_val", "miou_val_sin_3m")

def leer_registro(ruta):
    """Devuelve las épocas y las columnas necesarias del registro."""
    datos = {"epoca": []}
    datos.update({columna: [] for columna in COLUMNAS})
    
    with open(ruta, newline="", encoding="utf-8") as fichero:
        lector = csv.DictReader(fichero)

        faltan = [c for c in COLUMNAS if c not in (lector.fieldnames or [])]

        if faltan: 
            raise ValueError(f"Faltan columnas en {ruta}: {faltan}")

        for fila in lector:
            datos["epoca"].append(int(fila["epoca"]))

            for columna in COLUMNAS:
                datos[columna].append(float(fila[columna]))

    if not datos["epoca"]:
        raise ValueError(f"El registro está vacío: {ruta}")

    return datos


def dibujar(registros, ruta_salida):
    """Dibuja los dos paneles y guarda la figura"""

    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(9, 3.7), sharex = True, sharey = True)

    for split, datos in registros.items():
        estilo = ESTILOS[split]
        epocas = datos["epoca"]
        perdida_val = datos["perdida_val"]
        mious = datos["miou_val_sin_3m"]

        ax_train.plot(epocas, datos["perdida_train"], linewidth = 1.6, **estilo)
        ax_val.plot(epocas, perdida_val, linewidth = 1.6, **estilo)

        # Época con menor pérdida y época del modelo seleccionado.
        i_min = min(range(len(epocas)), key = lambda i: perdida_val[i])
        i_sel = max(range(len(epocas)), key = lambda i: mious[i])

        for indice, marcador in ((i_min, "o"), (i_sel, "D")):
            ax_val.scatter(
                epocas[indice],
                perdida_val[indice],
                s = 48,
                marker = marcador,
                color = estilo["color"],
                edgecolor = "black",
                linewidth = 0.9,
                zorder = 3
            )

        print(
            f"{estilo['label']}: "
            f"menor pérdida de validación = {perdida_val[i_min]:.4f} "
            f"(época {epocas[i_min]}), "
            f"modelo seleccionado = época {epocas[i_sel]} "
            f"(pérdida = {perdida_val[i_sel]:.4f}, mIoU = {mious[i_sel]:.4f})"
        )

        ax_train.set_title("Entrenamiento", fontsize = 11)
        ax_val.set_title("Validación", fontsize = 11)
        ax_train.set_ylabel("Pérdida (escala logarítmica)")

        # Leyenda de los splits y leyenda de las marcas.
        ax_train.legend(frameon = False, loc = "upper right")

        marcas = [
            Line2D([], [], marker = m, linestyle = "", markersize = 6.5,
                   markerfacecolor = '#bbbbbb', markeredgecolor = 'black', label = t)
            for m, t in (("o", "Menor pérdida"), ("D", "Modelo seleccionado"))
        ]
        ax_val.legend(handles = marcas, frameon = False, loc = "upper right")

        # Formato común de los dos paneles.
        ax_train.set_yscale("log")

        for ax in (ax_train, ax_val):
            ax.set_xlabel("Época")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis = "y", color = "#e0e0e0", linewidth = 0.8)
            ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
            )
            ax.tick_params(labelleft = True)
            ax.set_axisbelow(True)

        fig.tight_layout()

        # Guardar como PDF vectorial o PNG de alta resolución.
        ruta_salida = Path(ruta_salida)
        ruta_salida.parent.mkdir(parents = True, exist_ok = True)
        fig.savefig(ruta_salida, dpi = 200, bbox_inches = "tight")
        plt.close(fig)

        print(f"Figura guardada en {ruta_salida}")

def main():
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])

    parser.add_argument("propio", type = Path, help = "registro.csv del split propio")
    parser.add_argument("oficial", type = Path, help = "registro.csv del split oficial")
    parser.add_argument(
        "--salida",
        type = Path,
        default = Path("resultados/figura_curvas.pdf"),
        help = "ruta de salida de la figura"
    )

    args = parser.parse_args()

    dibujar(
        {
            "propio": leer_registro(args.propio),
            "oficial": leer_registro(args.oficial)
        },
        args.salida
    )


if __name__ == "__main__":
    main()