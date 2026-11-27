"""
Genera una figura cualitativa de PointNet++ sobre escaneos de validación.

Modos de uso:

    # Clasificar todos los escaneos de validación por rendimiento.
    python src/figura_cualitativa.py --split propio --ranking

    # Dibujar varios escaneos concretos.
    python src/figura_cualitativa.py --split propio \
        --ids ID1_lower ID2_upper ID3_lower \
        --salida runs/figuras/cualitativa_propio.png

    # Utilizar los pesos de otra ejecución.
    python src/figura_cualitativa.py --split oficial \
        --pesos runs/pointnet2_oficial/mejor.pt \
        --ranking

Cada fila de la figura contiene tres paneles:

    (a) Referencia: etiquetas FDI originales.
    (b) Predicción: etiquetas FDI predichas por PointNet++.
    (c) Errores: comparación de referencia y predicción.

Las métricas de ranking se calculan sobre los puntos muestreados.
La visualización transfiere las predicciones a los vértices originales
mediante el vecino más cercano.

Solo se utilizan escaneos de validación. No se accede al conjunto de prueba.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import trimesh

from torch_geometric.data import Data

from dataset import EscaneosProcesados, N_CLASES
from modelo import PointNet2Seg
from preprocesar import TABLA_CLASES
from transferencia import transferir_a_vertices

from teeth3ds import (
    dientes_presentes,
    dientes_ausentes,
    leer_anotacion,
)

from figura_ios import (
    ausencia_intercalada,
    mayoria_por_cara,
    ejes_oclusales,
    colores_de_cara,
    elevacion_automatica,
    COLORES,
    UMBRAL_BASE_MM,
)

# Número mínimo de vértices para mostrar una etiqueta predicha.
MIN_VERTICES_ROTULO = 300


# Clases correspondientes a los terceros molares.
# Se obtiene la información desde la tabla original de preprocesado.
TABLA_FDI = TABLA_CLASES.detach().cpu().numpy()

CLASES_TERCEROS = {
    int(TABLA_FDI[fdi])
    for fdi in (18, 28, 38, 48)
}

# Inversa de la tabla de preprocesado: clase 0-32 -> etiqueta FDI.
CLASE_A_FDI = np.full(N_CLASES, -1, dtype=np.int64)

for fdi, clase in enumerate(TABLA_FDI):
    if clase >= 0:
        CLASE_A_FDI[int(clase)] = fdi

if np.any(CLASE_A_FDI < 0):
    raise ValueError("La tabla de conversión no contiene todas las clases.")


def cargar_modelo(ruta_pesos, dispositivo):
    """Carga los pesos entrenados de PointNet++."""

    ruta_pesos = Path(ruta_pesos)

    if not ruta_pesos.is_file():
        raise FileNotFoundError(
            f"No se encuentran los pesos del modelo: {ruta_pesos}"
        )

    modelo = PointNet2Seg().to(dispositivo)

    estado = torch.load(
        ruta_pesos,
        map_location=dispositivo,
        weights_only=True,
    )

    modelo.load_state_dict(estado)
    modelo.eval()

    return modelo


def cargar_validacion(split):
    """Carga exclusivamente los escaneos del conjunto de validación."""

    ruta_split = Path("data/splits") / split / "val.txt"
    ruta_procesado = Path("data/procesado")

    dataset = EscaneosProcesados(
        ruta_split,
        ruta_procesado,
    )

    if len(dataset) == 0:
        raise ValueError("El conjunto de validación está vacío.")

    return dataset


@torch.no_grad()
def predecir(modelo, datos, dispositivo):
    """Predice una clase por punto muestreado."""

    pos = datos.pos.to(dispositivo)

    # El escaneo se procesa individualmente.
    batch = torch.zeros(
        pos.size(0),
        dtype=torch.long,
        device=dispositivo,
    )

    entrada = Data(
        pos=pos,
        batch=batch,
    )

    salida = modelo(entrada)

    # Mismo procedimiento de predicción que en entrenar.py.
    pred = salida.argmax(dim=1)

    return pred.cpu()


def calcular_metricas(y, pred):
    """
    Calcula exactitud, mIoU sin terceros molares e IoU por clase.

    Para el ranking individual se consideran las clases presentes
    en la referencia o en la predicción del escaneo.

    Esto permite penalizar también una clase predicha que no aparece
    en la referencia. La selección de clases es distinta de la usada
    en metricas() de entrenar.py, que solo incluye clases reales.
    """

    y = y.long().cpu()
    pred = pred.long().cpu()

    indices = y * N_CLASES + pred

    confusion = torch.bincount(
        indices,
        minlength=N_CLASES ** 2,
    ).reshape(N_CLASES, N_CLASES).double()

    aciertos = confusion.diag()

    reales = confusion.sum(dim=1)
    predichos = confusion.sum(dim=0)

    union = reales + predichos - aciertos

    iou = torch.full(
        (N_CLASES,),
        float("nan"),
        dtype=torch.float64,
    )

    presentes = union > 0

    iou[presentes] = (
        aciertos[presentes] / union[presentes]
    )

    seleccion = presentes.clone()

    for clase in CLASES_TERCEROS:
        seleccion[clase] = False

    exactitud = (
        aciertos.sum() / confusion.sum()
    ).item()

    miou = (
        iou[seleccion].mean().item()
        if seleccion.any()
        else float("nan")
    )

    clase_37 = int(TABLA_FDI[37])
    clase_47 = int(TABLA_FDI[47])

    iou_37 = iou[clase_37].item()
    iou_47 = iou[clase_47].item()

    return {
        "exactitud": exactitud,
        "miou": miou,
        "iou_37": iou_37,
        "iou_47": iou_47,
    }


def ruta_escaneo(identificador):
    """
    Obtiene las rutas OBJ y JSON a partir de un ID como:

        013NUWYR_lower
    """

    paciente, arcada = identificador.rsplit("_", 1)

    if arcada not in ("upper", "lower"):
        raise ValueError(
            f"Identificador de escaneo no válido: {identificador}"
        )

    carpeta = Path("data") / arcada / paciente

    ruta_obj = carpeta / f"{identificador}.obj"
    ruta_json = carpeta / f"{identificador}.json"

    return ruta_obj, ruta_json, arcada


def obtener_ausencias(identificador):
    """Obtiene las ausencias reales a partir del JSON original."""

    _, ruta_json, arcada = ruta_escaneo(identificador)

    anotacion = leer_anotacion(ruta_json)

    presentes = set(
        dientes_presentes(anotacion["labels"])
    )

    ausentes = [
        fdi
        for fdi in dientes_ausentes(presentes, arcada)
        if fdi % 10 != 8
    ]

    # La función existente detecta el caso de una única
    # ausencia intercalada.
    intercalada = (
        ausencia_intercalada(presentes, arcada) is not None
    )

    # También contemplar escaneos con varias ausencias,
    # de las cuales al menos una sea intercalada.
    if not intercalada:
        intercalada = any(
            fdi - 1 in presentes
            and fdi + 1 in presentes
            and (fdi - 1) // 10 == fdi // 10
            and (fdi + 1) // 10 == fdi // 10
            for fdi in ausentes
        )

    return len(ausentes), intercalada


def formatear(valor):
    """Formatea una métrica, conservando las clases ausentes."""

    if not np.isfinite(valor):
        return "---"

    return f"{valor:.4f}"


def generar_ranking(modelo, dataset, dispositivo, split):
    """Evalúa y ordena los escaneos de validación."""

    filas = []

    for i, datos in enumerate(dataset, start=1):
        pred = predecir(
            modelo,
            datos,
            dispositivo,
        )

        metricas = calcular_metricas(
            datos.y,
            pred,
        )

        n_ausencias, intercalada = obtener_ausencias(
            datos.id
        )

        _, _, arcada = ruta_escaneo(datos.id)

        filas.append({
            "id": datos.id,
            "arcada": arcada,
            "exactitud": metricas["exactitud"],
            "miou": metricas["miou"],
            "ausencias": n_ausencias,
            "intercalada": intercalada,
            "iou_37": metricas["iou_37"],
            "iou_47": metricas["iou_47"],
        })

        print(
            f"\rEvaluados: {i}/{len(dataset)}",
            end="",
            flush=True,
        )

    print()

    # Del mejor al peor según mIoU.
    filas.sort(
        key=lambda fila: (
            np.isfinite(fila["miou"]),
            fila["miou"] if np.isfinite(fila["miou"]) else -1,
        ),
        reverse=True,
    )

    carpeta = Path("runs/figuras")
    carpeta.mkdir(parents=True, exist_ok=True)

    ruta_csv = carpeta / f"ranking_{split}.csv"

    columnas = [
        "id",
        "arcada",
        "exactitud",
        "miou",
        "ausencias",
        "intercalada",
        "iou_37",
        "iou_47",
    ]

    with ruta_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as fichero:

        escritor = csv.DictWriter(
            fichero,
            fieldnames=columnas,
        )

        escritor.writeheader()

        for fila in filas:
            escritor.writerow({
                clave: (
                    ""
                    if isinstance(valor, float)
                    and not np.isfinite(valor)
                    else valor
                )
                for clave, valor in fila.items()
            })

    print("\n=== RANKING DE VALIDACIÓN ===")
    print(f"Split: {split}")
    print()

    encabezado = (
        f"{'ID':<20}"
        f"{'Arcada':<9}"
        f"{'Exactitud':>11}"
        f"{'mIoU':>10}"
        f"{'Ausencias':>11}"
        f"{'Intercalada':>13}"
        f"{'IoU 37':>10}"
        f"{'IoU 47':>10}"
    )

    print(encabezado)
    print("-" * len(encabezado))

    for fila in filas:
        print(
            f"{fila['id']:<20}"
            f"{fila['arcada']:<9}"
            f"{formatear(fila['exactitud']):>11}"
            f"{formatear(fila['miou']):>10}"
            f"{fila['ausencias']:>11}"
            f"{('Sí' if fila['intercalada'] else 'No'):>13}"
            f"{formatear(fila['iou_37']):>10}"
            f"{formatear(fila['iou_47']):>10}"
        )

    print(f"\nRanking guardado en: {ruta_csv}")


def leer_malla_validacion(ruta_obj):
    """Carga la malla original y sus etiquetas sin alterar los vértices."""

    ruta_obj = Path(ruta_obj)
    ruta_json = ruta_obj.with_suffix(".json")

    anotacion = leer_anotacion(ruta_json)

    etiquetas = anotacion["labels"]
    arcada = anotacion["jaw"]

    malla = trimesh.load_mesh(
        ruta_obj,
        process=False,
    )

    if not isinstance(malla, trimesh.Trimesh):
        raise ValueError(
            f"El OBJ no contiene una única malla: {ruta_obj}"
        )

    if len(malla.vertices) != len(etiquetas):
        raise ValueError(
            f"No coinciden los vértices y las etiquetas: {ruta_obj}"
        )

    if len(malla.faces) == 0:
        raise ValueError(
            f"La malla no contiene triángulos: {ruta_obj}"
        )

    return malla, etiquetas, arcada


def preparar_escaneo(
    identificador,
    datos,
    modelo,
    dispositivo,
):
    """
    Prepara toda la información necesaria para dibujar un escaneo.
    """

    pred = predecir(
        modelo,
        datos,
        dispositivo,
    )

    metricas = calcular_metricas(
        datos.y,
        pred,
    )

    n_ausencias, intercalada = obtener_ausencias(
        identificador
    )

    ruta_obj, _, arcada = ruta_escaneo(
        identificador
    )

    malla, etiquetas_gt, _ = leer_malla_validacion(
        ruta_obj
    )

    # Recuperar los parámetros originales del preprocesado.
    ruta_pt = (
        Path("data/procesado")
        / f"{identificador}.pt"
    )

    procesado = torch.load(
        ruta_pt,
        map_location="cpu",
        weights_only=True,
    )

    if procesado["id"] != identificador:
        raise ValueError(
            f"El identificador del archivo .pt no coincide: "
            f"{identificador}"
        )

    if not torch.equal(procesado["y"], datos.y):
        raise ValueError(
            "Las etiquetas muestreadas no coinciden con "
            "el escaneo cargado en validación."
        )

    # Clases predichas en todos los vértices originales.
    clases_vertices = transferir_a_vertices(
        vertices=malla.vertices,
        pos_muestreado=procesado["pos"],
        pred=pred,
        centroide=procesado["centroide"],
        escala=procesado["escala"],
        dispositivo=dispositivo,
    )

    # Convertir las clases 0-32 a números FDI.
    etiquetas_pred = CLASE_A_FDI[clases_vertices]

    return {
        "id": identificador,
        "arcada": arcada,
        "vertices": np.asarray(malla.vertices),
        "caras": np.asarray(malla.faces),
        "gt": np.asarray(etiquetas_gt),
        "pred": etiquetas_pred,
        "metricas": metricas,
        "ausencias": n_ausencias,
        "intercalada": intercalada,
    }


def obtener_centroides(vertices, etiquetas):
    """Calcula el centroide de cada etiqueta FDI presente."""

    centroides = {}

    for fdi in np.unique(etiquetas):
        fdi = int(fdi)

        if fdi == 0:
            continue

        puntos = vertices[etiquetas == fdi]

        if len(puntos) == 0:
            continue

        centroides[fdi] = puntos.mean(axis=0)

    return centroides


def preparar_visualizacion(escaneo):
    """
    Prepara una vista oclusal común para los tres paneles.

    La orientación se calcula exclusivamente con los centroides
    de referencia y se aplica después a referencia y predicción.
    """

    vertices = escaneo["vertices"]
    caras = escaneo["caras"]

    etiquetas_gt = escaneo["gt"]
    etiquetas_pred = escaneo["pred"]

    arcada = escaneo["arcada"]

    centros_gt = obtener_centroides(
        vertices,
        etiquetas_gt,
    )

    # Solo mostrar números de clases suficientemente representadas.
    centros_pred = {
        fdi: centro
        for fdi, centro in obtener_centroides(
            vertices,
            etiquetas_pred,
        ).items()
        if np.count_nonzero(etiquetas_pred == fdi) >= MIN_VERTICES_ROTULO
    }

    # Para cada clase, localizar el vértice más cercano a su centroide.
    # Esto evita colocar números en espacios vacíos de la malla.
    anclas_pred = {}

    for fdi, centro_pred in centros_pred.items():
        vertices_clase = vertices[etiquetas_pred == fdi]

        distancias = np.sum(
            (vertices_clase - centro_pred) ** 2,
            axis=1,
        )

        indice = np.argmin(distancias)

        anclas_pred[fdi] = vertices_clase[indice].copy()

    # Rotación calculada con los centroides de referencia.
    try:
        rotacion, centro = ejes_oclusales(
            centros_gt,
            arcada,
        )

    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError(
            f"No se puede dibujar el escaneo {escaneo['id']}: "
            f"no ha sido posible determinar su orientación oclusal. "
            f"Motivo: {error}"
        ) from error

    puntos = (vertices - centro) @ rotacion.T

    centros_gt = {
        fdi: (pos - centro) @ rotacion.T
        for fdi, pos in centros_gt.items()
    }

    centros_pred = {
        fdi: (pos - centro) @ rotacion.T
        for fdi, pos in centros_pred.items()
    }

    anclas_pred = {
        fdi: (pos - centro) @ rotacion.T
        for fdi, pos in anclas_pred.items()
    }

    elev = elevacion_automatica(
        puntos,
        etiquetas_gt,
    )

    # Conservar la convención oclusal de figura_ios.py.
    if elev == -90:
        puntos[:, 0] *= -1

        for c in centros_gt.values():
            c[0] *= -1

        for c in centros_pred.values():
            c[0] *= -1

        for c in anclas_pred.values():
            c[0] *= -1

    azim = -90 if elev == 90 else 90

    # Etiquetas mayoritarias por triángulo.
    fdi_gt_cara = mayoria_por_cara(
        etiquetas_gt,
        caras,
    )

    fdi_pred_cara = mayoria_por_cara(
        etiquetas_pred,
        caras,
    )

    # Los dos primeros paneles utilizan los colores de figura_ios.py.
    colores_gt = colores_de_cara(
        fdi_gt_cara,
    )

    colores_pred = colores_de_cara(
        fdi_pred_cara,
    )

    # El tercer panel muestra los errores por etiqueta FDI exacta,
    # no solamente por tipo de diente.
    errores_cara = fdi_gt_cara != fdi_pred_cara

    colores_error = np.empty(
        (len(caras), 3),
        dtype=np.float32,
    )

    colores_error[:] = (0.82, 0.82, 0.82)

    colores_error[errores_cara] = (
        0.84,
        0.18,
        0.16,
    )

    # Eliminar parte de la base del modelo para mostrar las coronas.
    signo_corona = 1 if elev == 90 else -1

    altura_cara = (
        puntos[caras][:, :, 2] * signo_corona
    ).min(axis=1)

    mantener = (
        (fdi_gt_cara != 0)
        | (altura_cara > -UMBRAL_BASE_MM)
    )

    # Eliminar triángulos grandes de encía, manteniendo los dientes.
    vertices_caras = puntos[caras]

    arista_1 = np.linalg.norm(
        vertices_caras[:, 0] - vertices_caras[:, 1],
        axis=1,
    )

    arista_2 = np.linalg.norm(
        vertices_caras[:, 1] - vertices_caras[:, 2],
        axis=1,
    )

    arista_3 = np.linalg.norm(
        vertices_caras[:, 2] - vertices_caras[:, 0],
        axis=1,
    )

    arista_maxima = np.maximum.reduce([
        arista_1,
        arista_2,
        arista_3,
    ])

    mantener &= (
        (fdi_gt_cara != 0)
        | (arista_maxima <= 3.0)
    )

    caras = caras[mantener]

    if len(caras) == 0:
        raise ValueError(
            "El filtrado ha eliminado todos los triángulos."
        )

    colores_gt = colores_gt[mantener]
    colores_pred = colores_pred[mantener]
    colores_error = colores_error[mantener]

    # Límites de visualización compartidos.
    puntos_visibles = puntos[np.unique(caras)]

    minimo = puntos_visibles.min(axis=0)
    maximo = puntos_visibles.max(axis=0)

    rangos = np.maximum(
        maximo - minimo,
        1e-5,
    )

    margenes = np.array([
        0.06,
        0.06,
        0.10,
    ]) * rangos

    # Altura de las etiquetas para que queden sobre las coronas.
    zmin = float(puntos[:, 2].min())
    zmax = float(puntos[:, 2].max())

    separacion_z = max(
        zmax - zmin,
        1.0,
    ) * 0.04

    signo = 1 if elev == 90 else -1

    def calcular_alturas(etiquetas, centroides):
        return {
            fdi: (
                (
                    float(puntos[etiquetas == fdi, 2].max())
                    if elev == 90
                    else float(puntos[etiquetas == fdi, 2].min())
                )
                + signo * separacion_z
            )
            for fdi in centroides
        }

    alturas_gt = calcular_alturas(
        etiquetas_gt,
        centros_gt,
    )

    # Situar cada rótulo ligeramente sobre el vértice seleccionado.
    alturas_pred = {
        fdi: float(pos[2]) + signo * separacion_z
        for fdi, pos in anclas_pred.items()
    }

    # Determinar qué números predichos son incorrectos.
    # Se compara cada etiqueta predicha con la etiqueta de referencia
    # predominante en los vértices que recibieron esa predicción.
    etiquetas_incorrectas = set()

    for fdi in centros_pred:
        etiquetas_reales = etiquetas_gt[
            etiquetas_pred == fdi
        ]

        valores, cantidades = np.unique(
            etiquetas_reales,
            return_counts=True,
        )

        referencia_mayoritaria = int(
            valores[np.argmax(cantidades)]
        )

        if referencia_mayoritaria != fdi:
            etiquetas_incorrectas.add(fdi)

    return {
        "triangulos": puntos[caras],
        "colores": (
            colores_gt,
            colores_pred,
            colores_error,
        ),
        "minimo": minimo,
        "maximo": maximo,
        "rangos": rangos,
        "margenes": margenes,
        "elev": elev,
        "azim": azim,
        "centros_gt": centros_gt,
        "centros_pred": anclas_pred,
        "alturas_gt": alturas_gt,
        "alturas_pred": alturas_pred,
        "incorrectas": etiquetas_incorrectas,
    }


def dibujar_casos(escaneos, ruta_salida):
    """Dibuja una fila de tres paneles por escaneo seleccionado."""

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from matplotlib.colors import LightSource
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    n_casos = len(escaneos)

    fig, ejes = plt.subplots(
        n_casos,
        3,
        figsize=(12, 3.8 * n_casos),
        dpi=120,
        subplot_kw={"projection": "3d"},
        squeeze=False,
    )

    luz = LightSource(
        azdeg=315,
        altdeg=80,
    )

    nombres = [
        "(a) Referencia",
        "(b) Predicción",
        "(c) Errores",
    ]

    for fila, escaneo in enumerate(escaneos):
        visualizacion = preparar_visualizacion(
            escaneo
        )

        triangulos = visualizacion["triangulos"]

        colores_paneles = visualizacion["colores"]

        minimo = visualizacion["minimo"]
        maximo = visualizacion["maximo"]

        rangos = visualizacion["rangos"]
        margenes = visualizacion["margenes"]

        elev = visualizacion["elev"]
        azim = visualizacion["azim"]

        miou = escaneo["metricas"]["miou"]
        n_ausencias = escaneo["ausencias"]

        for columna in range(3):
            ax = ejes[fila, columna]

            coleccion = Poly3DCollection(
                triangulos,
                facecolors=colores_paneles[columna],
                linewidths=0,
                shade=True,
                lightsource=luz,
                antialiased=False,
                rasterized=True,
            )

            ax.add_collection3d(coleccion)

            ax.set_xlim(
                minimo[0] - margenes[0],
                maximo[0] + margenes[0],
            )

            ax.set_ylim(
                minimo[1] - margenes[1],
                maximo[1] + margenes[1],
            )

            ax.set_zlim(
                minimo[2] - margenes[2],
                maximo[2] + margenes[2],
            )

            ax.set_box_aspect(
                rangos,
                zoom=1.3,
            )

            ax.view_init(
                elev=elev,
                azim=azim,
                roll=0,
            )

            ax.set_proj_type("ortho")
            ax.set_axis_off()

            # Los nombres de los paneles solo aparecen en la primera fila.
            titulo = nombres[columna] if fila == 0 else ""

            # Cada escaneo conserva su información de rendimiento.
            if columna == 1:
                miou_texto = f"{miou:.3f}".replace(".", ",")

                informacion = (
                    f"mIoU: {miou_texto}"
                    f" | Ausencias: {n_ausencias}"
                )

                titulo = (
                    f"{titulo}\n{informacion}"
                    if titulo
                    else informacion
                )

            ax.set_title(
                titulo,
                fontsize=10,
                pad=4,
            )

            # El panel de errores no necesita etiquetas numéricas.
            if columna == 2:
                continue

            if columna == 0:
                centros = visualizacion["centros_gt"]
                alturas = visualizacion["alturas_gt"]
                incorrectas = set()
            else:
                centros = visualizacion["centros_pred"]
                alturas = visualizacion["alturas_pred"]
                incorrectas = visualizacion["incorrectas"]

            for fdi, centro in centros.items():
                incorrecto = fdi in incorrectas

                ax.text(
                    centro[0],
                    centro[1],
                    alturas[fdi],
                    str(fdi),
                    zdir=None,
                    ha="center",
                    va="center",
                    fontsize=6,
                    color=(
                        "#BC2525"
                        if incorrecto
                        else "#101010"
                    ),
                    weight="bold",
                    zorder=20,
                    bbox={
                        "boxstyle": "round,pad=0.12",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.88,
                    },
                )

    # Leyenda compartida por todos los escaneos.
    fig.legend(
        handles=[
            Patch(
                facecolor=COLORES[1],
                label="Incisivo",
            ),
            Patch(
                facecolor=COLORES[3],
                label="Canino",
            ),
            Patch(
                facecolor=COLORES[4],
                label="Premolar",
            ),
            Patch(
                facecolor=COLORES[6],
                label="Molar",
            ),
            Patch(
                facecolor=COLORES[0],
                label="Encía",
            ),
            Patch(
                facecolor="#D62E29",
                label="Error",
            ),
        ],
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.005),
    )

    fig.subplots_adjust(
        left=0.005,
        right=0.995,
        bottom=0.055,
        top=0.96,
        wspace=0.02,
        hspace=0.18,
    )

    ruta_salida = Path(ruta_salida)

    ruta_salida.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        ruta_salida,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"\nFigura guardada: {ruta_salida}")
    print(f"Escaneos representados: {n_casos}")
    print("Métricas calculadas sobre puntos muestreados.")
    print("Predicciones transferidas a la malla original.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )

    parser.add_argument(
        "--split",
        choices=("propio", "oficial"),
        default="propio",
        help="división de Teeth3DS que se utilizará",
    )

    parser.add_argument(
        "--pesos",
        type=Path,
        default=None,
        help="ruta a los pesos del modelo entrenado",
    )

    parser.add_argument(
        "--ranking",
        action="store_true",
        help="calcular el ranking de validación sin dibujar",
    )

    parser.add_argument(
        "--ids",
        nargs="+",
        default=None,
        metavar="ID",
        help="identificadores de los escaneos que se dibujarán",
    )

    parser.add_argument(
        "--salida",
        type=Path,
        default=None,
        help="archivo PNG de salida",
    )

    args = parser.parse_args()

    if args.ranking and args.ids:
        parser.error(
            "--ranking y --ids no se pueden utilizar conjuntamente."
        )

    if not args.ranking and not args.ids:
        parser.error(
            "Debes indicar --ranking o --ids ID [ID ...]."
        )

    if args.pesos is None:
        args.pesos = (
            Path("runs")
            / f"pointnet2_{args.split}"
            / "mejor.pt"
        )

    if args.salida is None:
        args.salida = (
            Path("runs/figuras")
            / f"cualitativa_{args.split}.png"
        )

    if not args.ranking and args.salida.suffix.lower() != ".png":
        parser.error(
            "La figura debe guardarse en formato PNG."
        )

    dispositivo = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=== FIGURA CUALITATIVA ===")
    print(f"Split: {args.split}")
    print(f"Pesos: {args.pesos}")
    print(f"Dispositivo: {dispositivo}")

    dataset = cargar_validacion(
        args.split
    )

    print(
        f"Escaneos de validación: {len(dataset)}"
    )

    modelo = cargar_modelo(
        args.pesos,
        dispositivo,
    )

    if args.ranking:
        generar_ranking(
            modelo,
            dataset,
            dispositivo,
            args.split,
        )
        return

    # Índice de escaneos disponibles, exclusivamente de validación.
    escaneos_validacion = {
        datos.id: datos
        for datos in dataset
    }

    desconocidos = [
        identificador
        for identificador in args.ids
        if identificador not in escaneos_validacion
    ]

    if desconocidos:
        parser.error(
            "Los siguientes escaneos no pertenecen "
            "al conjunto de validación o fueron descartados: "
            + ", ".join(desconocidos)
        )

    escaneos = []

    for i, identificador in enumerate(
        args.ids,
        start=1,
    ):
        print(
            f"\nPreparando escaneo {i}/{len(args.ids)}: "
            f"{identificador}"
        )

        datos = escaneos_validacion[
            identificador
        ]

        escaneo = preparar_escaneo(
            identificador,
            datos,
            modelo,
            dispositivo,
        )

        escaneos.append(
            escaneo
        )

        print(
            f"mIoU: {escaneo['metricas']['miou']:.4f}"
            f" | Ausencias: {escaneo['ausencias']}"
            f" | Intercalada: "
            f"{'Sí' if escaneo['intercalada'] else 'No'}"
        )

    dibujar_casos(
        escaneos,
        args.salida,
    )


if __name__ == "__main__":
    main()