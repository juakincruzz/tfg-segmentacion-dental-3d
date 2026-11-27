"""Transferencia de etiquetas desde puntos muestreados a la malla original."""

import numpy as np
import torch


@torch.no_grad()
def transferir_a_vertices(
    vertices,
    pos_muestreado,
    pred,
    centroide,
    escala,
    dispositivo,
    tamano_lote=4096,
):
    """
    Transfiere las clases predichas a los vértices originales.

    Normaliza los vértices con los parámetros del preprocesado y
    asigna a cada uno la clase del punto muestreado más cercano.

    Procesa los vértices por bloques para limitar el uso de memoria.
    """

    vertices = torch.as_tensor(
        np.asarray(vertices),
        dtype=torch.float32,
    )

    pos_muestreado = torch.as_tensor(
        pos_muestreado,
        dtype=torch.float32,
        device=dispositivo,
    )

    pred = torch.as_tensor(
        pred,
        dtype=torch.long,
        device=dispositivo,
    )

    centroide = torch.as_tensor(
        centroide,
        dtype=torch.float32,
        device=dispositivo,
    ).reshape(1, 3)

    escala = float(torch.as_tensor(escala).item())

    if escala <= 0:
        raise ValueError("La escala debe ser positiva.")

    if tamano_lote < 1:
        raise ValueError("El tamaño del lote debe ser positivo.")

    if len(pos_muestreado) != len(pred):
        raise ValueError(
            "El número de predicciones no coincide "
            "con el número de puntos muestreados."
        )

    if len(pos_muestreado) == 0:
        raise ValueError("No hay puntos muestreados.")

    clases_vertices = torch.empty(
        len(vertices),
        dtype=torch.long,
    )

    for inicio in range(0, len(vertices), tamano_lote):
        fin = min(inicio + tamano_lote, len(vertices))

        bloque = vertices[inicio:fin].to(dispositivo)

        bloque = (bloque - centroide) / escala

        distancias = torch.cdist(
            bloque,
            pos_muestreado,
        )

        indices = distancias.argmin(dim=1)

        clases_vertices[inicio:fin] = pred[indices].cpu()

    return clases_vertices.numpy()