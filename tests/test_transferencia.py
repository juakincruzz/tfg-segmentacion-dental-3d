"""Pruebas de transferencia de etiquetas a vértices."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from transferencia import transferir_a_vertices


def test_transferencia_vecino_mas_cercano():
    """
    Comprueba que cada vértice recibe la etiqueta del punto
    muestreado más cercano después de aplicar la normalización.
    """

    dispositivo = torch.device("cpu")

    centroide = torch.tensor([10.0, -3.0, 5.0])
    escala = torch.tensor(2.0)

    pos_muestreado = torch.tensor([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])

    pred = torch.tensor([4, 7, 2])

    vertices = np.array([
        [8.0, -3.0, 5.0],
        [12.0, -3.0, 5.0],
        [10.0, -1.0, 5.0],
        [8.2, -3.0, 5.0],
        [11.8, -3.0, 5.0],
    ])

    esperado = np.array([4, 7, 2, 4, 7])

    resultado = transferir_a_vertices(
        vertices=vertices,
        pos_muestreado=pos_muestreado,
        pred=pred,
        centroide=centroide,
        escala=escala,
        dispositivo=dispositivo,
        tamano_lote=2,
    )

    np.testing.assert_array_equal(resultado, esperado)


def test_transferencia_escala_invalida():
    """Comprueba que se rechaza una escala no positiva."""

    with pytest.raises(ValueError, match="escala"):
        transferir_a_vertices(
            vertices=np.array([[0.0, 0.0, 0.0]]),
            pos_muestreado=torch.tensor([[0.0, 0.0, 0.0]]),
            pred=torch.tensor([1]),
            centroide=torch.zeros(3),
            escala=0.0,
            dispositivo=torch.device("cpu"),
        )


def test_transferencia_lotes_equivalentes():
    """Comprueba que el resultado no depende del tamaño del bloque."""

    vertices = np.array([
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.8, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    puntos = torch.tensor([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    etiquetas = torch.tensor([3, 5])

    argumentos = {
        "vertices": vertices,
        "pos_muestreado": puntos,
        "pred": etiquetas,
        "centroide": torch.zeros(3),
        "escala": 1.0,
        "dispositivo": torch.device("cpu"),
    }

    resultado_1 = transferir_a_vertices(
        **argumentos,
        tamano_lote=1,
    )

    resultado_2 = transferir_a_vertices(
        **argumentos,
        tamano_lote=4,
    )

    np.testing.assert_array_equal(
        resultado_1,
        resultado_2,
    )