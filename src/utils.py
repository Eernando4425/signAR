"""Funciones compartidas: extracción de la mano y conversión a características.

IMPORTANTE: las muestras se guardan "crudas" (21 puntos x,y,z por cuadro).
Las características se calculan aquí, así que si se cambia la normalización
NO hay que volver a grabar el dataset. Captura, entrenamiento y API deben usar
siempre ventana_a_features() para que coincidan.
"""
import numpy as np

PUNTOS_MANO = 21
DIM_FEATURES = PUNTOS_MANO * 3 + 2  # 63 de forma + 2 de trayectoria de la muñeca


def extraer_mano(resultados, mano="Right"):
    """Devuelve un arreglo (21, 3) con la mano pedida, o None si no se ve.

    `resultados` es la salida de mp.solutions.hands.Hands.process().
    """
    if not resultados.multi_hand_landmarks:
        return None
    for landmarks, lado in zip(resultados.multi_hand_landmarks, resultados.multi_handedness):
        if lado.classification[0].label == mano:
            return np.array([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)
    return None


def cuadro_vacio():
    """Cuadro sin mano detectada (NaN = dato faltante)."""
    return np.full((PUNTOS_MANO, 3), np.nan, dtype=np.float32)


def ventana_a_features(ventana):
    """Convierte una ventana cruda (T, 21, 3) en características (T, 65).

    - Forma de la mano: puntos relativos a la muñeca y divididos entre el tamaño
      de la mano -> no importa dónde estés ni qué tan lejos de la cámara.
    - Trayectoria: desplazamiento de la muñeca respecto al primer cuadro con mano
      -> conserva el movimiento de letras como ll, rr, x, ñ.
    Los cuadros sin mano (NaN) quedan en ceros.
    """
    v = np.asarray(ventana, dtype=np.float32)
    T = v.shape[0]
    salida = np.zeros((T, DIM_FEATURES), dtype=np.float32)

    presente = ~np.isnan(v).any(axis=(1, 2))
    if not presente.any():
        return salida

    muneca = v[:, 0, :]
    # tamaño de la mano: distancia muñeca -> base del dedo medio (punto 9)
    tam = np.linalg.norm(v[:, 9, :2] - v[:, 0, :2], axis=1)
    tam_ref = np.nanmean(tam[presente])
    if not np.isfinite(tam_ref) or tam_ref < 1e-6:
        return salida

    tam_cuadro = np.where(tam > 1e-6, tam, np.nan)
    forma = (v - muneca[:, None, :]) / tam_cuadro[:, None, None]

    primero = int(np.argmax(presente))
    trayectoria = (muneca[:, :2] - muneca[primero, :2]) / tam_ref

    salida = np.concatenate([forma.reshape(T, -1), trayectoria], axis=1)
    return np.nan_to_num(salida, nan=0.0).astype(np.float32)
