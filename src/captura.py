"""Captura de muestras del alfabeto LSM (solo mano derecha).

Uso, desde la raíz del proyecto:
    python src/captura.py --persona ricardo
    python src/captura.py --persona ricardo --letras a b c
    python src/captura.py --persona ana --muestras 30

Teclas: ESPACIO = empezar la clase | S = saltarla | Q = salir.
Si se interrumpe, al volver a correrlo continúa donde se quedó.
Se guarda en dataset/<persona>/<clase>/<n>.npy con forma (VENTANA, 21, 3).
"""
import argparse
import time

import cv2
import numpy as np
import mediapipe as mp

from config import (CLASES, CLASES_SIN_MANO_OK, DATASET, ESPECIALES, INSTRUCCIONES_ESPECIALES,
                    LETRAS_DINAMICAS, MANO, MIN_CUADROS_CON_MANO, MUESTRAS_POR_CLASE,
                    PAUSA_ENTRE_MUESTRAS_S, VENTANA)
from utils import cuadro_vacio, extraer_mano

NOMBRE_VENTANA = "signAR - Captura"
mp_manos = mp.solutions.hands
mp_dibujo = mp.solutions.drawing_utils


def texto(img, s, y, color=(255, 255, 255), escala=0.7):
    cv2.putText(img, s, (20, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)


def instruccion(clase):
    if clase in ESPECIALES:
        return INSTRUCCIONES_ESPECIALES[clase]
    if clase in LETRAS_DINAMICAS:
        return "Letra con MOVIMIENTO: hazlo completo durante la grabacion"
    return "Letra fija: manten la sena durante la grabacion"


def leer(camara, manos):
    """Lee un cuadro (en espejo), detecta la mano y la dibuja."""
    ok, frame = camara.read()
    if not ok:
        return None, None
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    resultados = manos.process(rgb)
    if resultados.multi_hand_landmarks:
        for lm in resultados.multi_hand_landmarks:
            mp_dibujo.draw_landmarks(frame, lm, mp_manos.HAND_CONNECTIONS)
    return frame, extraer_mano(resultados, MANO)


def esperar_inicio(camara, manos, clase, hechas, total):
    while True:
        frame, _ = leer(camara, manos)
        if frame is None:
            return "q"
        texto(frame, f"CLASE: {clase.upper()}  ({hechas}/{total})", 35, (0, 255, 0), 1.0)
        texto(frame, instruccion(clase), 70)
        texto(frame, "ESPACIO = empezar | S = saltar | Q = salir", frame.shape[0] - 20, (0, 200, 255), 0.6)
        cv2.imshow(NOMBRE_VENTANA, frame)
        tecla = cv2.waitKey(10) & 0xFF
        if tecla == 32:
            return "go"
        if tecla in (ord("s"), ord("S")):
            return "skip"
        if tecla in (ord("q"), ord("Q")):
            return "q"


def grabar_muestra(camara, manos, clase, n, total):
    """Cuenta regresiva + VENTANA cuadros. Devuelve (arreglo, salir)."""
    fin = time.time() + PAUSA_ENTRE_MUESTRAS_S
    while time.time() < fin:
        frame, _ = leer(camara, manos)
        if frame is None:
            return None, True
        texto(frame, f"PREPARATE: {clase.upper()}  ({n}/{total})", 35, (0, 255, 255), 0.9)
        cv2.imshow(NOMBRE_VENTANA, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            return None, True

    cuadros = []
    for i in range(VENTANA):
        frame, mano = leer(camara, manos)
        if frame is None:
            return None, True
        cuadros.append(mano if mano is not None else cuadro_vacio())
        cv2.circle(frame, (frame.shape[1] - 30, 30), 12, (0, 0, 255), -1)
        texto(frame, f"GRABANDO {clase.upper()}  {i + 1}/{VENTANA}", 35, (0, 0, 255), 0.9)
        cv2.imshow(NOMBRE_VENTANA, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            return None, True
    return np.stack(cuadros), False


def main():
    parser = argparse.ArgumentParser(description="Captura de muestras del alfabeto LSM")
    parser.add_argument("--persona", required=True, help="quién graba (ej. ricardo); se guarda por separado")
    parser.add_argument("--letras", nargs="+", choices=CLASES, help="solo estas clases (por defecto, todas)")
    parser.add_argument("--muestras", type=int, default=MUESTRAS_POR_CLASE)
    args = parser.parse_args()

    clases = args.letras or CLASES
    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        raise SystemExit("No se pudo abrir la camara.")

    salir = False
    with mp_manos.Hands(max_num_hands=1, min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as manos:
        for clase in clases:
            carpeta = DATASET / args.persona / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            existentes = [int(p.stem) for p in carpeta.glob("*.npy")]
            hechas = len(existentes)
            siguiente = max(existentes, default=-1) + 1
            if hechas >= args.muestras:
                continue

            accion = esperar_inicio(camara, manos, clase, hechas, args.muestras)
            if accion == "q":
                break
            if accion == "skip":
                continue

            while hechas < args.muestras:
                muestra, salir = grabar_muestra(camara, manos, clase, hechas + 1, args.muestras)
                if salir:
                    break
                con_mano = float((~np.isnan(muestra).any(axis=(1, 2))).mean())
                if clase not in CLASES_SIN_MANO_OK and con_mano < MIN_CUADROS_CON_MANO:
                    print(f"[{clase}] mano poco visible ({con_mano:.0%}), repite la muestra")
                    continue
                np.save(carpeta / f"{siguiente:03d}.npy", muestra)
                siguiente += 1
                hechas += 1
            if salir:
                break

    camara.release()
    cv2.destroyAllWindows()
    print("Listo. Dataset en:", DATASET / args.persona)


if __name__ == "__main__":
    main()
