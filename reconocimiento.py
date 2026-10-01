import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# 1. Configuración inicial
acciones = np.array(['hola', 'gracias', 'ayuda'])
print("Cargando el cerebro artificial...")
modelo = load_model('modelo_signar.keras')

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def recolectar_coordenadas(resultados):
    pose = np.array([[p.x, p.y, p.z, p.visibility] for p in resultados.pose_landmarks.landmark]).flatten() if resultados.pose_landmarks else np.zeros(132)
    rostro = np.array([[p.x, p.y, p.z] for p in resultados.face_landmarks.landmark]).flatten() if resultados.face_landmarks else np.zeros(1404)
    mano_izq = np.array([[p.x, p.y, p.z] for p in resultados.left_hand_landmarks.landmark]).flatten() if resultados.left_hand_landmarks else np.zeros(63)
    mano_der = np.array([[p.x, p.y, p.z] for p in resultados.right_hand_landmarks.landmark]).flatten() if resultados.right_hand_landmarks else np.zeros(63)
    return np.concatenate([pose, rostro, mano_izq, mano_der])

# 2. Función de Diseño UI (Interfaz Gráfica)
def dibujar_interfaz(imagen, palabra, prob):
    h, w, _ = imagen.shape
    
    # Esquinas estilo Gafas AR (Color Cyan)
    color_ar = (255, 200, 0) # BGR
    grosor = 3
    longitud = 30
    cv2.line(imagen, (20, 20), (20+longitud, 20), color_ar, grosor)
    cv2.line(imagen, (20, 20), (20, 20+longitud), color_ar, grosor)
    cv2.line(imagen, (w-20, 20), (w-20-longitud, 20), color_ar, grosor)
    cv2.line(imagen, (w-20, 20), (w-20, 20+longitud), color_ar, grosor)
    cv2.line(imagen, (20, h-20), (20+longitud, h-20), color_ar, grosor)
    cv2.line(imagen, (20, h-20), (20, h-20-longitud), color_ar, grosor)
    cv2.line(imagen, (w-20, h-20), (w-20-longitud, h-20), color_ar, grosor)
    cv2.line(imagen, (w-20, h-20), (w-20, h-20-longitud), color_ar, grosor)

    # Panel inferior semi-transparente
    overlay = imagen.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, imagen, 0.25, 0, imagen)

    # Lógica de texto y barra de progreso
    if palabra != "...":
        texto = f'LSM: {palabra.upper()}'
        color_texto = (0, 255, 0) # Verde éxito
        
        # Dibujar barra de confianza
        cv2.rectangle(imagen, (w - 220, h - 50), (w - 20, h - 30), (80, 80, 80), -1)
        ancho_barra = int(200 * (prob / 100.0))
        cv2.rectangle(imagen, (w - 220, h - 50), (w - 220 + ancho_barra, h - 30), color_texto, -1)
        cv2.putText(imagen, f'{prob}%', (w - 220, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    else:
        texto = 'ESPERANDO SENA...'
        color_texto = (0, 200, 255) # Amarillo precaución

    cv2.putText(imagen, texto, (20, h - 30), cv2.FONT_HERSHEY_DUPLEX, 1.0, color_texto, 2, cv2.LINE_AA)
    return imagen

# 3. Variables de memoria a corto plazo
secuencia = []
palabra_actual = "..."
probabilidad = 0
umbral_confianza = 0.85 

camara = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as malla:
    while camara.isOpened():
        ret, frame = camara.read()
        if not ret: break

        imagen = cv2.flip(frame, 1)
        imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        imagen_rgb.flags.writeable = False
        resultados = malla.process(imagen_rgb)
        imagen_rgb.flags.writeable = True
        imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)

        # Dibujar conexiones de las manos
        mp_drawing.draw_landmarks(imagen_bgr, resultados.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(imagen_bgr, resultados.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Predicción
        coordenadas = recolectar_coordenadas(resultados)
        secuencia.append(coordenadas)
        secuencia = secuencia[-30:] 

        if len(secuencia) == 30:
            prediccion = modelo.predict(np.expand_dims(secuencia, axis=0), verbose=0)[0]
            indice_ganador = np.argmax(prediccion)
            
            if prediccion[indice_ganador] > umbral_confianza:
                palabra_actual = acciones[indice_ganador]
                probabilidad = int(prediccion[indice_ganador] * 100)
            elif prediccion[indice_ganador] < 0.60: 
                # Si está muy inseguro (menos del 60%), borra la palabra
                palabra_actual = "..."
                probabilidad = 0

        # Aplicar el diseño
        imagen_bgr = dibujar_interfaz(imagen_bgr, palabra_actual, probabilidad)

        cv2.imshow('signAR - Inteligencia Artificial', imagen_bgr)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

camara.release()
cv2.destroyAllWindows()
