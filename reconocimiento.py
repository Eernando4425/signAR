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
    """Misma función de extracción para que el modelo entienda los datos."""
    pose = np.array([[p.x, p.y, p.z, p.visibility] for p in resultados.pose_landmarks.landmark]).flatten() if resultados.pose_landmarks else np.zeros(132)
    rostro = np.array([[p.x, p.y, p.z] for p in resultados.face_landmarks.landmark]).flatten() if resultados.face_landmarks else np.zeros(1404)
    mano_izq = np.array([[p.x, p.y, p.z] for p in resultados.left_hand_landmarks.landmark]).flatten() if resultados.left_hand_landmarks else np.zeros(63)
    mano_der = np.array([[p.x, p.y, p.z] for p in resultados.right_hand_landmarks.landmark]).flatten() if resultados.right_hand_landmarks else np.zeros(63)
    return np.concatenate([pose, rostro, mano_izq, mano_der])

# 2. Variables de memoria a corto plazo
secuencia = []
palabra_actual = ""
umbral_confianza = 0.85 # El modelo debe estar 85% seguro para mostrar la palabra

camara = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as malla:
    print("¡Cámara encendida! Haz una seña.")
    while camara.isOpened():
        ret, frame = camara.read()
        if not ret: break

        # Procesamiento visual
        imagen = cv2.flip(frame, 1)
        imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        imagen_rgb.flags.writeable = False
        resultados = malla.process(imagen_rgb)
        imagen_rgb.flags.writeable = True
        imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)

        # Dibujar esqueleto básico para referencia visual
        mp_drawing.draw_landmarks(imagen_bgr, resultados.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(imagen_bgr, resultados.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # 3. Lógica de predicción en tiempo real
        coordenadas = recolectar_coordenadas(resultados)
        secuencia.append(coordenadas)
        secuencia = secuencia[-30:] # Mantener siempre solo los últimos 30 cuadros

        if len(secuencia) == 30:
            # Expandir dimensiones porque el modelo espera un bloque de datos (1, 30, 1662)
            prediccion = modelo.predict(np.expand_dims(secuencia, axis=0), verbose=0)[0]
            indice_ganador = np.argmax(prediccion)
            
            # Solo cambiar la palabra si supera el umbral de confianza
            if prediccion[indice_ganador] > umbral_confianza:
                palabra_actual = acciones[indice_ganador]
            
            # Interfaz gráfica: Mostrar palabra y porcentaje de seguridad
            probabilidad = int(prediccion[indice_ganador] * 100)
            
            # Cuadro de fondo negro para que resalte el texto
            cv2.rectangle(imagen_bgr, (0,0), (640, 60), (0,0,0), -1)
            cv2.putText(imagen_bgr, f'Detectando: {palabra_actual.upper()} ({probabilidad}%)', (15, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('signAR - En Vivo', imagen_bgr)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

camara.release()
cv2.destroyAllWindows()
