import cv2
import numpy as np
import os
import mediapipe as mp

# 1. Configuración de palabras y carpetas
DIRECTORIO_DATOS = os.path.join('dataset')
palabras = ['hola', 'gracias', 'ayuda']
cantidad_videos = 30
cuadros_por_video = 30

# Crear la estructura de carpetas automáticamente
for palabra in palabras:
    for video in range(cantidad_videos):
        os.makedirs(os.path.join(DIRECTORIO_DATOS, palabra, str(video)), exist_ok=True)

# 2. Inicializar IA
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def recolectar_coordenadas(resultados):
    """Convierte los puntos de MediaPipe en un solo arreglo numérico."""
    pose = np.array([[p.x, p.y, p.z, p.visibility] for p in resultados.pose_landmarks.landmark]).flatten() if resultados.pose_landmarks else np.zeros(132)
    rostro = np.array([[p.x, p.y, p.z] for p in resultados.face_landmarks.landmark]).flatten() if resultados.face_landmarks else np.zeros(1404)
    mano_izq = np.array([[p.x, p.y, p.z] for p in resultados.left_hand_landmarks.landmark]).flatten() if resultados.left_hand_landmarks else np.zeros(63)
    mano_der = np.array([[p.x, p.y, p.z] for p in resultados.right_hand_landmarks.landmark]).flatten() if resultados.right_hand_landmarks else np.zeros(63)
    return np.concatenate([pose, rostro, mano_izq, mano_der])

# 3. Iniciar Captura Automática
camara = cv2.VideoCapture(0)
romper_ciclos = False # Interruptor de seguridad

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as modelo:
    for palabra in palabras:
        for num_video in range(cantidad_videos):
            for frame_actual in range(cuadros_por_video):
                ret, frame = camara.read()
                if not ret: break
                
                # Procesar imagen
                imagen = cv2.flip(frame, 1)
                imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
                imagen_rgb.flags.writeable = False
                resultados = modelo.process(imagen_rgb)
                imagen_rgb.flags.writeable = True
                imagen_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)

                # Dibujar esqueleto para referencia
                mp_drawing.draw_landmarks(imagen_bgr, resultados.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                                          mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                                          mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1))
                mp_drawing.draw_landmarks(imagen_bgr, resultados.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(imagen_bgr, resultados.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(imagen_bgr, resultados.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

                # Interfaz de grabación
                if frame_actual == 0:
                    cv2.putText(imagen_bgr, f'PREPARATE PARA: {palabra.upper()}', (50, 200), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.imshow('signAR - Recolector de Datos', imagen_bgr)
                    cv2.waitKey(2000) # Pausa de 2 segundos al inicio de cada video
                
                cv2.putText(imagen_bgr, f'Palabra: {palabra} | Video: {num_video}/{cantidad_videos}', (15, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.imshow('signAR - Recolector de Datos', imagen_bgr)

                # Guardar los datos extraídos
                coordenadas = recolectar_coordenadas(resultados)
                ruta_archivo = os.path.join(DIRECTORIO_DATOS, palabra, str(num_video), str(frame_actual))
                np.save(ruta_archivo, coordenadas)

                # Salida de emergencia segura
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    romper_ciclos = True
                    break
            if romper_ciclos:
                break
        if romper_ciclos:
            break

camara.release()
cv2.destroyAllWindows()