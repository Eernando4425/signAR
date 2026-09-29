# 🤟 signAR - Traductor de Lengua de Señas Mexicana (LSM) con IA en Tiempo Real

**signAR** es un sistema de visión por computadora e Inteligencia Artificial diseñado para interpretar la Lengua de Señas Mexicana (LSM) en tiempo real. Utiliza redes neuronales recurrentes (LSTM) para analizar secuencias temporales de movimiento a través de una cámara web, traduciendo los gestos en texto.

Este proyecto fue desarrollado como propuesta tecnológica para el **Premio Querétaro de Ciencia, Tecnología e Innovación**.

## 🧠 Arquitectura del Sistema

El proyecto está dividido en tres fases principales que operan de manera modular:

1. **Extracción de Características (Data Collection):** Utiliza MediaPipe Holistic para mapear 1,662 puntos clave (landmarks) del cuerpo humano (rostro, postura y ambas manos) por cada cuadro de video.
2. **Entrenamiento del Modelo (Deep Learning):** Emplea una arquitectura de Red Neuronal LSTM (Long Short-Term Memory) construida con TensorFlow/Keras. A diferencia de los modelos de imagen estática, la red LSTM comprende el contexto temporal del movimiento (30 cuadros por seña).
3. **Inferencia en Tiempo Real:** Un motor visual con OpenCV que procesa el video en vivo, alimenta la memoria a corto plazo del modelo y despliega la predicción en pantalla cuando supera un umbral de confianza del 85%.

## 🛠️ Tecnologías Utilizadas

* **Lenguaje:** Python 3.10
* **Visión por Computadora:** OpenCV, MediaPipe
* **Machine Learning:** TensorFlow 2.15, Keras, Scikit-Learn
* **Procesamiento de Datos:** NumPy 1.26.4

## 📂 Estructura del Proyecto

```text
signAR/
├── src/
│   ├── vision.py          # Script de recolección automatizada de datos
│   ├── entrenamiento.py   # Arquitectura de la red LSTM y script de entrenamiento
│   ├── reconocimiento.py  # Motor de inferencia en tiempo real con webcam
│   └── modelo_signar.keras # Cerebro artificial entrenado (Generado localmente)
├── dataset/               # Carpeta generada de datos biométricos (.npy)
├── .gitignore             # Reglas de exclusión para GitHub
└── README.md              # Documentación del proyecto
