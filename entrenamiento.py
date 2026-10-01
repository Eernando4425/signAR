import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# 1. Configuración de datos
DIRECTORIO_DATOS = os.path.join('dataset')
palabras = np.array(['hola', 'gracias', 'ayuda'])
cantidad_videos = 30
cuadros_por_video = 30

# Mapear palabras a números (0, 1, 2)
mapa_etiquetas = {etiqueta: num for num, etiqueta in enumerate(palabras)}

print("Cargando el dataset en la memoria...")
secuencias, etiquetas = [], []

for palabra in palabras:
    for video in range(cantidad_videos):
        ventana = []
        for cuadro in range(cuadros_por_video):
            # Cargar cada archivo .npy
            resultado = np.load(os.path.join(DIRECTORIO_DATOS, palabra, str(video), f"{cuadro}.npy"))
            ventana.append(resultado)
        secuencias.append(ventana)
        etiquetas.append(mapa_etiquetas[palabra])

# Convertir a matrices de NumPy
X = np.array(secuencias)
y = to_categorical(etiquetas).astype(int)

# Separar el 5% de los datos para hacerle un "examen sorpresa" a la IA al final
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# 2. Construir el "Cerebro" (Red Neuronal LSTM)
modelo = Sequential()
# Capa 1: Recibe los 30 cuadros con 1662 puntos cada uno
modelo.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 1662)))
# Capa 2 y 3: Procesamiento profundo
modelo.add(LSTM(128, return_sequences=True, activation='relu'))
modelo.add(LSTM(64, return_sequences=False, activation='relu'))
# Capas de decisión final
modelo.add(Dense(64, activation='relu'))
modelo.add(Dense(32, activation='relu'))
# Capa de salida: 3 neuronas (una por cada palabra)
modelo.add(Dense(palabras.shape[0], activation='softmax'))

# 3. Compilar el modelo
modelo.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

print("¡Iniciando el entrenamiento de la IA!")
# Entrenar durante 150 ciclos (épocas)
modelo.fit(X_train, y_train, epochs=150)

# 4. Guardar el modelo terminado
modelo.save('modelo_signar.keras')
print("¡Entrenamiento finalizado! Cerebro guardado como 'modelo_signar.keras'")
