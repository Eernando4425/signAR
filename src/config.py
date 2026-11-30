"""Configuración central de signAR (alfabeto LSM, solo mano derecha).

Todo lo que comparten captura, entrenamiento y reconocimiento vive aquí,
para cambiar una cosa en un solo lugar.
"""
from pathlib import Path

# --- Rutas (relativas a la raíz del proyecto, funcionan desde cualquier carpeta) ---
RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "dataset"
MODELOS = RAIZ / "models"

# --- Clases ---
# Alfabeto LSM del cartel: 29 letras. Se usa "enie" en vez de "ñ" para evitar
# problemas con nombres de carpeta y con el texto de OpenCV.
LETRAS = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "ll", "m",
          "n", "enie", "o", "p", "q", "r", "rr", "s", "t", "u", "v", "w", "x", "y", "z"]

# Letras que llevan movimiento (las que tienen flecha en el cartel)
LETRAS_DINAMICAS = ["j", "k", "ll", "enie", "q", "rr", "x", "z"]

# Clases extra. "nada" = mano en reposo / sin seña / sin mano, para que el modelo
# no escriba letras todo el tiempo.
ESPECIALES = ["espacio", "borrar", "nada"]
CLASES = LETRAS + ESPECIALES

# Cómo se escribe cada clase en el texto final
TEXTO = {c: c for c in LETRAS}
TEXTO["enie"] = "ñ"

# Instrucciones para quien graba las clases especiales
# (PENDIENTE DE CONFIRMAR: son una propuesta, no son parte oficial de la LSM)
INSTRUCCIONES_ESPECIALES = {
    "espacio": "Palma abierta, dedos separados, hacia la camara",
    "borrar": "Puno cerrado con el pulgar hacia abajo",
    "nada": "Mano relajada o moviendose SIN hacer sena (tambien vale sin mano)",
}
# Clases que se pueden grabar sin que la mano esté visible
CLASES_SIN_MANO_OK = ["nada"]

# --- Datos ---
MANO = "Right"              # mano que se reconoce (con la imagen en espejo)
VENTANA = 24                # cuadros por muestra (~0.8 s a 30 fps)
MUESTRAS_POR_CLASE = 40     # muestras a grabar por clase y por persona
MIN_CUADROS_CON_MANO = 0.8  # una muestra se descarta si la mano se ve menos de esto
PAUSA_ENTRE_MUESTRAS_S = 1.0

# --- Reconocimiento (se usa en el día 3) ---
UMBRAL_CONFIANZA = 0.85
