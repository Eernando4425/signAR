signAR: Traductor Bidireccional de LSM con Realidad Aumentada y Edge Computing

signAR es un proyecto de investigación y desarrollo (I+D) enfocado en crear un ecosistema de hardware y software capaz de traducir en tiempo real la Lengua de Señas Mexicana (LSM). A diferencia de los sistemas tradicionales, signAR integra el procesamiento de gesticulación facial y lenguaje corporal, elementos fundamentales para la semántica de la LSM.

El Problema y la Solución

La Lengua de Señas Mexicana no se compone únicamente del abecedario manual. Su tono, gramática e intención dependen intrínsecamente del espacio, la postura del torso y las expresiones faciales. Los guantes hápticos actuales no logran capturar esta dimensionalidad.

La Solución: Un sistema de visión computacional no invasivo.
Utilizamos una Arquitectura Híbrida distribuida:

Lentes AR (Input/Output ligero): Dispositivo vestible con cámara y pantalla, encargado de capturar el audio del oyente, proyectar subtítulos (Speech-to-Text) y transmitir datos.

Smartphone (Edge Computing): Encargado del procesamiento pesado (Computer Vision). Captura los movimientos, rostro y cuerpo del usuario sordo, traduce la LSM a texto/voz (Text-to-Speech) y procesa la señal bidireccional.

Arquitectura del Sistema

El flujo de comunicación bidireccional funciona de la siguiente manera:

Vía Oyente ➡️ Usuario Sordo:
Micrófono de Lentes -> Smartphone (Speech-to-Text) -> Lentes AR (Subtítulos en pantalla)

Vía Usuario Sordo ➡️ Oyente:
Cámara del Smartphone -> MediaPipe Holistic (Extracción de Landmarks) -> Modelo de IA (Traducción LSM) -> Smartphone (Altavoz: Text-to-Speech)

Estructura del Repositorio

El proyecto está organizado en las siguientes carpetas principales:

signAR/
├── hardware/               # Modelos 3D (STL/CAD), esquemas de circuitos y lista de materiales (BOM).
├── software_edge/          # Código fuente para el smartphone (Python/App) y MediaPipe.
├── firmware_lentes/        # Código para el microcontrolador de los lentes (ej. ESP32, comunicación Bluetooth).
├── datasets/               # Scripts para la recolección y preprocesamiento de datos (Landmarks LSM).
├── docs/                   # Documentación técnica, diagramas y borradores del Artículo Científico.
└── README.md               # Este archivo.



Stack Tecnológico (Propuesto)

Visión Computacional: Google MediaPipe (Holistic: Rostro, Manos, Pose), OpenCV.

Inteligencia Artificial: TensorFlow / PyTorch (Redes Neuronales Recurrentes o Transformers para secuencia temporal).

Hardware Vestible: Microcámara, Módulo Bluetooth/Wi-Fi, Micro-pantalla (HUD), Microcontrolador ligero.

Diseño e Impresión 3D: Fusion 360, GrabCAD.

Roadmap (Hoja de Ruta)

$$x$$

 Definición de la Arquitectura Física (Sistema Híbrido).

$$$$

 Definición de la Lista de Materiales (BOM) para el prototipo de hardware.

$$$$

 Modelado 3D del armazón y soportes.

$$$$

 Desarrollo del pipeline de extracción de datos con MediaPipe.

$$$$

 Entrenamiento del modelo base con muestras de LSM.

$$$$

 Integración de comunicación Bluetooth entre Lentes y Smartphone.

$$$$

 Redacción y publicación de Artículo Científico.

Proyecto desarrollado para estadías universitarias y postulación a la Beca Premio Querétaro.
