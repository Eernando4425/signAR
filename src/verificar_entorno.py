"""Comprueba que el entorno está bien instalado.  Uso: python src/verificar_entorno.py"""
import sys
from importlib import metadata


def version(paquete):
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return None


def main():
    problemas = []
    v = sys.version_info
    print(f"Python {v.major}.{v.minor}.{v.micro}")
    if not (v.major == 3 and 9 <= v.minor <= 11):
        problemas.append("TensorFlow 2.15 necesita Python 3.9 a 3.11 (recomendado 3.10)")

    print("\nPaquetes instalados:")
    for p in ("numpy", "tensorflow", "mediapipe", "scikit-learn",
              "opencv-contrib-python", "opencv-python"):
        print(f"  {p:24} {version(p) or '-'}")

    for p in ("tensorflow", "mediapipe", "scikit-learn"):
        if not version(p):
            problemas.append(f"Falta instalar {p}")
    numpy_v = version("numpy")
    if numpy_v and int(numpy_v.split(".")[0]) >= 2:
        problemas.append("NumPy 2.x rompe TensorFlow 2.15: pip install numpy==1.26.4")
    if version("opencv-python") and version("opencv-contrib-python"):
        problemas.append("opencv-python y opencv-contrib-python juntos se pisan: "
                         "pip uninstall -y opencv-python")
    if not (version("opencv-python") or version("opencv-contrib-python")):
        problemas.append("Falta OpenCV: pip install opencv-contrib-python")

    print("\nImportando de verdad:")
    for modulo in ("numpy", "cv2", "mediapipe", "sklearn", "tensorflow"):
        try:
            __import__(modulo)
            print(f"  {modulo:12} OK")
        except Exception as e:  # noqa: BLE001
            print(f"  {modulo:12} FALLA ({type(e).__name__}: {e})")
            problemas.append(f"No se pudo importar {modulo}")

    print("\nCamara:")
    try:
        import cv2
        cam = cv2.VideoCapture(0)
        ok, _ = cam.read()
        cam.release()
        print("  OK" if ok else "  FALLA (no entrega imagen)")
        if not ok:
            problemas.append("La camara no entrega imagen (revisa permisos o si otra app la usa)")
    except Exception as e:  # noqa: BLE001
        print(f"  FALLA ({e})")
        problemas.append("No se pudo probar la camara")

    print("\n" + ("TODO BIEN" if not problemas else "PROBLEMAS ENCONTRADOS:"))
    for p in problemas:
        print(" -", p)
    sys.exit(1 if problemas else 0)


if __name__ == "__main__":
    main()
