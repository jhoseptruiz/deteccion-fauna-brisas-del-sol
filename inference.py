"""Inferencia del modelo de fauna de Brisas del Sol sobre imágenes o videos nuevos.

Carga el modelo entrenado (best.pt, YOLO26s mejorado a partir del Avance 3) con Ultralytics
y dibuja las cajas, la especie y la confianza usando solo OpenCV.

Uso:
    python inference.py pruebas/                 # todas las imágenes de una carpeta
    python inference.py pruebas/zorzal_1.jpg     # una imagen
    python inference.py video.mp4                # un video (guarda el resultado en resultados/)
    python inference.py pruebas/ --mostrar       # además abre una ventana (tecla para avanzar, ESC sale)
    python inference.py pruebas/ --sahi 512      # inferencia por mosaicos de 512 px (aves pequeñas o lejanas)
"""
import argparse
from pathlib import Path

import cv2 as cv
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
IMAGENES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".mov", ".avi", ".mkv"}

# Umbral de confianza: máximo de la curva F1 de este modelo en el test (0,354, F1 0,86); se usa 0,34 (F1 0,859)
UMBRAL = 0.34
IMGSZ = 1088  # resolución con la que se entrenó el modelo

# Un color fijo (BGR) por especie para distinguirlas en la imagen
COLORES = {
    "coipo": (40, 90, 160), "golondrina_chilena": (200, 120, 0), "gorrion": (60, 160, 230),
    "tagua": (60, 60, 220), "taguita": (180, 60, 180), "tortuga_agua": (60, 170, 60),
    "yeco": (30, 30, 30), "zorzal": (0, 200, 230),
}


def predecir(modelo, frame, sahi=None):
    """Devuelve una lista de (x1, y1, x2, y2, especie, confianza).
    Normal: YOLO sobre la imagen completa. Con sahi=N: SAHI corta la imagen en mosaicos de N px con 20 % de solape."""
    if sahi:
        from sahi.predict import get_sliced_prediction
        r = get_sliced_prediction(cv.cvtColor(frame, cv.COLOR_BGR2RGB), sahi_modelo(modelo), slice_height=sahi,
                                  slice_width=sahi, overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
        return [(*map(int, o.bbox.to_xyxy()), o.category.name, float(o.score.value)) for o in r.object_prediction_list]
    res = modelo.predict(frame, imgsz=IMGSZ, conf=UMBRAL, verbose=False)[0]
    return [(*(int(v) for v in c.xyxy[0]), modelo.names[int(c.cls[0])], float(c.conf[0])) for c in res.boxes]


_SAHI = {}


def sahi_modelo(modelo):
    """Envuelve el mismo best.pt para SAHI (se crea una sola vez)."""
    if "m" not in _SAHI:
        from sahi import AutoDetectionModel
        _SAHI["m"] = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=modelo.ckpt_path,
                                                        confidence_threshold=UMBRAL, image_size=IMGSZ)
    return _SAHI["m"]


def dibujar(frame, detecciones):
    """Dibuja con OpenCV cada detección: caja, especie y confianza."""
    img = frame.copy()
    h, w = img.shape[:2]
    grosor = max(2, round(max(h, w) / 500))          # líneas visibles en fotos grandes y chicas
    escala = max(0.5, max(h, w) / 1400)
    for x1, y1, x2, y2, especie, conf in detecciones:
        color = COLORES.get(especie, (0, 255, 0))
        cv.rectangle(img, (x1, y1), (x2, y2), color, grosor)
        texto = f"{especie} {conf:.2f}"
        (tw, th), base = cv.getTextSize(texto, cv.FONT_HERSHEY_SIMPLEX, escala, grosor)
        y_txt = y1 - 6 if y1 - th - base - 6 > 0 else y1 + th + base + 6   # si no cabe arriba, va adentro
        cv.rectangle(img, (x1, y_txt - th - base), (x1 + tw + 6, y_txt + base), color, -1)
        cv.putText(img, texto, (x1 + 3, y_txt), cv.FONT_HERSHEY_SIMPLEX, escala, (255, 255, 255), grosor, cv.LINE_AA)
    resumen = f"{len(detecciones)} deteccion(es)" if detecciones else "sin detecciones"
    cv.putText(img, resumen, (10, int(40 * escala)), cv.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 255), grosor, cv.LINE_AA)
    return img


def procesar_imagen(modelo, ruta, salida, mostrar, sahi=None):
    frame = cv.imread(str(ruta))
    if frame is None:
        print(f"No se pudo leer {ruta}")
        return
    dets = predecir(modelo, frame, sahi)
    img = dibujar(frame, dets)
    cv.imwrite(str(salida / ruta.name), img)
    print(f"{ruta.name}: " + (", ".join(f"{d[4]} {d[5]:.2f}" for d in dets) or "sin detecciones"))
    if mostrar:
        cv.imshow("Fauna Brisas del Sol", img)
        return cv.waitKey(0) != 27
    return True


def procesar_video(modelo, ruta, salida, mostrar, sahi=None):
    cap = cv.VideoCapture(str(ruta))
    if not cap.isOpened():
        print(f"No se pudo abrir el video {ruta}")
        return
    fps = cap.get(cv.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    destino = salida / (ruta.stem + "_deteccion.mp4")
    escritor = cv.VideoWriter(str(destino), cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        img = dibujar(frame, predecir(modelo, frame, sahi))
        escritor.write(img)
        n += 1
        if mostrar:
            cv.imshow("Fauna Brisas del Sol", img)
            if cv.waitKey(1) == 27:
                break
    cap.release()
    escritor.release()
    print(f"{ruta.name}: {n} frames procesados -> {destino}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente", nargs="?", default=str(BASE / "pruebas"), help="imagen, video o carpeta")
    ap.add_argument("--modelo", default=str(BASE / "best.pt"))
    ap.add_argument("--salida", default=str(BASE / "resultados"))
    ap.add_argument("--mostrar", action="store_true", help="mostrar cada resultado en una ventana")
    ap.add_argument("--sahi", type=int, metavar="N", help="usar SAHI con mosaicos de N px (requiere: pip install sahi)")
    args = ap.parse_args()

    modelo_path, fuente, salida = Path(args.modelo), Path(args.fuente), Path(args.salida)
    if not modelo_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo en {modelo_path}")
    if not fuente.exists():
        raise FileNotFoundError(f"No existe {fuente}")
    salida.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(str(modelo_path))

    archivos = sorted(fuente.iterdir()) if fuente.is_dir() else [fuente]
    for ruta in archivos:
        ext = ruta.suffix.lower()
        if ext in IMAGENES:
            if procesar_imagen(modelo, ruta, salida, args.mostrar, args.sahi) is False:
                break
        elif ext in VIDEOS:
            procesar_video(modelo, ruta, salida, args.mostrar, args.sahi)
    if args.mostrar:
        cv.destroyAllWindows()
    print(f"Resultados guardados en {salida}")


if __name__ == "__main__":
    main()
