# Detección de fauna silvestre en el humedal Brisas del Sol

Proyecto semestral del **Taller de Introducción a Visión por Computadora** (Universidad del Bío-Bío, 2026-2).
**Integrantes:** Milencka Arriagada · Jhosept Ruiz

## Descripción del proyecto

Detector de **8 especies** de fauna de la laguna y las áreas verdes del sector Brisas del Sol (Talcahuano), pensado como apoyo al monitoreo del humedal:

| Clase | Especie |
|---|---|
| `coipo` | *Myocastor coypus* |
| `golondrina_chilena` | *Tachycineta leucopyga* |
| `gorrion` | *Passer domesticus* |
| `tagua` | *Fulica rufifrons* (tagua de frente roja) |
| `taguita` | *Porphyriops melanops* |
| `tortuga_agua` | *Trachemys scripta* |
| `yeco` | *Nannopterum brasilianum* |
| `zorzal` | *Turdus falcklandii* |

El repositorio contiene el **pipeline de inferencia** (Avance 4): carga el modelo entrenado (`best.pt`) con **Ultralytics** y dibuja sobre cada imagen o video, **usando solo OpenCV**, la caja delimitadora, la especie y la confianza de cada detección (un color por especie).

**Modelo (`best.pt`):** YOLO26s, entrenado a 1088 px. Es la versión mejorada del modelo del Avance 3, con el dataset limpio y separado 70/20/10 por especie sin frames repetidos entre train y test, augmentation (zoom-out, brillo, contraluz) y 80 épocas. En el set de prueba obtuvo **mAP50 0,92, mAP50-95 0,66, precisión 0,84 y recall 0,88**. Se entrenó con ~1.300 imágenes (91 % de iNaturalist y 9 % fotos propias del humedal), etiquetadas en Roboflow.

## Librerías necesarias

- **[Ultralytics](https://pypi.org/project/ultralytics/)**: carga el modelo YOLO y hace la inferencia. Instala automáticamente PyTorch y NumPy.
- **[OpenCV](https://pypi.org/project/opencv-python/)** (`opencv-python`): lee imágenes y videos, y dibuja cajas, etiquetas y confianza.
- **[SAHI](https://pypi.org/project/sahi/)** *(opcional)*: inferencia por mosaicos para aves pequeñas o lejanas (opción `--sahi`).
- `argparse` y `pathlib`, de la librería estándar de Python.
- Para abrir el notebook: Jupyter o Google Colab (`matplotlib` solo se usa ahí para mostrar las imágenes ya dibujadas con OpenCV).

### Instalación

```shell
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```shell
python inference.py                          # procesa todas las imágenes de pruebas/ y guarda en resultados/
python inference.py pruebas/yeco_382417051.jpg --mostrar   # una imagen, mostrándola en una ventana
python inference.py mi_video.mp4             # video: guarda resultados/mi_video_deteccion.mp4
python inference.py pruebas/ --sahi 512      # con SAHI (mosaicos de 512 px) para aves pequeñas
```

El umbral de confianza es **0,34**, que coincide con el máximo de la curva F1 de este modelo en el test (0,354, F1 = 0,86), y la imagen se procesa a 1088 px. Los dos valores se cambian al inicio de `inference.py`.

## Estructura del repositorio

```
├── inference.py          # Script de inferencia (Ultralytics + dibujo con OpenCV)
├── inferencia.ipynb      # Notebook con la ejecución y el análisis crítico de cada prueba
├── best.pt               # Modelo YOLO26s entrenado
├── requirements.txt
├── pruebas/              # 25 imágenes nuevas (no están en el dataset) + creditos.csv
├── resultados/           # Las mismas imágenes con la inferencia dibujada
├── resultados_sahi/      # Dos casos procesados con SAHI
└── img/                  # Imágenes de ejemplo para este README
```

## Imágenes de prueba (datos nuevos)

Son 25 fotos de iNaturalist **que no se usaron en el entrenamiento**: se descartó por id cualquier observación presente en el dataset. Se eligieron para poner a prueba el modelo:

- **Referencia (4):** animal claro y cercano.
- **Aves pequeñas o lejanas (4):** golondrina sobre un pastizal, yecos lejos en una laguna, foto a través de binoculares.
- **Condiciones difíciles (8):** contraluz, animal medio tapado, agua turbia, ave en vuelo, tagua salpicando.
- **Muchos individuos (2):** 7 yecos sobre un bote y un grupo de taguas.
- **Especies que el modelo no conoce (7):** capibara, chincol, golondrina de dorso negro y tagua común.

Las fotos tienen licencia CC BY o CC BY-NC. El autor y el link de cada una están en `pruebas/creditos.csv`.

## Ejemplos de inferencia

**Aciertos:** grupo de 7 yecos, golondrinas fotografiadas a través de binoculares, tortuga en agua turbia y taguita tapada por nenúfares.

![Aciertos](img/ejemplo_aciertos.jpg)

**Fallos:** yecos lejanos no detectados, golondrina en vuelo clasificada como yeco, capibaras detectados como coipo y hojas detectadas como golondrina.

![Fallos](img/ejemplo_fallos.jpg)

## Análisis de resultados

El análisis completo, imagen por imagen, está en [`inferencia.ipynb`](inferencia.ipynb). En resumen:

- **Aciertos:** con fotos claras identifica las 8 especies con confianza de 0,8 a 0,9. Tolera la oclusión parcial, el agua turbia, el contraluz y los grupos de varios individuos. No confunde especies muy distintas: un jote junto a los yecos no se detecta.
- **Aves pequeñas o lejanas:** es la principal limitación. Con la inferencia normal no detecta las aves lejanas; con SAHI de 512 px encuentra los yecos de la laguna, pero agrega cajas duplicadas.
- **Poses fuera del dataset:** una golondrina en vuelo vista desde abajo sale como *yeco*.
- **Clases cerradas:** las especies parecidas que no están entre las 8 se asignan a una clase conocida con confianza alta: capibara → coipo, chincol → zorzal o gorrión, golondrina de dorso negro → golondrina chilena.
- **Falsos positivos por forma y cajas duplicadas:** un racimo de hojas contra el cielo sale como golondrina, y un coipo grande recibe 2 cajas.

**Mejoras propuestas:** más fotos propias del humedal con aves lejanas y en vuelo; imágenes negativas o una clase *otro* con especies parecidas; SAHI solo para fotos grandes, con un filtro de duplicados; y separar tagua común de tagua de frente roja si el monitoreo necesita la especie exacta.
