from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASES = ("camara", "audifonos", "laptop")
NOMBRES = {"camara": "Cámara", "audifonos": "Audífonos", "laptop": "Laptop"}
USOS = {
    "camara": "Una cámara puede apoyar la transmisión del evento.",
    "audifonos": "Los audífonos pueden apoyar el monitoreo de audio y los comentarios.",
    "laptop": "Una laptop puede apoyar el registro, la administración del bracket o la transmisión.",
}
MODEL = Path(__file__).resolve().parents[1] / "modelos" / "bdcc_efficientnetb0.tflite"
MAX_BYTES = 5 * 1024 * 1024
SIZE = 224


class ImagenInvalida(ValueError):
    pass


def preparar_imagen(datos):
    if not datos or len(datos) > MAX_BYTES:
        raise ImagenInvalida("Adjunta una imagen de hasta 5 MB.")
    try:
        with Image.open(BytesIO(datos)) as origen:
            if origen.format not in ("JPEG", "PNG", "WEBP"):
                raise ImagenInvalida("Usa una foto en formato JPG, PNG o WEBP.")
            if origen.width * origen.height > 20_000_000:
                raise ImagenInvalida("La resolución excede 20 megapíxeles.")
            if getattr(origen, "n_frames", 1) > 1:
                raise ImagenInvalida("Adjunta una sola imagen fija.")
            rgb = ImageOps.exif_transpose(origen).convert("RGB")
            lienzo = ImageOps.pad(rgb, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
            return np.asarray(lienzo, dtype=np.float32)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ImagenInvalida("No se pudo abrir la imagen. Usa un JPG, PNG o WEBP válido.") from error


class ModeloVisual:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter

        self.interprete = Interpreter(model_path=str(MODEL), num_threads=2)
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]["index"]
        self.salida = self.interprete.get_output_details()[0]["index"]
        self.lock = Lock()

    def puntuaciones(self, pixeles):
        with self.lock:
            self.interprete.set_tensor(self.entrada, pixeles[None, ...])
            self.interprete.invoke()
            return self.interprete.get_tensor(self.salida)[0]


@lru_cache(maxsize=1)
def modelo_visual():
    return ModeloVisual()


def resultado_visual(scores):
    orden = np.argsort(scores)
    primero, segundo = orden[-1], orden[-2]
    score, margen = float(scores[primero]), float(scores[primero] - scores[segundo])
    return {
        "clase": CLASES[primero], "puntuacion": round(score, 5),
        "margen": round(margen, 5), "aceptada": score >= .70 and margen >= .20,
    }


def inferir(datos):
    pixeles = preparar_imagen(datos)
    return resultado_visual(modelo_visual().puntuaciones(pixeles))
