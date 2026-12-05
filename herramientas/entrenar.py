"""Reconstruye el modelo visual y evalúa los clasificadores con particiones fijas."""
import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import requests
from sklearn.metrics import classification_report, confusion_matrix

from asistente.nlp import SEED, modelo_textual, particiones
from asistente.vision import CLASES, MODEL, ModeloVisual, preparar_imagen, resultado_visual

URLS = [
    "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1",
    "https://huggingface.co/datasets/HuggingFaceM4/Caltech-101/resolve/main/caltech-101.zip",
]
MD5 = "3138e1922a9193bfa496528edbbc45d0"
CATEGORIAS = ("camera", "headphone", "laptop")
NEGATIVOS = ("cup", "chair", "cellphone", "umbrella", "watch")


def descargar(ruta):
    def archivo_original(archivo):
        if not archivo.is_file():
            return False
        with archivo.open("rb") as entrada:
            return hashlib.file_digest(entrada, "md5").hexdigest() == MD5

    if archivo_original(ruta):
        return
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".partial")
    for url in URLS:
        try:
            with requests.get(url, stream=True, timeout=(15, 60)) as respuesta, temporal.open("wb") as salida:
                respuesta.raise_for_status()
                for bloque in respuesta.iter_content(chunk_size=1024 * 1024):
                    salida.write(bloque)
            if archivo_original(temporal):
                temporal.replace(ruta)
                return
        except requests.RequestException as error:
            print(f"Fuente temporalmente inaccesible ({type(error).__name__}).", flush=True)
        finally:
            temporal.unlink(missing_ok=True)
    raise RuntimeError("No se obtuvo el ZIP original de Caltech 101. Descárgalo y pásalo con --archivo.")


def extraer(ruta):
    grupos = {carpeta: {} for carpeta in CATEGORIAS + NEGATIVOS}
    with zipfile.ZipFile(ruta) as z:
        miembro = next(n for n in z.namelist() if n.endswith("101_ObjectCategories.tar.gz"))
        with z.open(miembro) as comprimido, tarfile.open(fileobj=comprimido, mode="r|gz") as archivo:
            for entrada in archivo:
                nombre = Path(entrada.name)
                carpeta = nombre.parent.name
                if entrada.isfile() and carpeta in grupos and nombre.suffix.lower() == ".jpg":
                    grupos[carpeta][nombre.name] = archivo.extractfile(entrada).read()
    return grupos


def sets_visuales(grupos):
    salida = {parte: [] for parte in ("train", "val", "test")}
    vistos = set()
    for etiqueta, carpeta in enumerate(CATEGORIAS):
        filas = []
        for nombre, datos in sorted(grupos[carpeta].items()):
            pixeles = preparar_imagen(datos)
            firma = hashlib.sha256(pixeles.tobytes()).digest()
            if firma not in vistos:
                vistos.add(firma)
                filas.append((etiqueta, f"{carpeta}/{nombre}", datos))
        orden = np.random.default_rng(SEED).permutation(len(filas))
        train, val = int(.6 * len(filas)), int(.2 * len(filas))
        for parte, ids in zip(salida, (orden[:train], orden[train:train + val], orden[train + val:])):
            salida[parte].extend(filas[i] for i in ids)
    return salida


def entrenar(sets):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                                input_shape=(224, 224, 3), pooling="avg")
    base.trainable = False
    cabeza = tf.keras.Sequential([
        tf.keras.Input(shape=(1280,)),
        tf.keras.layers.Dense(len(CLASES), activation="softmax"),
    ])
    cabeza.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="sparse_categorical_crossentropy")

    def vectores(filas):
        x = np.stack([preparar_imagen(datos) for _, _, datos in filas])
        y = np.asarray([etiqueta for etiqueta, _, _ in filas])
        features = [base(x[i:i + 16], training=False).numpy() for i in range(0, len(x), 16)]
        return np.concatenate(features), y

    x_train, y_train = vectores(sets["train"])
    x_val, y_val = vectores(sets["val"])
    azar = np.random.default_rng(SEED)
    historial, mejor, espera = [], float("inf"), 0
    for epoca in range(1, 51):
        orden = azar.permutation(len(x_train))
        for lote in np.array_split(orden, range(16, len(orden), 16)):
            cabeza.train_on_batch(x_train[lote], y_train[lote])
        pred = cabeza(x_val, training=False).numpy()
        loss = float(np.mean(-np.log(np.clip(pred[np.arange(len(y_val)), y_val], 1e-8, 1))))
        acc = float(np.mean(pred.argmax(axis=1) == y_val))
        historial.append({"epoca": epoca, "val_loss": loss, "val_accuracy": acc})
        print(f"Época {epoca:02d} | pérdida validación {loss:.4f} | exactitud {acc:.1%}", flush=True)
        if loss < mejor:
            mejor, espera, pesos = loss, 0, cabeza.get_weights()
        else:
            espera += 1
            if espera == 5:
                break
    cabeza.set_weights(pesos)
    entrada = tf.keras.Input(batch_shape=(1, 224, 224, 3), name="imagen")
    modelo = tf.keras.Model(entrada, cabeza(base(entrada, training=False)))
    with tempfile.TemporaryDirectory() as carpeta:
        exportado = str(Path(carpeta) / "export")
        modelo.export(exportado, verbose=False)
        convertidor = tf.lite.TFLiteConverter.from_saved_model(exportado)
        convertidor.optimizations = [tf.lite.Optimize.DEFAULT]
        convertidor.target_spec.supported_types = [tf.float16]
        MODEL.parent.mkdir(exist_ok=True)
        MODEL.write_bytes(convertidor.convert())
    return historial


def reporte(y, pred, etiquetas):
    return {"reporte": classification_report(y, pred, labels=etiquetas, output_dict=True, zero_division=0),
            "matriz": confusion_matrix(y, pred, labels=etiquetas).tolist(), "clases": list(etiquetas)}


def evaluar(sets, grupos, salida, historial):
    _, texto_test = particiones()
    x, y = zip(*texto_test)
    pred = modelo_textual().predict(x)
    nlp = reporte(y, pred, sorted(set(y)))
    nlp["errores"] = [{"texto": frase, "esperada": real, "predicha": str(predicha)}
                      for frase, real, predicha in zip(x, y, pred) if real != predicha]
    visual = ModeloVisual()

    def predecir(datos):
        return resultado_visual(visual.puntuaciones(preparar_imagen(datos)))

    pruebas = [(CLASES[etiqueta], nombre, predecir(datos)) for etiqueta, nombre, datos in sets["test"]]
    resultados = reporte([a[0] for a in pruebas], [a[2]["clase"] for a in pruebas], CLASES)
    resultados["aceptadas"] = sum(a[2]["aceptada"] for a in pruebas)
    resultados["correctas_aceptadas"] = sum(a[0] == a[2]["clase"] and a[2]["aceptada"] for a in pruebas)
    resultados["particiones"] = {parte: {clase: sum(i == j for i, _, _ in filas)
                                for j, clase in enumerate(CLASES)} for parte, filas in sets.items()}
    resultados["fuera_de_catalogo"] = [
        {"objeto": nombre, "imagen": archivo, **predecir(datos)}
        for nombre in NEGATIVOS for archivo, datos in sorted(grupos[nombre].items())[:4]
    ]
    resultados["historial"] = historial
    salida.mkdir(parents=True, exist_ok=True)
    for i, clase in enumerate(CLASES):
        candidatos = [(e, n, d) for e, n, d in sets["test"] if e == i]
        elegido = next((d for _, _, d in candidatos if predecir(d)["aceptada"]), candidatos[0][2])
        (salida / f"demo_{clase}.jpg").write_bytes(elegido)
    (salida / "metricas_modelos.json").write_text(
        json.dumps({"texto": nlp, "vision": resultados}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Texto {nlp['reporte']['accuracy']:.1%} · Visión {resultados['reporte']['accuracy']:.1%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archivo", type=Path, default=Path("datos/caltech-101.zip"))
    parser.add_argument("--salida", type=Path, default=Path("resultados"))
    parser.add_argument("--solo-evaluar", action="store_true")
    args = parser.parse_args()
    descargar(args.archivo)
    grupos = extraer(args.archivo)
    conjuntos = sets_visuales(grupos)
    historial = [] if args.solo_evaluar else entrenar(conjuntos)
    evaluar(conjuntos, grupos, args.salida, historial)
