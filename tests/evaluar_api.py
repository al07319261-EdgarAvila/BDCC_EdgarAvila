"""Pruebas de caja negra desde HTTP y medición local. Requiere la API en ejecución."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import requests

DIALOGOS = [
    ("Saludo y descripción", [("Hola", "saludo", "responder"), ("¿Qué es BDCC?", "club", "responder")]),
    ("Catálogo y actividades", [("¿Qué títulos competitivos ofrecen?", "juegos", "responder"),
                                ("¿Qué tipo de eventos hacen?", "actividades", "responder")]),
    ("Inscripción y contexto", [("Quiero inscribirme", "inscripcion", "pedir_juego"),
                                 ("SF6", "inscripcion", "responder"),
                                 ("¿Y el costo?", "costo", "responder")]),
    ("Aclaración de juego", [("Quiero inscribirme a Smash y SF6", "inscripcion", "pedir_juego"),
                             ("Smash", "inscripcion", "responder")]),
    ("Sede y contacto", [("¿Dónde es el evento?", "lugar", "responder"),
                          ("¿Cómo contacto al staff?", "contacto", "responder")]),
    ("Cambio de juego", [("Hola, quiero inscribirme a SF6", "inscripcion", "responder"),
                           ("¿Cuánto cuesta inscribirme a Fatal Fury?", "costo", "responder")]),
    ("Fuera del dominio", [("¿Va a llover mañana?", "fallback", "reformular"),
                            ("¿Qué es un carro?", "fallback", "reformular"),
                            ("¿Cómo está la temperatura?", "fallback", "reformular")]),
    ("Continuidad de evidencia", [("Identifica este equipo", "equipo", "pedir_imagen")]),
    ("Reinicio y despedida", [("Cancelar", "cancelar", "reiniciar"),
                              ("¿Y el costo?", "costo", "pedir_juego"),
                              ("Hasta luego", "despedida", "responder")]),
]


def evaluar(url, fotos, token=""):
    cliente = requests.Session()
    if token:
        cliente.headers["Authorization"] = f"Bearer {token}"
    tiempos = {"texto": [], "vision": []}
    casos, controles = [], []

    def chat(texto, estado=None, imagen=None):
        inicio = perf_counter()
        if imagen is not None:
            respuesta = cliente.post(url + "/v1/chat", timeout=25,
                                     data={"mensaje": texto, "estado": json.dumps(estado or {})},
                                     files={"imagen": ("foto.jpg", imagen, "image/jpeg")})
        else:
            respuesta = cliente.post(url + "/v1/chat", timeout=25,
                                     json={"mensaje": texto, "estado": estado if estado is not None else {}})
        return respuesta, (perf_counter() - inicio) * 1000

    def control(nombre, correcto):
        controles.append({"caso": nombre, "ok": bool(correcto)})

    salud = cliente.get(url + "/health", timeout=10)
    control("Servicio HTTP activo y archivo visual presente",
            salud.status_code == 200 and salud.json().get("archivo_visual"))
    chat("¿Qué es BDCC?")
    for grupo, turnos in DIALOGOS:
        estado = {}
        for texto, intencion, accion in turnos:
            respuesta, ms = chat(texto, estado)
            datos = respuesta.json()
            casos.append({"dialogo": grupo, "texto": texto, "intencion_esperada": intencion,
                          "intencion": datos.get("intencion"), "accion_esperada": accion,
                          "accion": datos.get("accion"),
                          "ok": (respuesta.status_code == 200 and datos.get("intencion") == intencion
                                 and datos.get("accion") == accion)})
            if respuesta.ok:
                estado = datos["estado"]
            tiempos["texto"].append(ms)

    a, _ = chat("Quiero inscribirme a SF6")
    b, _ = chat("¿Y el costo?")
    c, _ = chat("¿Y el costo?", a.json()["estado"])
    d, _ = chat("Cancelar", c.json()["estado"])
    control("Sesiones independientes", b.json()["estado"]["juego"] is None
            and c.json()["estado"]["juego"] == "Street Fighter 6")
    control("Reinicio devuelve estado vacío", d.json()["estado"] ==
            {"juego": None, "pendiente": None, "espera_imagen": False})
    emp, _ = chat("")
    control("Entrada vacía devuelve HTTP 400", emp.status_code == 400)
    inval, _ = chat("hola", {"juego": []})
    control("Estado alterado devuelve HTTP 400", inval.status_code == 400)
    largo, _ = chat("a" * 601)
    control("Límite textual validado", largo.status_code == 400)
    mal = cliente.post(url + "/v1/chat", data="texto", timeout=10)
    control("Content-Type incompatible devuelve HTTP 415", mal.status_code == 415)
    corrupta, _ = chat("", imagen=b"no es una imagen")
    control("Imagen inválida devuelve HTTP 422", corrupta.status_code == 422)
    pesada, _ = chat("", imagen=b"x" * (5 * 1024 * 1024 + 1))
    control("Imagen de más de 5 MB rechazada", pesada.status_code == 413)
    control("Solicitud trazable con mismo ID", emp.headers["X-Request-ID"] == emp.json()["solicitud"])
    control("Respuesta sin persistencia en caché", emp.headers.get("Cache-Control") == "no-store")

    for clase in ("camara", "audifonos", "laptop"):
        muestra = fotos / f"demo_{clase}.jpg"
        datos_imagen = muestra.read_bytes()
        chat("", imagen=datos_imagen)
        for _ in range(3):
            resultado, ms = chat("", imagen=datos_imagen)
            tiempos["vision"].append(ms)
        foto = resultado.json()
        control(f"Ruta HTTP visual · {clase}", resultado.status_code == 200
                and foto.get("accion") == "clasificar_imagen" and foto["visual"]["clase"] == clase)

    accion = []
    for grupo, _ in DIALOGOS:
        accion.append(all(x["ok"] for x in casos if x["dialogo"] == grupo))
    n = len(casos)
    etiquetas = sum(x["intencion"] == x["intencion_esperada"] for x in casos)
    fuera = [x for x in casos if x["intencion_esperada"] == "fallback"]
    return {
        "turnos": casos, "controles": controles, "turnos_correctos": sum(x["ok"] for x in casos),
        "intenciones_correctas": etiquetas, "total_turnos": n,
        "dialogos_correctos": sum(accion), "total_dialogos": len(accion),
        "fuera_de_dominio_correctos": sum(x["ok"] for x in fuera), "total_fuera_de_dominio": len(fuera),
        "tiempos_ms": {k: {"n": len(v), "mediana": round(median(v), 2),
                           "p95": round(float(np.percentile(v, 95)), 2)} for k, v in tiempos.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--fotos", type=Path, default=Path("resultados"))
    parser.add_argument("--salida", type=Path, default=Path("resultados/pruebas_http.json"))
    args = parser.parse_args()
    mediciones = evaluar(args.url.rstrip("/"), args.fotos, os.environ.get("BDCC_API_TOKEN", ""))
    args.salida.parent.mkdir(exist_ok=True, parents=True)
    args.salida.write_text(json.dumps(mediciones, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f'{mediciones["turnos_correctos"]}/{mediciones["total_turnos"]} turnos correctos · '
          f'{mediciones["dialogos_correctos"]}/{mediciones["total_dialogos"]} diálogos completos')
    for control in mediciones["controles"]:
        print("OK" if control["ok"] else "FALLO", control["caso"])
    if not all(x["ok"] for x in mediciones["controles"]):
        raise SystemExit(1)
