import hmac
import json
import logging
import os
from time import perf_counter
from uuid import uuid4

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from .agente import estado_valido, responder
from .vision import MAX_BYTES, MODEL, ImagenInvalida

MAX_BODY = MAX_BYTES + 64 * 1024
MAX_TEXT = 600


def crear_api(token=""):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=MAX_BODY, MAX_FORM_MEMORY_SIZE=128 * 1024, MAX_FORM_PARTS=8)
    registro = logging.getLogger("bdcc.api")

    def error(codigo, mensaje):
        return jsonify(error=mensaje, solicitud=g.solicitud), codigo

    @app.before_request
    def preparar():
        g.inicio = perf_counter()
        g.solicitud = uuid4().hex[:12]
        if token:
            credencial = request.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(credencial, f"Bearer {token}".encode()):
                return error(401, "Se requiere una credencial válida.")

    @app.after_request
    def registrar(respuesta):
        respuesta.headers["X-Request-ID"] = g.solicitud
        respuesta.headers["Cache-Control"] = "no-store"
        registro.info(json.dumps({
            "solicitud": g.solicitud, "metodo": request.method,
            "ruta": request.url_rule.rule if request.url_rule else "desconocida",
            "codigo": respuesta.status_code, "ms": round((perf_counter() - g.inicio) * 1000, 1),
            "accion": getattr(g, "accion", None),
        }))
        return respuesta

    @app.errorhandler(HTTPException)
    def error_http(exc):
        mensajes = {400: "Solicitud inválida.", 404: "Ruta no disponible.",
                    405: "Método no permitido.", 413: "La solicitud excede el tamaño permitido."}
        return error(exc.code, mensajes.get(exc.code, "No se pudo procesar la solicitud."))

    @app.errorhandler(Exception)
    def error_interno(exc):
        registro.error("solicitud=%s tipo=%s", g.solicitud, type(exc).__name__)
        return error(500, "Ocurrió un error en el servicio. Intenta de nuevo.")

    @app.get("/health")
    def health():
        return jsonify(estado="ok", version="1.0", archivo_visual=MODEL.is_file())

    @app.post("/v1/chat")
    def chat():
        imagen = None
        if request.is_json:
            entrada = request.get_json()
        elif request.mimetype == "multipart/form-data":
            try:
                entrada = {"mensaje": request.form.get("mensaje", ""),
                           "estado": json.loads(request.form.get("estado", "{}"))}
            except ValueError:
                return error(400, "El estado debe ser JSON válido.")
            if "imagen" in request.files:
                imagen = request.files["imagen"].stream.read(MAX_BYTES + 1)
        else:
            return error(415, "Envía application/json o multipart/form-data.")
        if not isinstance(entrada, dict):
            return error(400, "La solicitud debe ser un objeto JSON.")
        mensaje = entrada.get("mensaje", "")
        if not isinstance(mensaje, str) or len(mensaje) > MAX_TEXT:
            return error(400, f"El mensaje debe ser texto de hasta {MAX_TEXT} caracteres.")
        if len(imagen or b"") > MAX_BYTES:
            return error(413, "La imagen excede 5 MB.")
        if not mensaje.strip() and imagen is None:
            return error(400, "Escribe un mensaje o adjunta una foto.")
        try:
            estado = estado_valido(entrada.get("estado", {}))
        except ValueError as exc:
            return error(400, str(exc))
        if imagen is not None and not MODEL.is_file():
            return error(503, "El clasificador visual no está disponible.")
        try:
            resultado = responder(mensaje, imagen, estado)
        except ImagenInvalida as exc:
            return error(422, str(exc))
        g.accion = resultado["accion"]
        return jsonify(**resultado, solicitud=g.solicitud)

    return app


if __name__ == "__main__":
    from waitress import serve

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    credencial = os.environ.get("BDCC_API_TOKEN", "")
    serve(crear_api(credencial), host="127.0.0.1", port=8000, threads=4,
          max_request_body_size=MAX_BODY * 2)
