import json
import logging
import os
from threading import Thread

import requests
import streamlit as st
from waitress import create_server

from asistente.api import MAX_BODY, MAX_TEXT, crear_api
from asistente.vision import NOMBRES

st.set_page_config(page_title="Asistente BDCC", page_icon="🎮", layout="centered")
logging.basicConfig(level=logging.INFO, format="%(message)s")

ACCIONES = {
    "responder": "Responder consulta", "pedir_juego": "Pedir juego",
    "pedir_imagen": "Pedir fotografía", "clasificar_imagen": "Clasificar equipo",
    "pedir_otra_foto": "Solicitar otra fotografía", "reiniciar": "Reiniciar contexto",
    "reformular": "Pedir reformulación",
}


@st.cache_resource
def api_interna():
    servidor = create_server(crear_api(), host="127.0.0.1", port=0, threads=4,
                             max_request_body_size=MAX_BODY * 2)
    Thread(target=servidor.run, daemon=True, name="bdcc-flask").start()
    return f"http://127.0.0.1:{servidor.effective_port}"


def configurar_api():
    url = os.getenv("BDCC_API_URL", "").strip().rstrip("/")
    token = os.getenv("BDCC_API_TOKEN", "").strip()
    if not url:
        return api_interna(), {}, "API integrada"
    if not token or not url.startswith(("https://", "http://127.0.0.1:")):
        raise ValueError("La API externa requiere HTTPS y una credencial.")
    return url, {"Authorization": f"Bearer {token}"}, "API externa"


def enviar(mensaje, archivo, url, headers):
    estado = st.session_state.contexto
    if archivo:
        response = requests.post(f"{url}/v1/chat", headers=headers, timeout=(4, 25),
                                 data={"mensaje": mensaje, "estado": json.dumps(estado)},
                                 files={"imagen": (archivo.name, archivo.getvalue(), archivo.type)},
                                 allow_redirects=False)
    else:
        response = requests.post(f"{url}/v1/chat", headers=headers, timeout=(4, 25),
                                 json={"mensaje": mensaje, "estado": estado}, allow_redirects=False)
    try:
        datos = response.json()
    except ValueError as error:
        raise ValueError(f"La API devolvió una respuesta inesperada (HTTP {response.status_code}).") from error
    if not response.ok:
        raise ValueError(datos.get("error", "La API no pudo procesar el turno."))
    return datos


def mostrar_turno(turno):
    with st.chat_message("user"):
        st.text(turno["texto"] or "Fotografía adjunta")
    with st.chat_message("assistant"):
        resultado = turno["resultado"]
        st.write(resultado["respuesta"])
        visual = resultado["visual"]
        if visual and visual["aceptada"]:
            st.caption(f"Categoría sugerida · {NOMBRES[visual['clase']]} · Puntuación del modelo {visual['puntuacion']:.1%}")
        with st.expander("Ver decisión del agente"):
            st.write(ACCIONES[resultado["accion"]])
            st.caption(f"Intención · {resultado['intencion']}   |   Canal · {resultado['origen']}"
                       f"   |   Solicitud · {resultado['solicitud']}")
            estado = resultado["estado"]
            st.caption(f"Juego en contexto · {estado['juego'] or 'Por definir'}")
            if visual and not visual["aceptada"]:
                st.caption("El resultado quedó por debajo del criterio de aceptación.")


if "contexto" not in st.session_state:
    st.session_state.contexto = {}
    st.session_state.turnos = []
    st.session_state.form_id = 0

st.caption("BLACK DESERT COMBAT CLUB  /  CHIHUAHUA")
st.title("Asistente de torneos")
st.write("Consulta cómo participar, revisa los juegos del club o identifica equipo de apoyo por fotografía.")
try:
    api, headers, modo = configurar_api()
except (RuntimeError, ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Guía rápida")
    st.write("**Juegos**")
    st.write("Smash Ultimate · Street Fighter 6 · Fatal Fury")
    st.write("**Fotografías**")
    st.write("Cámara, audífonos o laptop. Un objeto por foto, con buena iluminación.")
    st.caption("Usa fotos sin rostros, credenciales ni datos personales.")
    st.divider()
    if st.button("Comprobar conexión"):
        try:
            salud = requests.get(f"{api}/health", headers=headers, timeout=(4, 6), allow_redirects=False)
            if salud.ok and salud.json().get("estado") == "ok":
                archivo = "archivo visual presente" if salud.json().get("archivo_visual") else "archivo visual pendiente"
                st.success(f"{modo} disponible · {archivo}")
            else:
                st.error("La API no respondió como se esperaba.")
        except (requests.RequestException, ValueError):
            st.error("No se pudo conectar con la API.")
    st.caption(modo)
    if st.button("Nueva conversación"):
        st.session_state.contexto = {}
        st.session_state.turnos = []
        st.session_state.form_id += 1
        st.rerun()

if not st.session_state.turnos:
    with st.chat_message("assistant"):
        st.write("¡Hola! Puedes empezar con «Quiero inscribirme» o «Identifica este equipo».")
for turno in st.session_state.turnos:
    mostrar_turno(turno)

with st.form(f"turno_{st.session_state.form_id}"):
    mensaje = st.text_input("Tu consulta", max_chars=MAX_TEXT, placeholder="¿Cómo me inscribo a SF6?")
    with st.expander("Adjuntar fotografía"):
        archivo = st.file_uploader("JPG, PNG o WEBP · hasta 5 MB",
                                   type=["jpg", "jpeg", "png", "webp"])
    enviar_turno = st.form_submit_button("Enviar", type="primary")

if enviar_turno:
    if not mensaje.strip() and archivo is None:
        st.info("Escribe una consulta o adjunta una fotografía.")
    else:
        try:
            with st.spinner("Procesando consulta…"):
                resultado = enviar(mensaje.strip(), archivo, api, headers)
        except requests.RequestException:
            st.error("No se pudo conectar con el servicio. Conservamos tu consulta para que puedas reintentar.")
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.contexto = resultado["estado"]
            st.session_state.turnos = (st.session_state.turnos + [
                {"texto": mensaje.strip(), "resultado": resultado}
            ])[-20:]
            st.session_state.form_id += 1
            st.rerun()
