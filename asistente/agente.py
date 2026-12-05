import re

from .nlp import TOKENIZER, clasificar, normalizar
from .vision import NOMBRES, USOS, inferir

JUEGOS = {
    "Smash Ultimate": ("smash", "ultimate", "smash ultimate", "smash bros ultimate", "ssbu"),
    "Street Fighter 6": ("street fighter", "street fighter 6", "sf6", "sf 6"),
    "Fatal Fury": ("fatal fury", "fatal fury cotw", "cotw", "city of the wolves"),
}
BASE = {
    "saludo": "¡Hola! Soy el asistente de BDCC. Puedes consultar juegos, torneos o cómo participar, y adjuntar una foto de equipo.",
    "club": "Black Desert Combat Club es una comunidad de videojuegos de pelea en Chihuahua.",
    "juegos": "Los juegos de referencia son Smash Ultimate, Street Fighter 6 y Fatal Fury.",
    "actividades": "El club organiza torneos presenciales y retas. Consulta sus redes para conocer la próxima convocatoria.",
    "lugar": "La sede, fecha y horario se confirman en cada convocatoria. Consulta las redes del club o pregunta al staff.",
    "contacto": "Busca Black Desert Combat Club en sus redes y escribe al staff por mensaje directo.",
    "cancelar": "Reinicié la consulta. ¿En qué te ayudo?",
    "despedida": "Gracias por consultar a Black Desert Combat Club. ¡Hasta luego!",
    "fallback": "¿Puedes reformular la consulta? Puedo orientar sobre el club, los torneos, los requisitos para participar y el equipo.",
}
REGLAS = {
    "costo": (r"\b(?:cuanto cuesta|cuanto (?:cobran|se paga)|cuanto vale)\b"
              r"|^(?:y el |el )?(?:costo|precio|tarifa)$"
              r"|\b(?:costos?|precios?|tarifas?)\b.*\b(?:torneo|registro|participar|inscripcion|entrada)\b"),
    "inscripcion": r"\b(?:inscrib\w*|inscripci\w*|registr\w*|anotarme|darme de alta)\b",
    "lugar": r"\b(?:en que sede|donde (?:es|sera|queda|juegan)|ubicacion del torneo)\b",
    "juegos": r"\b(?:que|cuales|lista de) (?:videojuegos|juegos|titulos)(?:\b|$)",
    "actividades": r"\b(?:que tipo de eventos|cada cuanto|cada cuando|frecuencia de)\b",
    "equipo": r"\b(?:identifica|identificar|analiza|analizar|clasifica|reconoce)\b.*\b(?:foto|fotografia|imagen|equipo|dispositivo)\b",
}
CANCELAR = {"cancelar", "reiniciar", "reinicia la conversacion", "empezar de nuevo", "borrar conversacion"}
SIN_DATOS = {"juego": None, "pendiente": None, "espera_imagen": False}


def estado_valido(estado):
    if not isinstance(estado, dict):
        raise ValueError("El estado debe ser un objeto JSON.")
    juego = estado.get("juego")
    pendiente = estado.get("pendiente")
    espera = estado.get("espera_imagen", False)
    if (juego not in (None, *JUEGOS) or pendiente not in (None, "inscripcion", "costo")
            or type(espera) is not bool):
        raise ValueError("El estado de conversación es inválido.")
    return {"juego": juego, "pendiente": pendiente, "espera_imagen": espera}


def detectar_juegos(texto):
    encontrados = []
    consulta = texto
    for nombre, alias in JUEGOS.items():
        patron = r"\b(?:" + "|".join(re.escape(a) for a in sorted(alias, key=len, reverse=True)) + r")\b"
        if re.search(patron, texto):
            encontrados.append(nombre)
            consulta = re.sub(patron, " ", consulta)
    return encontrados, " ".join(consulta.split())


def plan_textual(consulta, juegos, estado):
    if juegos and not consulta:
        return estado["pendiente"] or "juegos", "contexto", None
    for intencion, patron in REGLAS.items():
        if re.search(patron, consulta):
            return intencion, "regla", None
    intencion, margen = clasificar(consulta)
    return intencion, "svm", margen


def responder(mensaje, imagen, estado):
    texto = " ".join(TOKENIZER.tokenize(normalizar(mensaje)))
    estado = estado.copy()
    visual = None
    margen = None
    if texto in CANCELAR:
        intencion, origen, accion = "cancelar", "regla", "reiniciar"
        estado = SIN_DATOS.copy()
        respuesta = BASE[intencion]
    else:
        juegos, consulta = detectar_juegos(texto)
        intencion, origen, margen = plan_textual(consulta, juegos, estado)
        if intencion == "cancelar":
            accion, respuesta, estado = "reiniciar", BASE[intencion], SIN_DATOS.copy()
        elif imagen is not None or intencion == "equipo":
            if imagen is not None:
                intencion, origen = "equipo", "imagen"
                visual = inferir(imagen)
                estado["espera_imagen"] = not visual["aceptada"]
                accion = "clasificar_imagen" if visual["aceptada"] else "pedir_otra_foto"
                if visual["aceptada"]:
                    clase = visual["clase"]
                    respuesta = f"El equipo parece ser de tipo {NOMBRES[clase].lower()}. {USOS[clase]}"
                else:
                    respuesta = "La identificación es incierta. Envía una foto más clara con un solo equipo o consulta al staff."
                respuesta += " La foto no permite verificar el estado ni la compatibilidad del equipo."
            else:
                estado["espera_imagen"] = True
                accion = "pedir_imagen"
                respuesta = "Adjunta una foto de una cámara, audífonos o una laptop."
        elif len(juegos) > 1:
            if intencion in ("inscripcion", "costo"):
                estado["pendiente"] = intencion
            estado["juego"] = None
            accion = "pedir_juego"
            respuesta = "Mencionaste varios juegos. Elige uno para continuar."
        else:
            if juegos:
                estado["juego"] = juegos[0]
            accion = "responder"
            if intencion in ("inscripcion", "costo"):
                juego = estado["juego"]
                estado["pendiente"] = intencion if not juego else None
                if not juego:
                    accion = "pedir_juego"
                    respuesta = "¿Qué juego te interesa? Elige Smash Ultimate, Street Fighter 6 o Fatal Fury."
                elif intencion == "inscripcion":
                    respuesta = f"Para inscribirte a {juego}, revisa la convocatoria y confirma el registro con el staff."
                else:
                    respuesta = f"La tarifa de {juego} se confirma en la convocatoria. Consulta al staff."
            elif intencion == "juegos" and juegos:
                estado["pendiente"] = None
                respuesta = f"{estado['juego']} está incluido en los juegos de referencia del club."
            else:
                accion = "reformular" if intencion == "fallback" else "responder"
                if intencion != "fallback":
                    estado["pendiente"] = None
                respuesta = BASE[intencion]
    return {"respuesta": respuesta, "intencion": intencion, "origen": origen, "accion": accion,
            "margen_svm": margen, "visual": visual, "estado": estado}
