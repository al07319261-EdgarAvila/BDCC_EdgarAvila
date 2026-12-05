# Asistente inteligente de Black Desert Combat Club

Asistente en español para consultar juegos, torneos e inscripciones de BDCC en Chihuahua y reconocer fotografías de cámaras, audífonos o laptops. La orientación sobre sede, horarios y tarifas remite a la convocatoria que confirme el staff.

## Ejecutar

Usa Python 3.12 en Linux, WSL o Google Colab. Desde la carpeta que contiene `app.py`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abre `http://localhost:8501`. Streamlit realiza peticiones HTTP a Flask en loopback. Waitress inicia la API dentro del mismo proceso de la interfaz con un puerto libre. El modelo visual de 7.8 MiB ya está en `modelos/`. No requiere clave ni descarga de datos para usarlo.

El notebook `BDCC_Proyecto_Final_Colab.ipynb` prepara el entorno, ejecuta pruebas HTTP, muestra los resultados y permite reconstruir el modelo con Caltech 101. Puede generar las fotos de demostración en `resultados/`. La dirección pública para evaluación se obtiene de Community Cloud.

## Publicar en Streamlit Community Cloud

1. Sube a GitHub los archivos extraídos del ZIP y conserva `.streamlit/config.toml`. El modelo `.tflite` va en `modelos/`. Mantén el repositorio público si el docente necesita acceso abierto al código.
2. En [Streamlit Community Cloud](https://share.streamlit.io/) conecta GitHub y elige **Create app**. Selecciona tu repositorio, la rama `main` o su equivalente y `app.py` como archivo principal. Selecciona **Python 3.12** en configuración avanzada.
3. Abre la URL de `streamlit.app` en una ventana privada. Comprueba la conexión y prueba un mensaje, la continuidad del juego y una foto. La API local integrada funciona sin secretos.

## Cloudflare Tunnel para demostrar Flask externo

En una máquina que pueda permanecer encendida, instala [cloudflared](https://developers.cloudflare.com/tunnel/downloads/). En dos terminales en la carpeta del proyecto:

```bash
# Terminal 1
source .venv/bin/activate
read -rsp "Token privado de la API: " BDCC_API_TOKEN
export BDCC_API_TOKEN
echo
python -m asistente.api
```

```bash
# Terminal 2
cloudflared tunnel --url http://127.0.0.1:8000
```

Usa como token una cadena aleatoria. Puedes generarla mediante `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Guarda la URL temporal mostrada por cloudflared. En una tercera terminal, pega el mismo token con `read -rsp "Token: " BDCC_API_TOKEN` y verifica:

```bash
read -rp "URL https del túnel: " BDCC_TUNNEL_URL
curl -s -o /dev/null -w '%{http_code}\n' "$BDCC_TUNNEL_URL/health"
printf 'Authorization: Bearer %s\n' "$BDCC_API_TOKEN" | curl -fsS -H @- "$BDCC_TUNNEL_URL/health"
```

El primer comando debe devolver HTTP 401 y el segundo, HTTP 200 con JSON. Para probar **Streamlit Cloud → Cloudflare → Flask**, configura estas dos variables en **App settings → Secrets** y verifica que la interfaz muestre **API externa**.

```toml
BDCC_API_URL = "https://URL-DEL-TUNEL.trycloudflare.com"
BDCC_API_TOKEN = "TU_TOKEN_PRIVADO"
```

Conserva capturas de la comprobación en modo externo. El Quick Tunnel dura mientras se ejecuta `cloudflared`. Para dejar disponible la app académica después de grabar, quita ambas entradas de Secrets, reinicia la app si es necesario y comprueba de nuevo el modo **API integrada**. La URL pública que se entrega es la de Streamlit. Si se requiere hospedar Flask como servicio independiente para uso sostenido, conviene un host estable y un túnel administrado con autenticación.

## API REST

| Método y ruta | Entrada | Resultado |
|---|---|---|
| GET `/health` | Credencial Bearer si se configuró | Disponibilidad HTTP, versión y presencia del archivo visual |
| POST `/v1/chat` | JSON `mensaje` y `estado` o multipart con `mensaje`, `estado` como JSON e `imagen` | Respuesta, intención, origen, acción, estado, resultado visual e ID de solicitud |

```bash
curl http://127.0.0.1:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"mensaje":"Quiero inscribirme a SF6","estado":{}}'
```

El siguiente turno debe reenviar el objeto `estado` de la respuesta anterior. Los errores devuelven JSON con `error` y `solicitud`. Cada turno registra duración, ruta, código y acción sin guardar textos ni imágenes. JPG, PNG y WEBP admiten hasta 5 MB y 20 megapíxeles.

## Reproducir métricas y pruebas

```bash
python -m herramientas.entrenar --solo-evaluar
python -m asistente.api
# En otra terminal con la misma instalación:
python -m tests.evaluar_api
```

Para reentrenar, instala `requirements-entrenamiento.txt` y ejecuta `python -m herramientas.entrenar`. Puede reutilizarse el ZIP oficial con `--archivo ruta/caltech-101.zip`. Los datos se verifican con el checksum publicado. El repositorio incluye resultados de ejecución en `evidencia/`. Las fotos de Caltech se obtienen de la fuente durante la evaluación.

## Origen de datos

- El corpus textual de 220 consultas redactadas para el proyecto proviene del Avance 2.
- Li, F.-F., Andreeto, M., Ranzato, M. y Perona, P. (2022). [Caltech 101](https://doi.org/10.22002/D1.20086) (v1.0). CaltechDATA.
- La lista española de palabras vacías se basa en el [corpus stopwords de NLTK](https://github.com/nltk/nltk_data/tree/gh-pages/packages/corpora), procedente de Snowball. Se conserva localmente para reproducir el preprocesamiento sin descargas.
