"""Añade al PDF una página con enlaces y capturas reales de despliegue."""
import argparse
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageOps
from pypdf import PdfReader, PdfWriter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def preparar_url(direccion, dominio=None):
    url = urlparse(direccion)
    if url.scheme != "https" or not url.hostname or (dominio and not (
        url.hostname == dominio or url.hostname.endswith("." + dominio)
    )):
        raise ValueError(f"Se requiere una URL HTTPS válida{f' de {dominio}' if dominio else ''}.")
    return direccion


def anexar(original, salida, github, app, video, capturas):
    reader = PdfReader(original)
    if len(reader.pages) not in range(15, 20):
        raise ValueError("Usa el PDF base del proyecto, con espacio para una página adicional.")
    github = preparar_url(github, "github.com")
    app = preparar_url(app, "streamlit.app")
    video = preparar_url(video) if video else ""
    if len(capturas) != 3 or not all(p.is_file() for p in capturas):
        raise ValueError("Se requieren las tres capturas indicadas en el notebook.")
    if original.resolve() == salida.resolve():
        raise ValueError("Selecciona un nombre distinto para el PDF actualizado.")

    from io import BytesIO
    memoria = BytesIO()
    pagina = canvas.Canvas(memoria, pagesize=(612, 792))
    pagina.setFillColor("#231F1A")
    pagina.rect(0, 735, 612, 57, fill=1, stroke=0)
    pagina.setFillColor("#FFFFFF")
    pagina.setFont("Helvetica-Bold", 18)
    pagina.drawString(43, 757, "Anexo de despliegue")
    pagina.setFont("Helvetica", 10)
    y = 715
    for etiqueta, url in (("Repositorio GitHub", github), ("Aplicación Streamlit", app), ("Video de demostración", video)):
        if url:
            pagina.setFillColor("#834616")
            pagina.drawString(43, y, etiqueta)
            pagina.setFillColor("#252525")
            corta = url if len(url) <= 77 else url[:74] + "..."
            pagina.drawString(170, y, corta)
            pagina.linkURL(url, (42, y - 3, 560, y + 12), relative=0)
            y -= 18
    etiquetas = ["1. Repositorio e inventario de archivos",
                 "2. Aplicación pública en Streamlit",
                 "3. Evidencia de Flask mediante Cloudflare Tunnel"]
    y = 637
    for etiqueta, captura in zip(etiquetas, capturas):
        pagina.setFillColor("#252525")
        pagina.setFont("Helvetica-Bold", 10)
        pagina.drawString(43, y, etiqueta)
        with Image.open(captura) as foto:
            imagen = ImageOps.exif_transpose(foto).convert("RGB")
            imagen.thumbnail((1550, 580))
            pagina.setStrokeColor("#D5CCBE")
            pagina.rect(43, y - 167, 526, 155, fill=0)
            pagina.drawImage(ImageReader(imagen), 44, y - 166, width=524, height=153,
                             preserveAspectRatio=True, anchor="c")
        y -= 184
    pagina.setFillColor("#644D3A")
    pagina.setFont("Helvetica", 9)
    pagina.drawString(43, 32, "Proyecto final · Asistente BDCC")
    pagina.drawRightString(569, 32, str(len(reader.pages) + 1))
    pagina.save()
    memoria.seek(0)
    writer = PdfWriter()
    writer.append(reader)
    writer.append(PdfReader(memoria))
    with salida.open("wb") as archivo:
        writer.write(archivo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--github", required=True)
    parser.add_argument("--app", required=True)
    parser.add_argument("--video", default="")
    parser.add_argument("--capturas", nargs=3, type=Path, required=True)
    opciones = parser.parse_args()
    anexar(opciones.original, opciones.salida, opciones.github, opciones.app,
           opciones.video, opciones.capturas)
