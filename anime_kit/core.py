import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from diffusers import StableDiffusionXLPipeline

try:
    from .safety import filtrar_prompt_seguro
except ImportError:
    def filtrar_prompt_seguro(texto: str) -> tuple[str, list[str]]:
        return texto, []


def _limpiar_tags(texto: str) -> list[str]:
    """Separa por comas, recorta espacios y deduplica manteniendo el orden."""
    if not texto:
        return []
    vistos = set()
    resultado = []
    for t in texto.split(","):
        tag = t.strip()
        if not tag:
            continue
        clave = tag.lower()
        if clave not in vistos:
            vistos.add(clave)
            resultado.append(tag)
    return resultado


def iniciar_entorno(base_dir: str = "/content/drive/MyDrive/colab_anime") -> dict[str, str]:
    """Crea la estructura de carpetas en Drive y devuelve sus rutas."""
    base = Path(base_dir)
    rutas = {
        "base": str(base),
        "salidas": str(base / "salidas"),
        "logs": str(base / "logs"),
        "cache": str(base / "cache"),
    }
    for ruta in rutas.values():
        os.makedirs(ruta, exist_ok=True)
    return rutas


def _ruta_preset(nombre_archivo: str) -> Path:
    return Path(__file__).resolve().parent / "presets" / nombre_archivo


def cargar_estilo_base(ruta: Optional[str] = None) -> dict:
    archivo = Path(ruta) if ruta else _ruta_preset("estilo_base.json")
    with open(archivo, "r", encoding="utf-8") as f:
        return json.load(f)


def cargar_presets_personajes(ruta: Optional[str] = None) -> dict:
    archivo = Path(ruta) if ruta else _ruta_preset("personajes.json")
    with open(archivo, "r", encoding="utf-8") as f:
        return json.load(f)


def construir_prompt(
    estilo_base: dict,
    personaje_tags: str = "",
    ropa: str = "",
    pose: str = "",
    fondo: str = "",
    estilo_extra: str = "",
    nsfw_tags: str = "",
    max_fondo_tags: int = 6,
) -> tuple[str, str]:
    """Arma (prompt_positivo, negative_prompt) priorizando personaje, NSFW y pose."""
    calidad_pos = estilo_base.get("quality_tags", "")
    negativo = estilo_base.get("negative_prompt", "")

    tags_fondo = _limpiar_tags(fondo)
    if max_fondo_tags and max_fondo_tags > 0:
        tags_fondo = tags_fondo[:max_fondo_tags]
    fondo_limpio = ", ".join(tags_fondo)

    bloques = [
        calidad_pos,
        personaje_tags,
        nsfw_tags,
        pose,
        ropa,
        fondo_limpio,
        estilo_extra,
    ]

    todos = []
    vistos = set()
    for bloque in bloques:
        for tag in _limpiar_tags(bloque):
            clave = tag.lower()
            if clave not in vistos:
                vistos.add(clave)
                todos.append(tag)

    prompt_positivo = ", ".join(todos)
    try:
        prompt_positivo, _ = filtrar_prompt_seguro(prompt_positivo)
    except Exception:
        pass
    return prompt_positivo, negativo


def cargar_pipeline_anime(
    modelo_id: str = "cagliostrolab/animagine-xl-3.1",
    bajo_vram: bool = True,
):
    """Carga Animagine XL 3.1 en GPU (o CPU como respaldo)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionXLPipeline.from_pretrained(
        modelo_id,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    if device == "cuda":
        if bajo_vram:
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_tiling()
        else:
            pipe = pipe.to(device)
    else:
        pipe = pipe.to(device)

    return pipe, device


def guardar_log(rutas: dict[str, str], payload: dict) -> str:
    """Guarda un JSON con los parámetros de generación en rutas['logs']."""
    os.makedirs(rutas["logs"], exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ruta_log = os.path.join(rutas["logs"], f"gen_{ts}.json")
    with open(ruta_log, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return ruta_log
