from datetime import datetime
import json
from pathlib import Path
import torch

from .translator import traducir_idea_a_tags_detalle


def iniciar_entorno(base_dir="/content/drive/MyDrive/colab_anime"):
    base = Path(base_dir)
    salidas = base / "salidas"
    logs = base / "logs"
    cache = base / "cache"
    salidas.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return {"base": base, "salidas": salidas, "logs": logs, "cache": cache}


def leer_presets(presets_dir):
    p = Path(presets_dir)
    estilo = json.loads((p / "estilo_base.json").read_text(encoding="utf-8"))
    personajes = json.loads((p / "personajes.json").read_text(encoding="utf-8"))
    return estilo, personajes


def cargar_pipeline_anime(model_id="animagine-xl-3.1", cache_dir=None):
    from diffusers import StableDiffusionXLPipeline

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        cache_dir=str(cache_dir) if cache_dir else None,
        use_safetensors=True,
    )
    if torch.cuda.is_available():
        pipe.to("cuda")
    return pipe


def construir_prompt(
    idea_es,
    personaje_tags="",
    estilo_base=None,
    usar_modelo_cpu=False,
    filtrar_estilo=False,
    filtrar_seguridad=False,
    modo_contenido="sfw",
):
    estilo_base = estilo_base or {}
    detalle = traducir_idea_a_tags_detalle(
        texto_es=idea_es,
        usar_modelo_cpu=usar_modelo_cpu,
        filtrar_estilo=filtrar_estilo,
        filtrar_seguridad=filtrar_seguridad,
        modo_contenido=modo_contenido,
    )

    partes_pos = []
    if estilo_base.get("quality_tags"):
        partes_pos.append(estilo_base["quality_tags"].strip())
    if personaje_tags and personaje_tags.strip():
        partes_pos.append(personaje_tags.strip())
    if detalle["tags"]:
        partes_pos.append(detalle["tags"].strip())

    partes_neg = []
    if estilo_base.get("negative_prompt"):
        partes_neg.append(estilo_base["negative_prompt"].strip())
    if detalle["negativos_extra"]:
        partes_neg.append(detalle["negativos_extra"].strip())

    return {
        "prompt": ", ".join(partes_pos),
        "negative_prompt": ", ".join(partes_neg),
        "traduccion": detalle,
    }


def guardar_log(logs_dir, payload):
    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destino = logs_path / f"gen_{ts}.json"
    destino.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return destino
