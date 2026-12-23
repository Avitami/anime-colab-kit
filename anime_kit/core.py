from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import torch
from diffusers import StableDiffusionXLPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_DIR = REPO_ROOT / "presets"
MODEL_ID = "animagine-xl-3.1"
HF_MODEL_ID = "cagliostrolab/animagine-xl-3.1"


def iniciar_entorno(base_drive="/content/drive/MyDrive/colab_anime"):
    base = Path(base_drive)
    rutas = {
        "base": base,
        "salidas": base / "salidas",
        "logs": base / "logs",
        "loras": base / "loras",
    }
    for ruta in rutas.values():
        ruta.mkdir(parents=True, exist_ok=True)
    return rutas


@lru_cache(maxsize=8)
def _cargar_json_cached(ruta_str):
    with open(ruta_str, "r", encoding="utf-8") as f:
        return json.load(f)


def cargar_estilo_base():
    return _cargar_json_cached(str(PRESETS_DIR / "estilo_base.json"))


def cargar_presets_personajes():
    return _cargar_json_cached(str(PRESETS_DIR / "personajes.json"))


def cargar_pipeline_anime(bajo_vram=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionXLPipeline.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    if hasattr(pipe, "vae"):
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    if bajo_vram and device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    pipe._lora_activa = ("Ninguno", 0.0)
    return pipe, device


def gestionar_lora(pipe, rutas, nombre_archivo=None, escala=0.8):
    nombre = nombre_archivo or "Ninguno"
    escala_f = float(escala)
    estado_actual = getattr(pipe, "_lora_activa", None)

    if nombre == "Ninguno":
        if estado_actual != ("Ninguno", 0.0):
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
            pipe._lora_activa = ("Ninguno", 0.0)
        return "Sin LoRA"

    if estado_actual == (nombre, escala_f):
        return f"{nombre} (escala={escala_f}, cache)"

    lora_path = Path(rutas["loras"]) / nombre
    if not lora_path.exists():
        return f"LoRA no encontrado: {nombre}"

    try:
        pipe.unload_lora_weights()
    except Exception:
        pass
    pipe.load_lora_weights(str(lora_path))
    pipe.fuse_lora(lora_scale=escala_f)
    pipe._lora_activa = (nombre, escala_f)
    return f"{nombre} (escala={escala_f})"


def construir_prompt(estilo, personaje_tags="", encuadre="", ropa="", pose="", fondo="", estilo_extra=""):
    defaults = estilo.get("defaults", {})
    partes = [
        estilo.get("quality_prefix", ""),
        personaje_tags,
        encuadre or defaults.get("encuadre", ""),
        ropa,
        pose,
        fondo,
        estilo_extra,
    ]
    prompt = ", ".join(p.strip() for p in partes if p and p.strip())
    neg = estilo.get("negative_prompt", "")
    return prompt, neg


def registrar_metadata(rutas, nombre_base, datos):
    log_path = Path(rutas["logs"]) / f"{nombre_base}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    return str(log_path)


def generar_imagen(
    pipe,
    device,
    rutas,
    prompt,
    negative_prompt,
    nombre_base,
    seed=42,
    steps=26,
    cfg=6.5,
    width=832,
    height=1216,
    meta_extra=None,
):
    seed_int = int(seed)
    gen_device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed_int)

    with torch.inference_mode():
        resultado = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=int(steps),
            guidance_scale=float(cfg),
            width=int(width),
            height=int(height),
            generator=generator,
        )
    imagen = resultado.images[0]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_stamp = f"{nombre_base}_s{seed_int}_{timestamp}"
    nombre_archivo = f"{base_stamp}.png"
    salida_path = Path(rutas["salidas"]) / nombre_archivo
    imagen.save(salida_path, optimize=True)

    metadata = {
        "modelo": MODEL_ID,
        "archivo": nombre_archivo,
        "seed": seed_int,
        "steps": int(steps),
        "cfg": float(cfg),
        "width": int(width),
        "height": int(height),
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "timestamp": timestamp,
    }
    if meta_extra:
        metadata["extra"] = meta_extra

    registrar_metadata(rutas, base_stamp, metadata)
    return imagen, str(salida_path)
