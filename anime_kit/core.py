import json
import os
import shutil
import torch
from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler


def iniciar_entorno(base_dir="/content/drive/MyDrive/colab_anime"):
    rutas = {
        "base": base_dir,
        "salidas": os.path.join(base_dir, "salidas"),
        "loras": os.path.join(base_dir, "loras"),
        "logs": os.path.join(base_dir, "logs"),
    }
    for ruta in rutas.values():
        os.makedirs(ruta, exist_ok=True)
    return rutas


def cargar_estilo_base(ruta_json="presets/estilo_base.json"):
    fallback = {
        "calidad_base": "masterpiece, best quality, absurdres",
        "estilo_global": "anime style, soft cel shading, thin clean lineart, pastel blue and white palette, warm sunlight, soft bloom",
        "negative_prompt": "lowres, bad anatomy, bad hands, extra fingers, missing fingers, watermark, text, signature, blurry, 3d, thick black outlines, cropped",
        "defaults": {
            "encuadre": "upper body",
            "width": 768,
            "height": 1024,
            "steps": 22,
            "guidance_scale": 6.5,
            "lora_archivo": "estilo_base.safetensors",
            "lora_escala": 0.75,
        },
    }
    if not os.path.exists(ruta_json):
        return fallback
    with open(ruta_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    defaults = {**fallback["defaults"], **data.get("defaults", {})}
    return {**fallback, **data, "defaults": defaults}


def cargar_presets_personajes(ruta_json="presets/personajes.json"):
    if not os.path.exists(ruta_json):
        return {
            "libre": {
                "nombre": "Libre / Personalizado",
                "juego": "custom",
                "nivel": "nivel_1",
                "base_tags": "",
                "outfits": {"default": ""},
            }
        }
    with open(ruta_json, "r", encoding="utf-8") as f:
        return json.load(f)


def cargar_pipeline_anime(model_id="cagliostrolab/animagine-xl-3.1", bajo_vram=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    if device == "cuda":
        pipe.enable_attention_slicing()
        if bajo_vram:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    else:
        pipe.to("cpu")
    return pipe, device


def gestionar_lora(
    pipe,
    rutas,
    accion="cargar",
    nombre_archivo="estilo_base.safetensors",
    ruta_origen=None,
    escala=0.75,
):
    destino = os.path.join(rutas["loras"], nombre_archivo)

    if accion == "guardar":
        if not ruta_origen or not os.path.exists(ruta_origen):
            raise FileNotFoundError(f"No existe ruta_origen: {ruta_origen}")
        if os.path.isdir(ruta_origen):
            if os.path.exists(destino):
                shutil.rmtree(destino)
            shutil.copytree(ruta_origen, destino)
        else:
            shutil.copy2(ruta_origen, destino)
        return destino

    if accion == "cargar":
        if not os.path.exists(destino):
            raise FileNotFoundError(f"No se encontró el LoRA en: {destino}")
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass
        pipe.load_lora_weights(destino)
        pipe.fuse_lora(lora_scale=escala)
        return destino

    if accion == "limpiar":
        try:
            pipe.unfuse_lora()
        except Exception:
            pass
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass
        return None

    raise ValueError("accion debe ser 'guardar', 'cargar' o 'limpiar'.")


def construir_prompt(
    estilo_cfg,
    personaje_tags="",
    encuadre="upper body",
    ropa="",
    pose="",
    fondo="",
    estilo_extra="",
):
    partes = [
        estilo_cfg.get("calidad_base", ""),
        encuadre,
        personaje_tags,
        ropa,
        pose,
        fondo,
        estilo_cfg.get("estilo_global", ""),
        estilo_extra,
    ]
    prompt = ", ".join(p.strip() for p in partes if p and p.strip())
    negativo = estilo_cfg.get("negative_prompt", "")
    return prompt, negativo


def registrar_metadata(rutas, nombre_archivo, datos):
    ruta_json = os.path.join(rutas["logs"], f"{nombre_archivo}.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    return ruta_json


def generar_imagen(
    pipe,
    device,
    rutas,
    prompt,
    negative_prompt,
    nombre_archivo="salida_01",
    seed=42,
    width=768,
    height=1024,
    steps=22,
    guidance_scale=6.5,
    meta_extra=None,
):
    gen_device = "cuda" if device == "cuda" else "cpu"
    generator = torch.Generator(gen_device).manual_seed(int(seed))

    imagen = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=int(width),
        height=int(height),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
    ).images[0]

    ruta_img = os.path.join(rutas["salidas"], f"{nombre_archivo}.png")
    imagen.save(ruta_img)

    payload = {
        "archivo": f"{nombre_archivo}.png",
        "seed": int(seed),
        "width": int(width),
        "height": int(height),
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "prompt": prompt,
        "negative_prompt": negative_prompt,
    }
    if meta_extra:
        payload.update(meta_extra)

    registrar_metadata(rutas, nombre_archivo, payload)
    return imagen, ruta_img

import re

_TRADUCTOR_CPU = None
_TOKENIZER_CPU = None

DICCIONARIO_ANIME_ES = {
    "plano general": "full body",
    "cuerpo completo": "full body",
    "plano medio": "upper body",
    "primer plano": "close-up, portrait",
    "atardecer": "sunset, golden hour, warm lighting",
    "amanecer": "sunrise, morning light, soft rays",
    "noche": "night, moonlight, stars",
    "lluvia": "rain, wet, reflections",
    "playa": "beach, ocean waves, sand",
    "ciudad": "cityscape, street, depth of field",
    "bosque": "forest, sunlight through trees",
    "cafeteria": "cafe, cozy interior, warm lights",
    "sonrisa": "smile, gentle smile",
    "sonrisa suave": "gentle smile, slight blush",
    "mirando a camara": "looking at viewer",
    "mirando a cámara": "looking at viewer",
    "sentada": "sitting",
    "de pie": "standing",
    "uniforme escolar": "school uniform, blazer, pleated skirt",
    "vestido": "dress",
    "traje de bano": "swimsuit",
    "traje de baño": "swimsuit",
}

TAGS_BLOQUEADOS_ESTILO = {
    "3d",
    "3d render",
    "photorealistic",
    "photo",
    "realistic",
    "hyperrealistic",
    "cgi",
    "unreal engine",
    "watermark",
    "text",
}

PALABRAS_BLOQUEADAS_SEGURIDAD = {
}


def _normalizar_texto(texto):
    texto = (texto or "").strip().lower()
    return re.sub(r"\s+", " ", texto)


def _cargar_traductor_cpu(model_id="Helsinki-NLP/opus-mt-es-en"):
    global _TRADUCTOR_CPU, _TOKENIZER_CPU
    if _TRADUCTOR_CPU is not None and _TOKENIZER_CPU is not None:
        return _TOKENIZER_CPU, _TRADUCTOR_CPU
    try:
        from transformers import MarianMTModel, MarianTokenizer

        tokenizer = MarianTokenizer.from_pretrained(model_id)
        model = MarianMTModel.from_pretrained(model_id)
        model.to("cpu")
        model.eval()
        _TOKENIZER_CPU = tokenizer
        _TRADUCTOR_CPU = model
        return _TOKENIZER_CPU, _TRADUCTOR_CPU
    except Exception:
        return None, None


def filtrar_prompt_seguro(texto):
    """Limpia términos bloqueados y devuelve (texto_limpio, bloqueados_encontrados)."""
    partes = [p.strip() for p in re.split(r"[,;]+", texto or "") if p.strip()]
    limpias = []
    bloqueados = []

    for parte in partes:
        low = parte.lower()
        tokens = set(re.findall(r"[a-z0-9_]+", low))
        if (
            low in TAGS_BLOQUEADOS_ESTILO
            or low in PALABRAS_BLOQUEADAS_SEGURIDAD
            or (tokens & PALABRAS_BLOQUEADAS_SEGURIDAD)
        ):
            bloqueados.append(parte)
            continue
        limpias.append(parte)

    return ", ".join(limpias), bloqueados


def traducir_idea_a_tags(texto_es, usar_modelo_cpu=False, max_tags=14):
    """Convierte una idea en español a tags en inglés en CPU sin usar VRAM."""
    limpio = _normalizar_texto(texto_es)
    if not limpio:
        return "", "vacio", []

    tags_detectados = []
    restante = limpio

    for es_key, en_tags in DICCIONARIO_ANIME_ES.items():
        if es_key in restante:
            tags_detectados.extend(t.strip() for t in en_tags.split(","))
            restante = restante.replace(es_key, " ")

    restante = re.sub(r"\s+", " ", restante).strip(" ,.")

    modo = "diccionario"
    if restante and usar_modelo_cpu:
        tokenizer, model = _cargar_traductor_cpu()
        if tokenizer is not None and model is not None:
            try:
                with torch.no_grad():
                    tokens = tokenizer([restante], return_tensors="pt", padding=True, truncation=True)
                    trad = model.generate(**tokens, max_new_tokens=64)
                    texto_en = tokenizer.decode(trad[0], skip_special_tokens=True)
                modo = "marian_cpu+diccionario"
                for parte in re.split(r"[,;/]+", texto_en):
                    tag = re.sub(r"^(a|an|the)\s+", "", parte.strip().lower())
                    if tag:
                        tags_detectados.append(tag)
            except Exception:
                modo = "diccionario_fallback"

    if not tags_detectados and restante:
        tags_detectados.append(restante)

    vistos = set()
    candidatos = []
    for tag in tags_detectados:
        t = re.sub(r"\s+", " ", tag).strip().lower()
        if not t or t in vistos:
            continue
        vistos.add(t)
        candidatos.append(t)
        if len(candidatos) >= max_tags:
            break

    tags_filtrados, bloqueados = filtrar_prompt_seguro(", ".join(candidatos))
    return tags_filtrados, modo, bloqueados

