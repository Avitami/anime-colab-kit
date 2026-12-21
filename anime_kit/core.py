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
