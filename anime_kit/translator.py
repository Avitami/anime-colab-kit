from functools import lru_cache
import re
import torch

from .safety import filtrar_prompt_seguro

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

_RE_ESPACIOS = re.compile(r"\s+")
_RE_PARTES_EN = re.compile(r"[,;/]+")
_CLAVES_ORDENADAS = sorted(DICCIONARIO_ANIME_ES.keys(), key=len, reverse=True)
_PATRON_DICCIONARIO = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(k) for k in _CLAVES_ORDENADAS) + r")(?!\w)"
)


def _normalizar_texto(texto):
    return _RE_ESPACIOS.sub(" ", (texto or "").strip().lower())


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


@lru_cache(maxsize=256)
def _traducir_marian_cached(texto_en_input, model_id="Helsinki-NLP/opus-mt-es-en"):
    tokenizer, model = _cargar_traductor_cpu(model_id=model_id)
    if tokenizer is None or model is None:
        return None
    with torch.inference_mode():
        tokens = tokenizer([texto_en_input], return_tensors="pt", padding=True, truncation=True)
        trad = model.generate(**tokens, max_new_tokens=96)
        return tokenizer.decode(trad[0], skip_special_tokens=True)


def traducir_idea_a_tags(
    texto_es,
    usar_modelo_cpu=False,
    max_tags=32,
    filtrar_estilo=False,
    filtrar_seguridad=False,
):
    """Convierte una idea en español a tags en inglés en CPU respetando los interruptores."""
    limpio = _normalizar_texto(texto_es)
    if not limpio:
        return "", "vacio", []

    tags_detectados = []

    def _reemplazar_match(match):
        clave = match.group(0)
        en_tags = DICCIONARIO_ANIME_ES[clave]
        tags_detectados.extend(t.strip() for t in en_tags.split(",") if t.strip())
        return " "

    restante = _PATRON_DICCIONARIO.sub(_reemplazar_match, limpio)
    restante = _RE_ESPACIOS.sub(" ", restante).strip(" ,.")

    modo = "diccionario"
    if restante and usar_modelo_cpu:
        try:
            texto_en = _traducir_marian_cached(restante)
            if texto_en:
                modo = "marian_cpu+diccionario"
                for parte in _RE_PARTES_EN.split(texto_en):
                    tag = _RE_ESPACIOS.sub(" ", parte.strip().lower())
                    if tag:
                        tags_detectados.append(tag)
            else:
                modo = "diccionario_fallback"
        except Exception:
            modo = "diccionario_fallback"

    if not tags_detectados and restante:
        tags_detectados.append(restante)

    vistos = set()
    candidatos = []
    for tag in tags_detectados:
        t = _RE_ESPACIOS.sub(" ", tag).strip().lower()
        if not t or t in vistos:
            continue
        vistos.add(t)
        candidatos.append(t)
        if len(candidatos) >= max_tags:
            break

    tags_finales, bloqueados = filtrar_prompt_seguro(
        ", ".join(candidatos),
        filtrar_estilo=filtrar_estilo,
        filtrar_seguridad=filtrar_seguridad,
    )
    return tags_finales, modo, bloqueados
