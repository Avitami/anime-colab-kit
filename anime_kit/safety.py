import re

TAGS_BLOQUEADOS_ESTILO = frozenset({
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
})

PALABRAS_BLOQUEADAS_SEGURIDAD = frozenset({
    "nsfw",
    "nude",
    "naked",
    "explicit",
    "gore",
    "blood",
    "loli",
    "shota",
    "underage",
})

_RE_SEPARADOR = re.compile(r"[,;]+")
_RE_TOKENS = re.compile(r"[a-z0-9_]+")


def filtrar_prompt_seguro(texto, filtrar_estilo=False, filtrar_seguridad=False):
    """Aplica solo los filtros activados; si ambos están en False, devuelve el texto intacto."""
    texto_limpio = (texto or "").strip()
    if not texto_limpio or (not filtrar_estilo and not filtrar_seguridad):
        return texto_limpio, []

    limpias = []
    bloqueados = []

    for parte in _RE_SEPARADOR.split(texto_limpio):
        parte = parte.strip()
        if not parte:
            continue
        low = parte.lower()
        bloqueado_estilo = filtrar_estilo and (low in TAGS_BLOQUEADOS_ESTILO)
        bloqueado_seg = False
        if filtrar_seguridad:
            if low in PALABRAS_BLOQUEADAS_SEGURIDAD:
                bloqueado_seg = True
            else:
                tokens = set(_RE_TOKENS.findall(low))
                bloqueado_seg = bool(tokens & PALABRAS_BLOQUEADAS_SEGURIDAD)

        if bloqueado_estilo or bloqueado_seg:
            bloqueados.append(parte)
        else:
            limpias.append(parte)

    return ", ".join(limpias), bloqueados
