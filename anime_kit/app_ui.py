from .core import construir_prompt, guardar_log
from .translator import traducir_idea_a_tags_detalle


def on_generar(
    pipe,
    device,
    rutas,
    estilo_base,
    personaje_preset,
    idea_es,
    modo_contenido="sfw",
    usar_marian_cpu=False,
    pose="",
    ropa="",
    fondo="",
    estilo_extra="",
    seed=None,
    steps=28,
    guidance_scale=6.5,
):
    modo = (modo_contenido or "sfw").strip().lower()
    tr = traducir_idea_a_tags_detalle(
        idea_es,
        usar_modelo_cpu=usar_marian_cpu,
        modo_contenido=modo,
    )

    nsfw_tags = tr["tags"] if modo == "nsfw" else ""
    idea_sfw_tags = "" if modo == "nsfw" else tr["tags"]
    fondo_combinado = ", ".join(p for p in [idea_sfw_tags, fondo] if p)

    prompt_pos, prompt_neg = construir_prompt(
        estilo_base,
        personaje_tags=personaje_preset.get("base_tags", ""),
        ropa=ropa,
        pose=pose,
        fondo=fondo_combinado,
        estilo_extra=estilo_extra,
        nsfw_tags=nsfw_tags,
        max_fondo_tags=6,
    )

    if tr["negativos_extra"]:
        neg_partes = [p.strip() for p in f"{prompt_neg}, {tr['negativos_extra']}".split(",") if p.strip()]
        prompt_neg = ", ".join(dict.fromkeys(neg_partes))

    # ... ejecución de pipe(...) y guardado de `imagen` en rutas["salidas"] ...

    payload_log = {
        "modo_contenido": modo,
        "idea_es": idea_es,
        "prompt_pos": prompt_pos,
        "prompt_neg": prompt_neg,
        "seed": seed,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "extra": {
            "traductor_origen": tr["origen"],
            "sin_traducir": tr["sin_traducir"],
            "negativos_extra": tr["negativos_extra"],
            "bloqueados": tr["bloqueados"],
        },
    }
    ruta_log = guardar_log(rutas, payload_log)
    return imagen, ruta_log
