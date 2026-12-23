from pathlib import Path
import random
import gradio as gr

from .core import (
    cargar_estilo_base,
    cargar_presets_personajes,
    construir_prompt,
    generar_imagen,
    gestionar_lora,
)
from .safety import filtrar_prompt_seguro
from .translator import traducir_idea_a_tags

FORMATOS_SDXL = {
    "Retrato 2:3 (832x1216)": (832, 1216),
    "Cuadrado 1:1 (1024x1024)": (1024, 1024),
    "Apaisado 3:2 (1216x832)": (1216, 832),
    "Vertical largo (768x1344)": (768, 1344),
}
EXTENSIONES_LORA = frozenset({".safetensors", ".pt", ".bin"})


def _listar_loras(rutas):
    lora_dir = Path(rutas["loras"])
    if not lora_dir.exists():
        return ["Ninguno"]
    archivos = sorted(
        p.name for p in lora_dir.iterdir() if p.is_file() and p.suffix in EXTENSIONES_LORA
    )
    return ["Ninguno"] + archivos


def _a_multiplo_64(valor):
    return max(512, int(round(float(valor) / 64.0) * 64))


def lanzar_interfaz(pipe, device, rutas, share=True):
    estilo = cargar_estilo_base()
    personajes = cargar_presets_personajes()
    char_ids = list(personajes.keys())
    primer_char = char_ids[0] if char_ids else ""
    outfits_iniciales = list(personajes[primer_char].get("outfits", {}).keys()) if primer_char else ["default"]
    defaults = estilo.get("defaults", {})

    with gr.Blocks(title="Anime Colab Studio") as demo:
        gr.Markdown("## Anime Colab Studio — `animagine-xl-3.1`")

        with gr.Row():
            with gr.Column(scale=1):
                char_id = gr.Dropdown(choices=char_ids, value=primer_char, label="Personaje")
                outfit_key = gr.Dropdown(choices=outfits_iniciales, value=outfits_iniciales[0], label="Variante")
                lora_file = gr.Dropdown(choices=_listar_loras(rutas), value="Ninguno", label="LoRA")
                lora_scale = gr.Slider(0.0, 1.2, value=0.8, step=0.05, label="Escala LoRA")

                personaje_tags = gr.Textbox(
                    value=personajes[primer_char].get("base_tags", "") if primer_char else "",
                    label="Tags base del personaje",
                )
                encuadre = gr.Textbox(value=defaults.get("encuadre", "upper body"), label="Encuadre")
                ropa = gr.Textbox(
                    value=personajes[primer_char].get("outfits", {}).get(outfits_iniciales[0], "") if primer_char else "",
                    label="Ropa / variante",
                )
                pose = gr.Textbox(value="gentle smile, looking at viewer", label="Pose")
                fondo = gr.Textbox(value="soft daylight, clean background", label="Fondo")
                estilo_extra = gr.Textbox(value="", label="Tags extra")

                with gr.Accordion("Traductor rápido (ES -> tags, sin VRAM)", open=True):
                    idea_es = gr.Textbox(
                        label="Idea en español",
                        placeholder="Ej: en una playa al atardecer con sonrisa suave",
                    )
                    with gr.Row():
                        destino_traduccion = gr.Dropdown(
                            choices=["fondo", "pose", "estilo_extra"],
                            value="fondo",
                            label="Destino",
                        )
                        usar_marian_cpu = gr.Checkbox(label="Usar MarianMT CPU", value=False)
                        btn_traducir = gr.Button("Traducir")
                    estado_traduccion = gr.Textbox(label="Estado traducción", interactive=False)

                with gr.Accordion("Parámetros y filtros", open=False):
                    filtrar_estilo = gr.Checkbox(label="Activar filtro de estilo (3D/realista)", value=False)
                    filtrar_seguridad = gr.Checkbox(label="Activar filtro léxico de seguridad", value=False)
                    seed = gr.Number(value=42, precision=0, label="Seed")
                    seed_aleatoria = gr.Checkbox(label="Seed aleatoria en cada clic", value=True)
                    steps = gr.Slider(15, 40, value=int(defaults.get("steps", 26)), step=1, label="Steps")
                    cfg = gr.Slider(3.0, 12.0, value=float(defaults.get("cfg", 6.5)), step=0.5, label="CFG")

                    formato = gr.Dropdown(
                        choices=list(FORMATOS_SDXL.keys()) + ["Personalizado"],
                        value="Retrato 2:3 (832x1216)",
                        label="Formato rápido",
                    )
                    with gr.Row():
                        width = gr.Slider(512, 1344, value=int(defaults.get("width", 832)), step=64, label="Ancho (px)")
                        height = gr.Slider(512, 1344, value=int(defaults.get("height", 1216)), step=64, label="Alto (px)")
                    ajustar_multiplo = gr.Checkbox(label="Redondear dimensiones a múltiplo de 64", value=True)

                with gr.Row():
                    btn_generar = gr.Button("Generar", variant="primary", scale=3)
                    btn_limpiar = gr.Button("Limpiar", scale=1)

            with gr.Column(scale=1):
                salida_img = gr.Image(label="Resultado", type="pil")
                estado_gen = gr.Textbox(label="Estado / ruta en Drive", interactive=False)

        def on_char_change(selected_char):
            ficha = personajes.get(selected_char, {})
            outfits = list(ficha.get("outfits", {}).keys()) or ["default"]
            primera = outfits[0]
            ropa_txt = ficha.get("outfits", {}).get(primera, "")
            return (
                gr.update(choices=outfits, value=primera),
                ficha.get("base_tags", ""),
                ropa_txt,
            )

        def on_outfit_change(selected_char, selected_outfit):
            ficha = personajes.get(selected_char, {})
            return ficha.get("outfits", {}).get(selected_outfit, "")

        def on_formato_change(formato_sel, w_act, h_act):
            if formato_sel in FORMATOS_SDXL:
                return FORMATOS_SDXL[formato_sel]
            return w_act, h_act

        def on_traducir(texto_es, destino, usar_cpu, f_estilo, f_seg, pose_act, fondo_act, extra_act):
            tags_en, modo, bloqueados = traducir_idea_a_tags(
                texto_es,
                usar_modelo_cpu=bool(usar_cpu),
                filtrar_estilo=bool(f_estilo),
                filtrar_seguridad=bool(f_seg),
            )
            aviso = f" | bloqueado: {', '.join(bloqueados)}" if bloqueados else ""
            if not tags_en:
                return pose_act, fondo_act, extra_act, f"Sin tags útiles{aviso}"

            if destino == "pose":
                nueva = f"{pose_act}, {tags_en}".strip(", ") if pose_act else tags_en
                return nueva, fondo_act, extra_act, f"[{modo}] -> pose: {tags_en}{aviso}"
            if destino == "estilo_extra":
                nueva = f"{extra_act}, {tags_en}".strip(", ") if extra_act else tags_en
                return pose_act, fondo_act, nueva, f"[{modo}] -> estilo_extra: {tags_en}{aviso}"

            nueva = f"{fondo_act}, {tags_en}".strip(", ") if fondo_act else tags_en
            return pose_act, nueva, extra_act, f"[{modo}] -> fondo: {tags_en}{aviso}"

        def on_limpiar():
            return "", "", "", "", "Campos limpiados."

        def on_generar(
            char_val,
            outfit_val,
            lora_val,
            lora_escala,
            p_tags,
            enc_val,
            ropa_val,
            pose_val,
            fondo_val,
            extra_val,
            idea_val,
            estado_trad_val,
            f_estilo,
            f_seg,
            seed_val,
            seed_rand,
            steps_val,
            cfg_val,
            formato_val,
            w_val,
            h_val,
            ajustar_mult,
        ):
            w_final = _a_multiplo_64(w_val) if ajustar_mult else int(w_val)
            h_final = _a_multiplo_64(h_val) if ajustar_mult else int(h_val)

            lora_info = gestionar_lora(pipe, rutas, lora_val, lora_escala)
            prompt_raw, neg = construir_prompt(
                estilo,
                personaje_tags=p_tags,
                encuadre=enc_val,
                ropa=ropa_val,
                pose=pose_val,
                fondo=fondo_val,
                estilo_extra=extra_val,
            )
            prompt_final, bloqueados = filtrar_prompt_seguro(
                prompt_raw,
                filtrar_estilo=bool(f_estilo),
                filtrar_seguridad=bool(f_seg),
            )
            seed_usada = random.randint(1, 2_147_483_647) if seed_rand else int(seed_val)
            nombre_base = f"{char_val}_{outfit_val}"

            imagen, ruta_png = generar_imagen(
                pipe=pipe,
                device=device,
                rutas=rutas,
                prompt=prompt_final,
                negative_prompt=neg,
                nombre_base=nombre_base,
                seed=seed_usada,
                steps=steps_val,
                cfg=cfg_val,
                width=w_final,
                height=h_final,
                meta_extra={
                    "personaje": char_val,
                    "variante": outfit_val,
                    "lora": lora_info,
                    "idea_es": idea_val,
                    "traduccion": estado_trad_val,
                    "filtros": {"estilo": bool(f_estilo), "seguridad": bool(f_seg)},
                    "bloqueados": bloqueados,
                    "dimensiones": {
                        "formato": formato_val,
                        "ancho": w_final,
                        "alto": h_final,
                        "ajustado_multiplo_64": bool(ajustar_mult),
                    },
                },
            )
            aviso = f" | bloqueados: {', '.join(bloqueados)}" if bloqueados else ""
            return imagen, seed_usada, f"OK ({lora_info}, {w_final}x{h_final}) -> {ruta_png}{aviso}"

        char_id.change(on_char_change, inputs=[char_id], outputs=[outfit_key, personaje_tags, ropa])
        outfit_key.change(on_outfit_change, inputs=[char_id, outfit_key], outputs=[ropa])
        formato.change(on_formato_change, inputs=[formato, width, height], outputs=[width, height])
        btn_traducir.click(
            on_traducir,
            inputs=[idea_es, destino_traduccion, usar_marian_cpu, filtrar_estilo, filtrar_seguridad, pose, fondo, estilo_extra],
            outputs=[pose, fondo, estilo_extra, estado_traduccion],
        )
        btn_generar.click(
            on_generar,
            inputs=[
                char_id, outfit_key, lora_file, lora_scale, personaje_tags,
                encuadre, ropa, pose, fondo, estilo_extra,
                idea_es, estado_traduccion, filtrar_estilo, filtrar_seguridad,
                seed, seed_aleatoria, steps, cfg,
                formato, width, height, ajustar_multiplo,
            ],
            outputs=[salida_img, seed, estado_gen],
        )
        btn_limpiar.click(
            on_limpiar,
            inputs=None,
            outputs=[idea_es, pose, fondo, estilo_extra, estado_traduccion],
        )

    demo.launch(share=share, debug=False)
