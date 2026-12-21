import gradio as gr
from .core import (
    cargar_estilo_base,
    cargar_presets_personajes,
    construir_prompt,
    generar_imagen,
    gestionar_lora,
)


def lanzar_interfaz(pipe, device, rutas, share=True):
    estilo_cfg = cargar_estilo_base()
    defaults = estilo_cfg["defaults"]
    personajes = cargar_presets_personajes()
    ids_personajes = list(personajes.keys())

    def outfits_de(char_id):
        outfits = personajes.get(char_id, {}).get("outfits", {"default": ""})
        claves = list(outfits.keys()) or ["default"]
        return gr.Dropdown(choices=claves, value=claves[0])

    def tags_de(char_id):
        return personajes.get(char_id, {}).get("base_tags", "")

    def ropa_de(char_id, outfit_key):
        outfits = personajes.get(char_id, {}).get("outfits", {})
        return outfits.get(outfit_key, "")

    def cambiar_personaje(char_id):
        dd = outfits_de(char_id)
        primer_outfit = dd.value
        return (
            dd,
            tags_de(char_id),
            ropa_de(char_id, primer_outfit),
            f"{char_id}_01",
        )

    def ui_generar(
        char_id,
        outfit_key,
        personaje_tags,
        encuadre,
        ropa,
        pose,
        fondo,
        estilo_extra,
        nombre_archivo,
        seed,
        steps,
        cfg,
        width,
        height,
        usar_lora,
        nombre_lora,
        escala_lora,
    ):
        lora_usado = None
        if usar_lora and nombre_lora.strip():
            gestionar_lora(
                pipe=pipe,
                rutas=rutas,
                accion="cargar",
                nombre_archivo=nombre_lora.strip(),
                escala=float(escala_lora),
            )
            lora_usado = nombre_lora.strip()
        elif not usar_lora:
            gestionar_lora(pipe=pipe, rutas=rutas, accion="limpiar")

        prompt, negativo = construir_prompt(
            estilo_cfg=estilo_cfg,
            personaje_tags=personaje_tags,
            encuadre=encuadre,
            ropa=ropa,
            pose=pose,
            fondo=fondo,
            estilo_extra=estilo_extra,
        )

        archivo_limpio = (nombre_archivo or f"{char_id}_01").strip()
        imagen, ruta_img = generar_imagen(
            pipe=pipe,
            device=device,
            rutas=rutas,
            prompt=prompt,
            negative_prompt=negativo,
            nombre_archivo=archivo_limpio,
            seed=int(seed),
            width=int(width),
            height=int(height),
            steps=int(steps),
            guidance_scale=float(cfg),
            meta_extra={
                "personaje_id": char_id,
                "outfit": outfit_key,
                "lora_usado": lora_usado,
                "lora_escala": float(escala_lora) if lora_usado else None,
            },
        )
        return imagen, f"Guardado en: {ruta_img}"

    primer_id = ids_personajes[0]
    primeros_outfits = list(personajes[primer_id].get("outfits", {"default": ""}).keys())
    primer_outfit = primeros_outfits[0]

    with gr.Blocks(title="Anime Colab Studio") as demo:
        gr.Markdown("## Anime Colab Studio (10 personajes piloto)")

        with gr.Row():
            with gr.Column():
                with gr.Row():
                    char_id = gr.Dropdown(choices=ids_personajes, value=primer_id, label="Personaje (ID)")
                    outfit_key = gr.Dropdown(choices=primeros_outfits, value=primer_outfit, label="Variante / Ropa")

                personaje_tags = gr.Textbox(
                    label="Etiquetas base del personaje",
                    value=personajes[primer_id].get("base_tags", ""),
                )
                encuadre = gr.Textbox(label="Encuadre", value=defaults["encuadre"])
                ropa = gr.Textbox(
                    label="Ropa / Atuendo",
                    value=personajes[primer_id].get("outfits", {}).get(primer_outfit, ""),
                )
                pose = gr.Textbox(label="Pose / Expresión", value="gentle smile, looking at viewer, slight blush")
                fondo = gr.Textbox(label="Fondo", value="sunny beach, ocean waves, blurred background, bokeh")
                estilo_extra = gr.Textbox(label="Estilo extra (opcional)", value="")

                with gr.Row():
                    nombre_archivo = gr.Textbox(label="Nombre archivo", value=f"{primer_id}_01")
                    seed = gr.Number(label="Seed", value=42, precision=0)

                with gr.Row():
                    width = gr.Dropdown([576, 768, 832], value=defaults["width"], label="Ancho")
                    height = gr.Dropdown([832, 1024, 1216], value=defaults["height"], label="Alto")
                    steps = gr.Slider(12, 35, value=defaults["steps"], step=1, label="Steps")
                    cfg = gr.Slider(1.0, 10.0, value=defaults["guidance_scale"], step=0.5, label="CFG")

                with gr.Row():
                    usar_lora = gr.Checkbox(label="Aplicar LoRA de Drive", value=False)
                    nombre_lora = gr.Textbox(label="Archivo LoRA", value=defaults["lora_archivo"])
                    escala_lora = gr.Slider(0.1, 1.2, value=defaults["lora_escala"], step=0.05, label="Escala LoRA")

                btn = gr.Button("Generar", variant="primary")

            with gr.Column():
                salida_img = gr.Image(label="Resultado", type="pil")
                estado = gr.Textbox(label="Estado / Ruta en Drive")

        char_id.change(
            cambiar_personaje,
            inputs=char_id,
            outputs=[outfit_key, personaje_tags, ropa, nombre_archivo],
        )
        outfit_key.change(
            lambda c, o: ropa_de(c, o),
            inputs=[char_id, outfit_key],
            outputs=ropa,
        )

        btn.click(
            ui_generar,
            inputs=[
                char_id, outfit_key, personaje_tags, encuadre, ropa, pose, fondo, estilo_extra,
                nombre_archivo, seed, steps, cfg, width, height,
                usar_lora, nombre_lora, escala_lora,
            ],
            outputs=[salida_img, estado],
        )

    return demo.launch(share=share, debug=False)
 
