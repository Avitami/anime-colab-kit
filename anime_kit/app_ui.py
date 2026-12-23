import gradio as gr
import torch

from .core import construir_prompt, guardar_log


def on_generar(
    pipe,
    paths,
    estilo,
    personajes,
    personaje_nombre,
    idea_es,
    modo_contenido,
    usar_modelo_cpu,
    filtrar_estilo,
    filtrar_seguridad,
    steps,
    guidance,
    seed,
):
    personaje_tags = personajes.get(personaje_nombre, {}).get("base_tags", "")
    armado = construir_prompt(
        idea_es=idea_es,
        personaje_tags=personaje_tags,
        estilo_base=estilo,
        usar_modelo_cpu=usar_modelo_cpu,
        filtrar_estilo=filtrar_estilo,
        filtrar_seguridad=filtrar_seguridad,
        modo_contenido=modo_contenido,
    )

    gen_seed = int(seed) if seed is not None and int(seed) >= 0 else torch.seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(int(gen_seed))

    imagen = pipe(
        prompt=armado["prompt"],
        negative_prompt=armado["negative_prompt"],
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=generator,
    ).images[0]

    salida_path = paths["salidas"] / f"img_{gen_seed}.png"
    imagen.save(salida_path)

    log_payload = {
        "personaje": personaje_nombre,
        "idea_es": idea_es,
        "modo_contenido": modo_contenido,
        "prompt": armado["prompt"],
        "negative_prompt": armado["negative_prompt"],
        "seed": int(gen_seed),
        "salida": str(salida_path),
        "extra": armado["traduccion"],
    }
    guardar_log(paths["logs"], log_payload)

    return imagen, armado["prompt"], armado["traduccion"].get("sin_traducir", "")


def lanzar_interfaz(pipe, paths, estilo, personajes, share=False):
    nombres = list(personajes.keys()) if personajes else ["ninguno"]

    with gr.Blocks() as demo:
        with gr.Row():
            personaje_dd = gr.Dropdown(
                choices=nombres, value=nombres[0], label="Personaje"
            )
            modo_radio = gr.Radio(choices=["sfw", "nsfw"], value="sfw", label="Modo")
        idea_tb = gr.Textbox(label="Idea en español", lines=2)
        with gr.Row():
            cpu_chk = gr.Checkbox(label="Usar MarianMT CPU", value=False)
            estilo_chk = gr.Checkbox(label="Filtrar estilo", value=False)
            seg_chk = gr.Checkbox(label="Filtrar seguridad", value=False)
        with gr.Row():
            steps_sl = gr.Slider(10, 50, value=28, step=1, label="Steps")
            cfg_sl = gr.Slider(1.0, 14.0, value=6.5, step=0.5, label="CFG")
            seed_nb = gr.Number(value=-1, label="Seed (-1 = aleatoria)")
        btn = gr.Button("Generar", variant="primary")
        img_out = gr.Image(label="Resultado")
        prompt_out = gr.Textbox(label="Prompt final", lines=3)
        sin_trad_out = gr.Textbox(label="Sin traducir")

        btn.click(
            fn=lambda p, m, i, c, fe, fs, st, cfg, sd: on_generar(
                pipe, paths, estilo, personajes, p, i, m, c, fe, fs, st, cfg, sd
            ),
            inputs=[
                personaje_dd,
                modo_radio,
                idea_tb,
                cpu_chk,
                estilo_chk,
                seg_chk,
                steps_sl,
                cfg_sl,
                seed_nb,
            ],
            outputs=[img_out, prompt_out, sin_trad_out],
        )

    return demo.launch(share=share)
