# Anime Colab Kit

Flujo modular para generar imágenes con `animagine-xl-3.1` y `diffusers`, pensado para arrancar desde **Google Colab (GPU T4)** con una interfaz en **Gradio**, mantener el código ligero en **GitHub** y guardar lo pesado (imágenes, `.json` de logs y LoRAs) en **Google Drive**.

## Estructura del repositorio

anime-colab-kit/
├── README.md                  # Mapa del proyecto (esta estructura) y guía rápida de Colab
├── requirements.txt           # Lista de librerías (diffusers, transformers, accelerate, safetensors, torch, gradio)
├── presets/
│   ├── estilo_base.json       # Estilo global (cel-shading suave, luz cálida, paleta pastel) y negative prompt
│   └── personajes.json        # Fichas de tus 10 personajes piloto (ID, base_tags y outfits/variantes)
└── anime_kit/
    ├── __init__.py            # Expone las funciones principales para importar limpio desde Colab
    ├── core.py                # Motor: carpetas, animagine-xl-3.1, LoRAs, prompts y guardado de logs .json
    └── app_ui.py              # Interfaz gráfica en Gradio conectada a presets/ y core.py

