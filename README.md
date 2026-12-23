# anime-colab-kit

Entorno modular para generar imágenes anime con `animagine-xl-3.1` en Google Colab (GPU T4) mediante Gradio, con presets en JSON, traductor híbrido ES -> tags en CPU, controles de dimensiones y filtros opcionales desactivados por defecto.

## Estructura del proyecto

```text
anime-colab-kit/
├── requirements.txt
├── README.md
├── presets/
│   ├── estilo_base.json
│   └── personajes.json
└── anime_kit/
    ├── __init__.py
    ├── core.py
    ├── safety.py
    ├── translator.py
    └── app_ui.py
