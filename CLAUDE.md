# TFG — Aprendizaje continuo en datasets médicos desbalanceados

Trabajo de Fin de Grado del Doble Grado en Ingeniería Informática y Matemáticas.

Tema: aprendizaje automático continuo (los datos llegan por épocas, no se dispone
de todos desde el principio) aplicado a conjuntos de imágenes médicas desbalanceadas
(candidatos: piel, ojos, imágenes pulmonares). Líneas de trabajo: robustez de los
modelos continuos, interpretabilidad (qué usa el modelo para decidir), y métricas de
similitud entre clases.

## Estructura de carpetas

- `codigo/` — todo el código del TFG (experimentos, modelos, notebooks, scripts).
  Las dependencias se gestionan únicamente con `uv` (`pyproject.toml` + `uv.lock`):
  - Añadir/quitar paquetes con `uv add <paquete>` / `uv remove <paquete>`; nunca
    `pip install`, `conda`, `poetry` ni ficheros `requirements.txt`.
  - Ejecutar siempre con `uv run` desde `codigo/` (p. ej.
    `uv run src/scripts/split_hamm1000.py`), sin activar el entorno a mano.
  - `uv sync` para recrear `.venv` a partir de `uv.lock`; el `uv.lock` se sube a git.
- `docs/` — información de referencia usada para el TFG: papers en PDF, notas de
  búsqueda (`notes.md`), enlaces a datasets y artículos.
- `memory/` — redacción del TFG en Typst (la memoria/documento final).

## Notas

- `docs/notes.md` contiene notas de trabajo en curso (enlaces a papers, ideas de
  título y resumen, apuntes sueltos) — no es documentación final, es un scratchpad.
