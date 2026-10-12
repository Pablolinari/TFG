"""Punto de entrada de los experimentos.

Lee la configuración (dataset, modelo, hiperparámetros, semilla), crea los
DataLoaders por tarea con `data.py`, construye el modelo con `model.py` y
recorre las tareas llamando a las funciones de `engine.py`. Guarda los
checkpoints y los resultados. Se ejecuta con `uv run src/train.py`.
"""
