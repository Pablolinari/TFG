# Task-incremental: cómo se indica la tarea al modelo en la literatura

En task-incremental la identidad de la tarea `t` es un dato extra que el modelo
recibe tanto al entrenar como al evaluar. Hay tres familias de implementación.

> Nota: resumen hecho de memoria. Antes de citar algo en la memoria, comprobar
> el paper o su código.

## 1. Multi-head (una cabeza por tarea)

Es lo más clásico y lo que suele entenderse como "task-IL" en sentido
estricto. El backbone es compartido, cada tarea tiene su propia capa lineal y
el `forward` elige la cabeza con `t`.

- **van de Ven & Tolias, "Three scenarios for continual learning" (2019)** y
  la versión de *Nature Machine Intelligence* (2022, "Three types of
  incremental learning"). Es la referencia que define los escenarios task-,
  domain- y class-incremental. Para task-IL usan multi-head, o como
  alternativa *context gating* (XdG: desactivan neuronas distintas en cada
  tarea).
- **LwF (Li & Hoiem, 2016)**: añade una cabeza nueva por tarea.
- Los experimentos con Split MNIST y Split CIFAR en artículos como **EWC, SI o
  Hsu et al. 2018 ("Re-evaluating continual learning scenarios")**.
- **Avalanche** (la librería de ContinualAI) lo implementa con
  `MultiHeadClassifier` / `MultiTaskModule`. Ahí cada muestra se devuelve como
  `(x, y, t)` y el modelo recibe `t` en el `forward`.

## 2. Una sola cabeza con máscara de logits

Es habitual en los benchmarks más recientes:

- **GEM (Lopez-Paz & Ranzato, 2017)**: en su código para CIFAR-100, con
  `compute_offsets`, rellenan con un valor muy negativo los logits fuera del
  rango de clases de la tarea, tanto al entrenar como al evaluar.
- **Mammoth** (el framework de DER/DER++, Buzzega et al. 2020, que se usa en
  muchísimos papers): entrena un único modelo y lo evalúa de dos maneras.
  - **Class-IL**: `argmax` sobre todas las clases vistas.
  - **Task-IL**: la misma salida, pero enmascarando las clases de otras tareas
    (función `mask_classes`) antes del `argmax`.

  Así cada método se presenta con dos columnas, Class-IL y Task-IL, sacadas
  del mismo modelo. Es muy útil porque mide cuánto del error se debe a
  confundir tareas entre sí.

## 3. Máscaras sobre los pesos o la arquitectura

Son métodos específicos de task-IL en los que el identificador de tarea
selecciona qué parte de la red se usa:

- **HAT** (Serra et al., 2018): máscaras de atención aprendidas para cada
  tarea.
- **PackNet, Piggyback**: poda o máscaras binarias por tarea.
- **Progressive Neural Networks**: una columna nueva por tarea.

Aquí el identificador no sirve solo para elegir la salida, sino para elegir
qué parámetros se activan. Son métodos CL en sí mismos, no la forma básica de
montar el escenario.

## Qué hacer en este TFG

Usar la opción 2, al estilo Mammoth:

- **Entrenamiento**: aplicar la máscara de la tarea actual.
- **Evaluación**: calcular las dos métricas.
  - Con máscara (task-IL).
  - Sin máscara (class-IL).

  Solo cuesta una línea más en `evaluate`.

Sale casi gratis y da una comparación interesante para la memoria. En
datasets médicos desbalanceados, la diferencia entre ambas métricas muestra
cuánto confunde el modelo clases de tareas distintas (p. ej. `mel` con `nv`),
lo que encaja con la línea de similitud entre clases.

Para justificar en la memoria por qué la máscara y el multi-head son
equivalentes, citar van de Ven et al. (2022). Para la evaluación doble, citar
Mammoth / DER (Buzzega et al., 2020).
