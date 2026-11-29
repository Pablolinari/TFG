# ResNet18 y EfficientNet-B0: cómo son por dentro y qué partes entrenar

Notas para entender qué hacen `build_resnet18` y `build_efficientNet` (en
`codigo/src/model.py`), qué significa "entrenar solo una parte del modelo" y qué
implicaciones tiene para el aprendizaje continuo.

---

## 1. Idea general: backbone + cabeza

Cualquier CNN de clasificación se puede ver como dos piezas:

```
imagen (3×224×224)
   │
   ▼
┌─────────────────────────────┐
│  BACKBONE (extractor de     │   convoluciones apiladas: aprende "qué hay"
│  características)           │   en la imagen (bordes → texturas → formas
│                             │   → partes → conceptos)
└─────────────────────────────┘
   │  mapa de características (C × 7 × 7)
   ▼
 Global Average Pooling            hace la media en el espacio → vector de C números
   │  embedding (vector de 512 o 1280 dims)
   ▼
┌─────────────────────────────┐
│  CABEZA (clasificador)      │   una capa lineal: embedding → un logit por clase
└─────────────────────────────┘
   │  logits (num_classes)
   ▼
 softmax / argmax → clase predicha
```

- El **backbone** es casi todo el modelo y casi todos los parámetros. Transforma
  la imagen en un **embedding**: un vector que resume la imagen. Es lo que
  `utils.extract_embeddings` saca al cambiar `model.fc` por `nn.Identity()`.
- La **cabeza** es una sola capa `nn.Linear(C, num_classes)`. Cada clase tiene un
  vector de pesos `w_k` y un sesgo `b_k`, y su logit es `w_k · embedding + b_k`.
  Es decir: la cabeza mide cómo de alineado está el embedding con cada clase.

### Por qué cambiamos la cabeza

Los modelos vienen **preentrenados en ImageNet** (1,2 M de fotos, 1000 clases:
perros, coches, etc.). Su cabeza original tiene 1000 salidas, que no sirven para
nada en piel u ojos. Por eso en `model.py` se sustituye:

```python
model.fc = nn.Linear(model.fc.in_features, num_classes)            # ResNet18
model.classifier[1] = nn.Linear(in_feat, num_classes)              # EfficientNet-B0
```

La nueva cabeza empieza con **pesos aleatorios**. El backbone conserva lo
aprendido en ImageNet.

### Por qué sirve un backbone de ImageNet para imágenes médicas (transfer learning)

Las primeras capas aprenden cosas muy genéricas (bordes, colores, texturas) que
valen para cualquier imagen. Las últimas son más específicas de ImageNet ("ojo de
perro", "rueda"). Cuanto más profunda es una capa, menos se reutiliza tal cual y
más conviene reentrenarla con tus datos. Esta idea es la que justifica congelar
"solo una parte".

---

## 2. Entrenar solo una parte: congelar parámetros

**Congelar** un parámetro = no actualizarlo durante el entrenamiento. En PyTorch:

```python
for p in modulo.parameters():
    p.requires_grad = False
```

Con `requires_grad = False` no se calcula su gradiente (`p.grad` queda en
`None`) y el optimizador lo salta. Además ahorra memoria y tiempo, porque no hay
que guardar la información para el backward de esas capas.

### Lo que hace ahora tu código con `freeze_backbone=True`

```python
model = resnet18(weights=weights)
if freeze_backbone:
    for p in model.parameters():      # congela TODO (incluida la fc de ImageNet)
        p.requires_grad = False
model.fc = nn.Linear(...)             # la fc nueva se crea DESPUÉS → requires_grad=True
```

El orden importa y está bien hecho: primero se congela todo y luego se crea la
cabeza nueva, que sí se entrena. Resultado: **solo se entrena la capa lineal
final** (3.591 parámetros en HAM con 7 clases, frente a 11,7 M del modelo). A
esto se le llama **linear probing**: los embeddings de ImageNet se dejan fijos y
solo se aprende a separarlos con un hiperplano por clase.

### Las tres opciones típicas

| Estrategia | Qué se entrena | Ventajas | Inconvenientes |
|---|---|---|---|
| **Linear probing** (`freeze_backbone=True`) | solo la cabeza | rápido, poco overfitting con pocos datos, apenas olvida | techo bajo: si las características de ImageNet no separan bien las clases médicas, no hay nada que hacer |
| **Fine-tuning parcial** | las últimas etapas del backbone + cabeza | buen compromiso: adapta lo específico y mantiene lo genérico | hay que elegir cuántas etapas |
| **Fine-tuning completo** (`freeze_backbone=False`) | todo | el mejor rendimiento si hay datos suficientes | más lento, más overfitting y, en continuo, **mucho más olvido** |

En imágenes médicas lo normal es que el fine-tuning (parcial o completo) supere
claramente al linear probing, porque las imágenes médicas se parecen poco a
ImageNet.

### Truco habitual: learning rates distintos por zona

En lugar de "congelado sí/no", se puede entrenar todo pero con un learning rate
más bajo en el backbone que en la cabeza (la cabeza parte de cero y el backbone
ya está bien inicializado):

```python
optimizer = torch.optim.AdamW([
    {"params": model.fc.parameters(), "lr": 1e-3},
    {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": 1e-4},
])
```

### Cuidado: BatchNorm no se congela con `requires_grad`

Ambos modelos tienen capas **BatchNorm**, que normalizan con una media y una
varianza "running" (`running_mean`, `running_var`). Esas estadísticas **no son
parámetros**: son *buffers* que se actualizan en el forward cuando el modelo está
en modo `model.train()`, tenga o no `requires_grad`.

Por tanto, con tu `freeze_backbone=True` actual el backbone **no está del todo
congelado**: durante el entrenamiento las medias/varianzas de BatchNorm se van
adaptando a tus datos. No es necesariamente malo (suele ayudar), pero hay que
saberlo, y en aprendizaje continuo importa: cada experiencia nueva cambia esas
estadísticas, y eso por sí solo produce olvido aunque no se toque ningún peso.

Si se quiere un congelado real, hay que poner las BatchNorm en modo evaluación
después de cada `model.train()`:

```python
def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
```

---

## 3. ResNet18

Arquitectura de 2015 (He et al., *Deep Residual Learning*). 11,7 M de parámetros.

### Idea clave: conexiones residuales

Una red muy profunda "normal" es difícil de entrenar: el gradiente se degrada al
atravesar muchas capas. ResNet hace que cada bloque aprenda una **corrección**
sobre su entrada en vez de una transformación completa:

```
x ──► conv3×3 ─► BN ─► ReLU ─► conv3×3 ─► BN ──(+)──► ReLU ─► salida
│                                            ▲
└──────────────── atajo (identidad) ─────────┘
```

`salida = ReLU(F(x) + x)`. Si el bloque no aporta nada, basta con que `F(x) ≈ 0`.
El atajo además deja pasar el gradiente directamente hacia atrás. Esto se llama
**BasicBlock**, y ResNet18 tiene 8 (2 por etapa).

### Estructura (nombres reales de los módulos en torchvision)

Con una entrada de 224×224:

| Módulo | Qué es | Salida | Parámetros |
|---|---|---|---|
| `conv1`, `bn1`, `relu`, `maxpool` | "stem": conv 7×7 con stride 2 + max-pool | 64 × 56 × 56 | 9,5 k |
| `layer1` | 2 BasicBlocks | 64 × 56 × 56 | 148 k |
| `layer2` | 2 BasicBlocks (reduce resolución a la mitad) | 128 × 28 × 28 | 526 k |
| `layer3` | 2 BasicBlocks | 256 × 14 × 14 | 2,1 M |
| `layer4` | 2 BasicBlocks | 512 × 7 × 7 | 8,4 M |
| `avgpool` | Global Average Pooling | 512 | 0 |
| `fc` | **cabeza** `Linear(512, num_classes)` | num_classes | 513 k en ImageNet; 3,6 k con 7 clases |

Observaciones:
- En cada etapa se **reduce la resolución a la mitad y se duplican los canales**:
  se pierde detalle espacial a cambio de características más abstractas.
- **`layer4` concentra el 72 % de los parámetros**. Es la etapa más específica de
  ImageNet y la primera candidata a descongelar.
- El **embedding** tiene **512** dimensiones (salida de `avgpool`).

### Qué descongelar en ResNet18

De menos a más:

1. Solo `fc` → linear probing (tu configuración actual).
2. `layer4` + `fc` → fine-tuning parcial; suele ser el punto de partida más razonable.
3. `layer3` + `layer4` + `fc`.
4. Todo.

---

## 4. EfficientNet-B0

Arquitectura de 2019 (Tan y Le, *EfficientNet: Rethinking Model Scaling for
CNNs*). 5,3 M de parámetros: **menos de la mitad que ResNet18** y aun así suele
dar más precisión en ImageNet. B0 es la versión base; B1…B7 son la misma red
escalada.

### Idea clave 1: bloques MBConv (convoluciones baratas)

En vez de convoluciones 3×3 normales (cada filtro mira todos los canales a la
vez, lo que es caro), usa el bloque **MBConv** (*inverted residual*, heredado de
MobileNetV2):

```
x ─► conv 1×1 (expande canales ×6) ─► depthwise conv k×k ─► Squeeze-Excitation ─► conv 1×1 (reduce canales) ─(+)─► salida
│                                                                                                          ▲
└──────────────────────────────── atajo (si entrada y salida tienen el mismo tamaño) ───────────────────────┘
```

- **conv 1×1 de expansión**: aumenta el número de canales (×6) para trabajar en
  un espacio más rico.
- **Depthwise conv**: un filtro k×k por canal, cada canal por separado. Mira la
  información espacial muy barato.
- **Squeeze-and-Excitation (SE)**: calcula un peso entre 0 y 1 para cada canal a
  partir de su media global y multiplica el canal por él. Es una pequeña
  "atención" que decide qué canales importan para esta imagen.
- **conv 1×1 de proyección**: vuelve a pocos canales.
- Usa la activación **SiLU** (`x · sigmoid(x)`) en vez de ReLU.

### Idea clave 2: escalado compuesto

Al hacer una red más grande se puede aumentar la profundidad, la anchura (canales)
o la resolución de entrada. EfficientNet escala **las tres a la vez con
proporciones fijas**. Eso no afecta a cómo la uses, pero explica el nombre y por
qué es tan eficiente.

### Estructura (nombres reales de los módulos en torchvision)

Todo el backbone está en un único `nn.Sequential` llamado **`features`**, con 9
etapas indexadas:

| Módulo | Qué es | Salida (224×224) | Parámetros |
|---|---|---|---|
| `features[0]` | stem: conv 3×3 stride 2 | 32 × 112 × 112 | 0,9 k |
| `features[1]` | 1 MBConv (expansión ×1), k=3 | 16 × 112 × 112 | 1,4 k |
| `features[2]` | 2 MBConv, k=3 | 24 × 56 × 56 | 17 k |
| `features[3]` | 2 MBConv, k=5 | 40 × 28 × 28 | 47 k |
| `features[4]` | 3 MBConv, k=3 | 80 × 14 × 14 | 243 k |
| `features[5]` | 3 MBConv, k=5 | 112 × 14 × 14 | 543 k |
| `features[6]` | 4 MBConv, k=5 | 192 × 7 × 7 | 2,0 M |
| `features[7]` | 1 MBConv, k=3 | 320 × 7 × 7 | 717 k |
| `features[8]` | conv 1×1 final | **1280** × 7 × 7 | 412 k |
| `avgpool` | Global Average Pooling | 1280 | 0 |
| `classifier[0]` | `Dropout(p=0.2)` | 1280 | 0 |
| `classifier[1]` | **cabeza** `Linear(1280, num_classes)` | num_classes | 1,28 M en ImageNet; 10 k con 8 clases |

Observaciones:
- La cabeza **no es un único Linear** como en ResNet: es un `Sequential` con un
  Dropout delante. Por eso tu código sustituye `classifier[1]` y no `classifier`
  entero, y así se mantiene el Dropout.
- El **embedding** tiene **1280** dimensiones. Ojo: `utils.extract_embeddings`
  hace `model.fc = nn.Identity()`, que solo funciona con ResNet. Para EfficientNet
  habría que anular `model.classifier`.

### Qué descongelar en EfficientNet-B0

1. Solo `classifier` → linear probing.
2. `features[7]`, `features[8]` + `classifier` → fine-tuning parcial ligero.
3. `features[6:]` + `classifier` → fine-tuning parcial más fuerte (`features[6]`
   tiene la mayor parte de los parámetros).
4. Todo.

---

## 5. Comparación rápida

| | ResNet18 | EfficientNet-B0 |
|---|---|---|
| Año | 2015 | 2019 |
| Parámetros | 11,7 M | 5,3 M |
| Bloque básico | BasicBlock (2 conv 3×3 + residual) | MBConv (expansión, depthwise, SE, proyección + residual) |
| Activación | ReLU | SiLU |
| Dimensión del embedding | 512 | 1280 |
| Nombre de la cabeza | `model.fc` | `model.classifier` (Dropout + Linear) |
| Nombre del backbone | `conv1 … layer4` | `model.features[0..8]` |
| Última etapa (descongelar primero) | `layer4` | `features[6..8]` |
| Velocidad en GPU | muy rápida (convs densas, bien optimizadas) | algo más lenta por imagen pese a tener menos operaciones (las depthwise aprovechan peor la GPU) |
| Facilidad de interpretar (Grad-CAM, etc.) | muy sencilla: usar `layer4` | sencilla: usar `features[8]` (o `features[7]`) |

---

## 6. Generalizar el congelado en `model.py`

Una forma de que ambos modelos acepten "cuántas etapas finales entrenar":

```python
def _stages(model, arch):
    """Lista ordenada de etapas del backbone (de la primera a la última)."""
    if arch == "resnet18":
        stem = nn.Sequential(model.conv1, model.bn1)
        return [stem, model.layer1, model.layer2, model.layer3, model.layer4]
    if arch == "efficientnet_b0":
        return list(model.features)          # features[0] ... features[8]
    raise ValueError(arch)


def set_trainable_stages(model, arch, n_last: int):
    """Congela el backbone excepto las n_last últimas etapas.
    n_last=0 → linear probing; n_last=len(etapas) → fine-tuning completo.
    La cabeza siempre se entrena."""
    stages = _stages(model, arch)
    for i, stage in enumerate(stages):
        trainable = i >= len(stages) - n_last
        for p in stage.parameters():
            p.requires_grad = trainable
```

Uso: `set_trainable_stages(model, "resnet18", 1)` entrena `layer4` + `fc`.

Para comprobar qué se está entrenando realmente:

```python
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.parameters())
print(f"entrenables: {n_train:,} / {n_total:,}")
```

---

## 7. Qué implica todo esto para el aprendizaje continuo

Elegir qué partes se entrenan es una de las variables más importantes del
experimento, porque controla el compromiso **estabilidad–plasticidad**:

- **Backbone congelado (linear probing)**: los embeddings no cambian entre
  experiencias, así que el olvido solo puede venir de la cabeza (y de las
  BatchNorm, ver sección 2). Es muy estable, pero el modelo no aprende
  características nuevas de las imágenes médicas: poca plasticidad. Se usa a
  menudo como línea base fuerte en CL.
- **Fine-tuning completo**: máxima plasticidad, pero al entrenar la experiencia
  *t* los pesos del backbone se mueven y los embeddings de las clases antiguas se
  deforman: **olvido catastrófico**. Es donde las estrategias (replay, EWC, LwF…)
  marcan la diferencia, así que es el escenario más interesante para comparar.
- **Fine-tuning parcial**: punto intermedio; es razonable incluirlo como
  variable de estudio (p. ej. 0, 1, 2 y todas las etapas).

Dónde se nota cada escenario:

- **Class-incremental**: el problema principal está en la **cabeza**. Los pesos
  `w_k` de las clases nuevas se entrenan con muchos ejemplos recientes y los de
  las antiguas no, así que los logits de las clases nuevas tienden a ser mayores:
  el modelo "prefiere" las clases recientes. Con datos desbalanceados este sesgo
  se mezcla con el de las clases mayoritarias.
- **Task-incremental**: como en test se sabe la tarea, solo compiten las clases
  de esa tarea; el sesgo de la cabeza importa mucho menos y el olvido viene sobre
  todo del backbone.
- **Domain-incremental**: las clases son las mismas, cambia la apariencia de las
  imágenes (otro hospital o dermatoscopio). El olvido viene casi por completo del
  backbone y de las **estadísticas de BatchNorm**, que se adaptan al último
  dominio.
