# Temario de la parte matemática de la memoria

Propuesta de estructura en tres partes. La idea es que cada parte prepare la
siguiente y que todas acaben en lo que se hace en la parte experimental: CNNs
(ResNet/EfficientNet), datos desbalanceados, aprendizaje continuo,
interpretabilidad y similitud entre clases.

---

## Parte I — Fundamentos matemáticos del aprendizaje automático

### 1. El problema del aprendizaje supervisado
- Espacio de entrada $\mathcal{X}$, de etiquetas $\mathcal{Y}$ y distribución
  desconocida $\mathcal{D}$ sobre $\mathcal{X}\times\mathcal{Y}$.
- Funciones de pérdida, riesgo verdadero $L_\mathcal{D}(h)$ y riesgo empírico
  $L_S(h)$.
- Minimización del riesgo empírico (ERM) y clase de hipótesis.
- El clasificador de Bayes y su optimalidad (teorema con demostración).

### 2. Teoría de la generalización (PAC)
- Aprendizaje PAC y PAC agnóstico.
- Convergencia uniforme. Las clases finitas son PAC-aprendibles (demostración
  con Hoeffding y la cota de la unión).
- Dimensión VC, enunciado del teorema fundamental y descomposición
  sesgo-complejidad.
- Teorema *No Free Lunch*, que justifica por qué hace falta un sesgo inductivo
  y conecta directamente con la Parte II.
- Referencia: *Understanding Machine Learning* (Shalev-Shwartz y Ben-David), en
  `docs/understanding-machine-learning-theory-algorithms.pdf`.

### 3. Enfoque probabilístico
- Máxima verosimilitud y MAP. La entropía cruzada aparece como la
  log-verosimilitud negativa de una categórica.
- Regresión logística y softmax.
- Divergencia KL, entropía e información mutua.
- **Matriz de información de Fisher**: definición, relación con el hessiano de
  la log-verosimilitud y aproximación de Laplace a la posterior. Es la pieza
  clave para EWC en la Parte III.
- Referencia: Bishop, *Pattern Recognition and Machine Learning*, cap. 1–4.

### 4. Optimización
- Convexidad, condiciones de optimalidad, funciones $L$-suaves.
- Descenso de gradiente: convergencia en el caso convexo y suave (demostración).
- SGD: estimador insesgado del gradiente y convergencia en esperanza.
- Momentum y Adam, más en descripción que en demostración.
- Paisaje no convexo, puntos de silla y mínimos planos frente a agudos (este
  punto vuelve a salir en el olvido catastrófico).

### 5. Redes neuronales
- Perceptrón multicapa como composición de funciones afines y no linealidades.
- Teorema de aproximación universal (enunciado, y la demostración de Cybenko
  si da tiempo).
- Retropropagación como regla de la cadena / diferenciación automática en modo
  inverso.
- Regularización: $\ell_2$, dropout y batch normalization.

### 6. Aprendizaje con clases desbalanceadas
- Por qué falla la exactitud: el riesgo bajo $\mathcal{D}$ desbalanceada frente
  al riesgo balanceado.
- Métricas: matriz de confusión, recall por clase, balanced accuracy, F1,
  AUC-ROC (y su interpretación probabilística).
- Pérdidas ponderadas, focal loss y logit adjustment, que tiene una
  justificación bayesiana bonita: corrige los priors $p(y)$.
- Referencia: `docs/Survey_on_deep_learning_with_class_imbalance.pdf`.

---

## Parte II — Geometric Deep Learning

Es la parte que más "matemática pura" aporta.

### 7. Simetría y sesgo inductivo
- Grupos, acciones de grupo y representaciones.
- Funciones **invariantes** y **equivariantes**: $f(g\cdot x) = f(x)$ frente a
  $f(g\cdot x) = \rho(g) f(x)$.
- La idea central: restringir la clase de hipótesis a funciones que respetan
  las simetrías del dominio, que es la respuesta al *No Free Lunch*.
- Estabilidad frente a deformaciones (difeomorfismos pequeños) y separación de
  escalas.

### 8. Señales sobre dominios
- Una imagen como señal $x:\Omega\to\mathbb{R}^c$ con $\Omega = \mathbb{Z}^2$
  (malla).
- El espacio de señales $\mathcal{X}(\Omega)$ como espacio vectorial y la acción
  del grupo de traslaciones.

### 9. Convolución y equivarianza
- **Teorema**: un operador lineal sobre señales en la malla es equivariante a
  traslaciones si y solo si es una convolución. Hay que demostrarlo, porque es
  el resultado clave de la parte.
- Relación con Fourier: la convolución diagonaliza en la base de Fourier
  (teorema de convolución).
- Pooling y agregación global como forma de obtener invarianza. Aquí se explica
  el *Global Average Pooling* de ResNet/EfficientNet.
- Plantilla general del GDL: capas equivariantes → no linealidad → pooling
  local → capa invariante global.

### 10. CNNs modernas como instancia del marco
- ResNet: conexiones residuales, con la interpretación como discretización de
  una EDO ($x_{l+1} = x_l + F(x_l)$) y el efecto sobre el flujo del gradiente.
- EfficientNet: convoluciones separables en profundidad y escalado compuesto.
- Qué simetrías *no* respetan: las rotaciones, que en dermatología o retina son
  simetrías reales.

### 11. Ampliación opcional, según el tiempo
- CNNs equivariantes por grupo (G-CNNs, Cohen y Welling) para
  rotaciones/reflexiones $p4m$. Tiene mucho sentido en imágenes de piel.
- Breve panorama: grafos (GNNs, equivarianza a permutaciones) y variedades,
  para ubicar las CNNs dentro de los "5G" (Grids, Groups, Graphs, Geodesics,
  Gauges).
- Referencia principal: Bronstein, Bruna, Cohen y Veličković, *Geometric Deep
  Learning: Grids, Groups, Graphs, Geodesics, and Gauges* (2021).

### 12. Geometría del espacio de embeddings
Sirve de puente con la Parte III y con la línea de similitud entre clases.
- El clasificador lineal $w_k\cdot z + b_k$ visto como hiperplanos y conos en el
  espacio de embeddings.
- Similitud coseno, distancia euclídea y de Mahalanobis, y prototipos de clase
  (nearest class mean).
- Medidas de similitud entre clases: distancias entre medias, solapamiento de
  distribuciones de clase (Bhattacharyya, Wasserstein entre gaussianas
  ajustadas) y similitud de representaciones (CKA).
- *Neural collapse* (opcional): la geometría de símplex que forman las clases
  al final del entrenamiento, y cómo se rompe con desbalanceo.

---

## Parte III — Aprendizaje continuo

### 13. Formalización
- Secuencia de tareas $\mathcal{D}_1, \mathcal{D}_2, \dots, \mathcal{D}_T$, con
  acceso solo a $\mathcal{D}_t$ en el instante $t$.
- Escenarios: task-, domain- y class-incremental (van de Ven y Tolias). Hay que
  dejar claro cuál es el del TFG.
- El dilema estabilidad-plasticidad.
- Métricas: accuracy media, *backward transfer* (olvido), *forward transfer* y
  matriz $R_{i,j}$.

### 14. Olvido catastrófico: análisis
- Por qué ocurre: interferencia de gradientes entre tareas
  ($\langle \nabla L_1, \nabla L_2\rangle < 0$).
- Análisis en un caso simple: regresión lineal o un modelo linealizado
  (régimen NTK), donde el olvido se puede calcular de forma explícita.
- Deriva de la cabeza lineal y sesgo hacia las clases recientes en
  class-incremental. Esto es en realidad un **problema de desbalanceo**, y une
  las Partes I.6 y III.

### 15. Métodos basados en regularización
- **EWC** derivado formalmente: posterior bayesiana secuencial → aproximación de
  Laplace → penalización cuadrática ponderada por la información de Fisher. Así
  se cierra el capítulo 3.
- Variantes: Online-EWC, SI y MAS.
- LwF: destilación como regularización funcional, con la pérdida de
  destilación vista como una KL.

### 16. Métodos de memoria (replay)
- Rehearsal con buffer: el buffer como estimador del riesgo sobre tareas
  pasadas.
- Muestreo de reservorio (demostración de que da una muestra uniforme).
- iCaRL: herding y clasificador nearest-mean-of-exemplars, que enlaza con el
  capítulo 12.
- GEM/A-GEM: proyección del gradiente como problema de optimización con
  restricciones (QP).

### 17. Métodos arquitectónicos y de congelado
- Congelar el backbone y entrenar la cabeza (ver `docs/modelos_y_congelado.md`).
- Corrección del sesgo de la cabeza: BiC, WA (weight aligning) y normalización
  de pesos.

### 18. Interpretabilidad aplicada a modelos continuos
- Grad-CAM: derivación como combinación de mapas de activación ponderados por
  gradientes.
- Valores de Shapley / Integrated Gradients, con los axiomas: es un resultado
  matemático elegante y corto de presentar.
- Cómo usarlos para medir el olvido de forma cualitativa, comparando qué mira
  el modelo antes y después de cada tarea.

---

## Enfoque general

### Teoremas "estrella" (con demostración completa)
No hace falta demostrarlo todo. La idea es elegir entre 5 y 8 teoremas con
demostración completa y enunciar el resto con referencia. Candidatos:

1. Optimalidad del clasificador de Bayes.
2. PAC-aprendibilidad de las clases finitas.
3. No Free Lunch.
4. Convergencia de GD.
5. Convolución ⇔ equivarianza a traslaciones.
6. Teorema de convolución de Fourier.
7. Derivación de EWC vía Laplace.
8. Muestreo de reservorio.

### Hilos conductores (hacerlos explícitos en el texto)
- Fisher (cap. 3) → EWC (cap. 15).
- No Free Lunch (cap. 2) → sesgo inductivo por simetría (cap. 7).
- Desbalanceo (cap. 6) → sesgo hacia clases recientes (cap. 14 y 17).
- Geometría de embeddings (cap. 12) → prototipos/iCaRL (cap. 16) y similitud
  entre clases.

### Extensión orientativa
- Parte I: unas 30–35 páginas. Es la más fácil de inflar, así que no hay que
  convertirla en un libro de texto: centrarse en lo que luego se usa.
- Parte II: unas 20–25 páginas.
- Parte III: unas 25–30 páginas.

### Si falta tiempo, recortar primero
- Dimensión VC.
- G-CNNs.
- Shapley.
