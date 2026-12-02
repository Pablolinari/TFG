**Asunto:** TFG – ¿Backbone congelado o fine-tuning completo?

Hola [nombre del tutor],

Te escribo porque tengo una duda antes de seguir con la parte de aprendizaje continuo: **¿uso el backbone congelado o lo entreno entero?**

He entrenado ResNet18 y EfficientNet-B0 (preentrenados en ImageNet) sobre HAM10000 y ODIR-5K con las dos configuraciones. Con el backbone congelado, entrenando solo la cabeza, obtengo un F1 macro en test de entre 0,34 y 0,43 y una balanced accuracy de 0,49 a 0,55. Con fine-tuning completo y pesos de clase (raíz cuadrada de la frecuencia inversa), el F1 macro sube a 0,72 en HAM10000 y a 0,59–0,60 en ODIR-5K, y la balanced accuracy a 0,75 y 0,58–0,61, respectivamente.

Con el fine-tuning completo los resultados mejoran mucho (sobre todo en las clases minoritarias, como df en HAM10000) y convergen antes (~12 épocas frente a ~27). El problema es que, en continuo, si se entrena todo el backbone es de esperar más olvido catastrófico, y con el backbone congelado solo cambia la cabeza. Además, en la comparación hay dos cambios a la vez (descongelar y añadir los pesos de clase), así que la diferencia no se debe solo al congelado.

¿Qué opción te parece mejor como punto de partida? ¿O lo planteo como una comparación más dentro del trabajo?

Por otro lado, voy a usar los tres escenarios de aprendizaje continuo que propone el paper (incremental por tareas, por dominio y por clases). Ya he empezado a implementarlos: tengo la estructura para dividir los datasets en tareas y estoy terminando el entrenamiento *naive* (secuencial y sin ninguna técnica contra el olvido), que me servirá como referencia.

Un saludo,
Pablo
