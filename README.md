# EXP-04: Anatomía del LoRA — Rango (r), Capas Objetivo, QLoRA y Merge

Protocolo técnico experimental para la evaluación sistemática de hiperparámetros de adaptación de bajo rango, cuantización y fusión de pesos.

## 1. Ficha del Experimento

- **Identificador del Experimento:** EXP-04

- **Concepto Central:** Descomposición intrínseca de la formulación LoRA: W' = W + (alpha / r) \* (B \* A). Se evalúa empíricamente la dimensión del subespacio adaptativo mediante el escalamiento de r, la capacidad representacional ganada al expandir la intervención desde módulos de atención (q_proj, v_proj) hacia capas feed-forward (gate_proj, up_proj, down_proj), el costo computacional frente al ahorro de memoria al cuantizar el tensor base a 4 bits con NF4 (QLoRA), y la equivalencia matemática de la recombinación lineal de pesos (merge).

- **Hardware Requerido:**

  - Entorno A (Referencia de alta capacidad): Instancia DGX / NVIDIA A100/H100 para validación simultánea en modelos de 7B a 14B en precisión nativa BF16 frente a QLoRA.

  - Entorno B (Entorno estándar): GPU con VRAM igual o superior a 16-24 GB (RTX 3090/4090, A10G) utilizando modelos base en el rango de 4B a 8B.

## 2. Base Teórica y Preguntas que Responde

### 2.1. Geometría del Rango r y Volumen Paramétrico

En una capa lineal con pesos congelados W de dimensión d x k, LoRA aproxima el cambio adaptativo Delta W parametrizándolo como el producto de dos matrices de bajo rango: B de dimensión d x r y A de dimensión r x k, donde r \<\< min(d, k). Geométricamente, Delta W restringe las actualizaciones del gradiente a un subespacio de dimensión r, forzando al optimizador a encontrar soluciones dentro de una variedad lineal simplificada. En un modelo estándar de arquitectura Transformer con 7B-8B parámetros:

- Con r = 8 limitado a atención, el volumen entrenable oscila comúnmente entre 2M y 4M parámetros (~0.05% a 0.1% de la red).

- Con r = 16 extendido a todas las capas lineales (atención y MLP), los parámetros entrenables ascienden a aproximadamente 20M-40M (~0.3% a 0.5%).

- Con r = 64 sobre todas las proyecciones, el espacio alcanza 80M-160M parámetros (~1.1% a 2.2%), alterando radicalmente la capacidad de captura de distribuciones complejas pero incrementando el riesgo de sobreajuste en datasets acotados.

### 2.2. Capacidad Expresiva: Atención vs. Perceptrón Multicapa (MLP)

Las cabezas de auto-atención (q_proj, k_proj, v_proj, o_proj) son responsables de enrutar información contextual entre tokens en una secuencia; determinan qué elementos atienden a cuáles. En contraste, las capas MLP (gate_proj, up_proj, down_proj) operan token a token funcionando como memorias asociativas de clave-valor donde reside la mayor parte del conocimiento fáctico, reglas sintácticas profundas y razonamiento algorítmico del modelo. Modificar exclusivamente la atención adapta el estilo de extracción contextual, pero intervenir el bloque MLP permite al modelo reescribir asociaciones de conocimiento y funciones de transformación semántica, lo cual se traduce en un rendimiento empírico superior en tareas técnicas.

### 2.3. Compromiso QLoRA: NF4 y Dequantización en Vuelo

QLoRA reduce la huella de memoria comprimiendo el tensor base W a formato NormalFloat de 4 bits (NF4) y aplicando doble cuantización para los factores de escala. Mientras que los pesos base permanecen en 4 bits en memoria VRAM, cada paso forward y backward exige desempacar y dequantizar bloques de tensores a BF16 en la memoria caché del chip para ejecutar los productos matriciales con las activaciones y con A y B. Esto desacopla el uso de VRAM (permitiendo ajustar modelos 7B en menos de 10 GB de VRAM), pero introduce una penalización de latencia computacional: la sobrecarga de dequantización suele ralentizar el tiempo por época entre un 25% y un 50% respecto a un entrenamiento BF16 sin cuantizar.

### 2.4. Equivalencia Matemática y Precauciones en el Merge

La operación de merge consiste en calcular algebraicamente el tensor W_merged = W + (alpha / r) \* (B \* A) y reasignarlo a la capa base, eliminando la latencia del adaptador durante inferencia.

- En precisión uniforme (BF16 con adaptador BF16), la operación es matemáticamente exacta; las diferencias en inferencia a temperatura cero se reducen al error de redondeo numérico de coma flotante (diferencia en logits típicamente inferior a 1e-5).

- Advertencia de cuantización: Si el modelo base está cuantizado en NF4 (QLoRA), sumar directamente el producto en coma flotante sobre un tensor entero empaquetado es matemáticamente inviable o induce un error de truncamiento catastrófico si se intenta recuantizar el resultado a 4 bits. Para fusionar un modelo QLoRA correctamente, el modelo base debe desempacarse primero a BF16 o FP16 completo, sumar Delta W en alta precisión, y posteriormente exportar el checkpoint resultante en punto flotante o recuantizar mediante calibración global.

## 3. Diseño Experimental: Barrido Controlado de 5 Corridas

El barrido experimental se ejecuta sobre un único modelo base (ej. Llama-3-8B, Mistral-7B o Qwen-7B/9B) y un dataset técnico limpio unificado de 2.000 a 5.000 ejemplos de entrenamiento, manteniendo un conjunto de validación fijo de exactamente 300 ejemplos independientes.

### Corrida L1: LoRA Mínimo (Atención Base)

- **Capas Objetivo:** target_modules = \["q_proj", "v_proj"\]

- **Hiperparámetros LoRA:** r = 8, alpha = 16 (ratio alpha/r = 2.0), dropout = 0.05

- **Precisión del Modelo Base:** BF16 nativo (sin cuantización)

- **Objetivo:** Establecer la cota inferior clásica de consumo de VRAM y tiempo de cómputo en LoRA estándar.

### Corrida L2: LoRA Estándar Moderno (Todas las Lineales)

- **Capas Objetivo:** target_modules = \["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"\]

- **Hiperparámetros LoRA:** r = 16, alpha = 32 (ratio alpha/r = 2.0), dropout = 0.05

- **Precisión del Modelo Base:** BF16 nativo (sin cuantización)

- **Objetivo:** Evaluar el impacto cualitativo de incorporar el bloque MLP en la adaptación conservando el ratio de escala.

### Corrida L3: LoRA Rango Alto (Todas las Lineales)

- **Capas Objetivo:** target_modules = todas las capas lineales (idéntico a L2)

- **Hiperparámetros LoRA:** r = 64, alpha = 128 (ratio alpha/r = 2.0), dropout = 0.05

- **Precisión del Modelo Base:** BF16 nativo (sin cuantización)

- **Objetivo:** Analizar rendimientos decrecientes y saturación del subespacio frente a la multiplicación paramétrica por un factor de 4.

### Corrida L4: QLoRA 4-bit (Todas las Lineales)

- **Capas Objetivo:** target_modules = todas las capas lineales (idéntico a L2)

- **Hiperparámetros LoRA:** r = 16, alpha = 32 (ratio alpha/r = 2.0), dropout = 0.05

- **Precisión del Modelo Base:** NF4 (4-bit NormalFloat), doble cuantización habilitada, tipo de cómputo BF16

- **Objetivo:** Aislar el costo temporal de desquantización y la degradación o preservación métrica frente a L2.

### Corrida L5: Análisis de Fusión (Merge Benchmark)

- **Base:** Utilizar los pesos resultantes de la corrida L2.

- **Variantes de Inferencia:**

  - Modo Dinámico: Cargar modelo base BF16 y adjuntar adaptador PeftModel (computando W*x + Delta W*x en runtime).

  - Modo Fusionado: Ejecutar model.merge_and_unload() obteniendo una arquitectura estándar sin overhead de ramificación.

- **Objetivo:** Comparar rendimiento de memoria, latencia (ms/token) y constancia de salida en inferencia determinista.

## 4. Prompt para Delegación a Agente Autónomo


```text
Actúa como Ingeniero Senior de ML especializado en LLM Fine-Tuning. Tu tarea es ejecutar de forma autónoma el experimento "EXP-04: Anatomía del LoRA" ejecutando un barrido controlado de 5 corridas sobre el modelo base especificado.

REGLAS DE PROTOCOLO EXPERIMENTAL:

1. Mantener absolutamente constantes entre todas las corridas:

\- Semilla aleatoria (seed = 42).

\- Dataset de entrenamiento y conjunto de validación fijo (exactamente 300 muestras).

\- Longitud máxima de contexto (max_seq_length).

\- Batch size efectivo constante (batch_size_por_dispositivo * gradient_accumulation_steps).

\- Optimizador (AdamW o PagedAdamW para 4-bit) y learning rate nominal (ej. 2e-4 con warmup de 5%).

\- Plantilla de formateo de tokens/prompts.

2. ESPECIFICACIÓN DE CORRIDAS:

\- L1: target_modules = ["q_proj", "v_proj"], r = 8, lora_alpha = 16, base en BF16.

\- L2: target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r = 16, lora_alpha = 32, base en BF16.

\- L3: target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], r = 64, lora_alpha = 128, base en BF16.

\- L4: Configuración idéntica a L2 (r = 16, alpha = 32, todas las lineales), pero cargando la base en NF4 4-bit con BitsAndBytes (bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16).

\- L5: Tomar checkpoint de L2. Comparar (a) modelo base + PeftModel dinámico versus (b) modelo tras ejecutar model.merge_and_unload().

3. MÉTRICAS OBLIGATORIAS A REPORTAR POR CADA CORRIDA:

\- Conteo exacto de parámetros entrenables y porcentaje sobre el total de la red (ejecutar print_trainable_parameters()).

\- VRAM pico reservada durante entrenamiento (torch.cuda.max_memory_allocated() en GB).

\- Tiempo de cómputo promedio por época (segundos o minutos).

\- Pérdida de evaluación final (eval_loss) y métrica de rendimiento en el conjunto de validación (Exact Match o F1 de clasificación/extracción).

\- Tamaño del artefacto del adaptador guardado en disco (MB).

4. VERIFICACIÓN DE FUSIÓN (L5):

\- Medir latencia de generación (ms/token) sobre las 300 muestras del val_set a temperatura 0 para la versión dinámica vs. fusionada.

\- Calcular la discrepancia numérica exacta: diferencia absoluta máxima de logits (L_inf norm) y el porcentaje de tokens idénticos generados entre ambas variantes.

\- Documentar la validación de seguridad de cuantización: explicitar por qué no se fusionó directamente sobre NF4 sin dequantización previa.

Genera los resultados rellenando estrictamente las tablas de la plantilla provista.
```

## 5. Plantilla de Resultados

### Tabla Principal de Entrenamiento

| Corrida | Capas Objetivo | r / alpha | Precisión Base | Parámetros Entrenables (#) | Parámetros Entrenables (%) | Peso Adaptador (MB) | VRAM Pico (GB) | Tiempo / Época | eval_loss Mínimo | Métrica val_set (%) |
|----|----|----|----|----|----|----|----|----|----|----|
| L1 (LoRA Mínimo) | q, v | 8 / 16 | BF16 |  |  |  |  |  |  |  |
| L2 (LoRA Estándar) | q, k, v, o, gate, up, down | 16 / 32 | BF16 |  |  |  |  |  |  |  |
| L3 (LoRA Rango Alto) | q, k, v, o, gate, up, down | 64 / 128 | BF16 |  |  |  |  |  |  |  |
| L4 (QLoRA 4-bit) | q, k, v, o, gate, up, down | 16 / 32 | NF4 (4-bit) |  |  |  |  |  |  |  |

### Sub-tabla de Validación de Fusión (L5 sobre checkpoint L2)

| Configuración | VRAM Inferencia (GB) | Latencia (ms / token) | Throughput (tokens / seg) | Diferencia Máx. Logits | Respuestas Idénticas (%) |
|----|----|----|----|----|----|
| L2 Dinámico (PeftModel) |  |  |  | Base de referencia | 100.0% (Ref) |
| L2 Fusionado (merge_and_unload) |  |  |  |  |  |

## 6. Checklist de Auditoría Humana y Guía de Lectura

### Puntos Críticos de Control Técnico

- **Control del Ratio alpha / r:** Verificar que en todas las corridas se preserve la relación de escala constante (ej. factor de 2.0: 16/8, 32/16, 128/64). Modificar r alterando arbitrariamente alpha altera de facto el learning rate efectivo de la actualización Delta W, invalidando la comparabilidad del barrido.

- **Verificación de Sobrecarga Temporal en QLoRA (L4 vs. L2):** Comprobar que el tiempo por época de L4 sea superior al de L2 en hardware no restringido por VRAM. Si QLoRA reporta un tiempo por época inferior a BF16, el agente probablemente redujo la carga de procesamiento o utilizó batch sizes incompatibles.

- **Evaluación de Rendimientos Decrecientes (L1 -\> L2 vs. L2 -\> L3):** Contrastar el gradiente de mejora en val_set. Típicamente, el salto arquitectónico de intervenir solo atención a incluir módulos MLP (L1 -\> L2) produce un incremento significativo del rendimiento, mientras que cuadruplicar el rango sin cambiar capas (L2 -\> L3) suele presentar una asíntota o saturación en conjuntos de datos medianos.

- **Integridad Numérica en Merge (L5):** Comprobar que el porcentaje de tokens idénticos a temperatura 0 sea superior al 99.9% entre L2 dinámico y L2 fusionado. Una divergencia mayor denota un error en la carga del baseline o problemas de precisión por truncamiento.

### Mis Conclusiones Personales

- *¿Cuándo está justificado computacionalmente cuadruplicar el rango r a 64 en lugar de mantenerse en 16?*

- *¿Qué porcentaje de la mejora observada en la corrida L2 proviene estrictamente de las matrices de proyección del MLP en comparación con la atención expandida?*

- *¿En qué escenarios operativos resulta desfavorable usar QLoRA a pesar de su reducción de huella de memoria?*

- *¿Qué impacto arquitectónico y de latencia introduce mantener un adaptador desacoplado en producción versus servir un checkpoint con pesos fusionados?*
