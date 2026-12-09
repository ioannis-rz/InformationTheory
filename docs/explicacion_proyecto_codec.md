# Compresión de voz con códecs clásicos y neuronales
### Un análisis desde la teoría de la información

**Curso:** Teoría de la Información  
**Alcance:** voz mono a 16 kHz y 16 bits por muestra (referencia sin comprimir de 256 kbps), comparación de cuatro familias de códecs bajo una misma interfaz y las mismas métricas, más un prototipo neuronal entrenado desde cero.

> **Nota sobre el estado del proyecto.** Este documento distingue entre lo que está implementado, lo que se ha medido y lo que todavía no. Las secciones 6 y 7 son explícitas sobre eso, para no presentar como resultado algo que aún es una hipótesis.

---

## 1. Objetivo y pregunta central

**Pregunta:** ¿cuántos bits por segundo hacen falta para representar voz con una calidad e inteligibilidad dadas, y cómo se comparan distintas formas de lograrlo?

Un códec de audio es un punto en el plano **tasa–distorsión**: usa una tasa R (kbps) y produce una distorsión D respecto al original. Este proyecto construye esos puntos para cuatro familias de códecs y los mide con las mismas herramientas.

| Familia | Idea principal | Tipo de tasa que se reporta |
|---|---|---|
| PCM 16 bits, 16 kHz, mono | Referencia sin compresión | 256 kbps (exacta) |
| DPCM | Codificación predictiva + cuantización escalar + codificación de entropía | Real (bytes del archivo) |
| MP3 (FFmpeg, libmp3lame) | Codificación perceptual con transformada | Real (bytes del archivo) |
| EnCodec (Meta, preentrenado) | Autoencoder neuronal + cuantización vectorial residual | Nominal (ancho de banda configurado) |
| Códec neuronal propio | Autoencoder convolucional + cuantización vectorial residual | Real (bitstream propio `.ncodec`) |

---

## 2. Marco teórico

### 2.1 Entropía y codificación de fuente

Para una fuente discreta con distribución `p(x)`, la entropía es

```
H(X) = − Σ p(x) · log2 p(x)      [bits/símbolo]
```

El **teorema de codificación de fuente** de Shannon establece que ningún código sin pérdidas puede usar, en promedio, menos de `H(X)` bits por símbolo, y que existen códigos que se acercan a ese valor. Esto fija el límite para la parte *sin pérdidas* de cualquier códec (por ejemplo, Huffman sobre los residuos de DPCM).

### 2.2 Compresión con pérdida y la función tasa–distorsión

Para voz no se busca recuperar la señal exacta. La **función tasa–distorsión** `R(D)` da la tasa mínima necesaria para no superar una distorsión `D`. No se puede calcular exactamente para voz real, pero da el marco conceptual:

- A mayor tasa, menor distorsión.
- Un buen códec queda por debajo y a la izquierda de otro en el plano (R, D).
- Lo que cuenta como "distorsión" depende de la medida elegida (ver sección 5).

### 2.3 Cuantización escalar, vectorial y residual

- **Escalar:** cada muestra (o residuo) se cuantiza por separado (DPCM).
- **Vectorial (VQ):** un vector se reemplaza por el índice de su entrada más cercana en un *codebook* de `K` entradas, lo que cuesta `log2(K)` bits por vector.
- **Vectorial residual (RVQ):** varias etapas en cascada; cada etapa cuantiza el error que dejó la anterior. Con `N` etapas de `K` entradas el costo es `N · log2(K)` bits por vector, pero la precisión efectiva equivale a un codebook de `K^N` entradas, que sería inviable guardar.

### 2.4 Codificación predictiva (DPCM)

En lugar de cuantizar la muestra, se cuantiza el **residuo de predicción** `e[n] = x[n] − x̂[n]`. Si el predictor es bueno, el residuo tiene menor varianza que la señal, así que se necesitan menos bits para la misma distorsión. El predictor usa la muestra *reconstruida* anterior (lazo cerrado), para que codificador y decodificador permanezcan sincronizados y el error no se acumule.

### 2.5 Codificación de entropía: Huffman y DEFLATE

Tras cuantizar, los símbolos no son equiprobables, así que un código de longitud fija desperdicia bits. **Huffman** asigna códigos más cortos a símbolos frecuentes y queda a menos de 1 bit de la entropía por símbolo. **DEFLATE** (LZ77 + Huffman, de `zlib`) es el compresor estándar y sirve como alternativa de referencia.

### 2.6 Codificación perceptual

MP3 no minimiza el error cuadrático. Aprovecha el **enmascaramiento psicoacústico**: reparte el ruido de cuantización donde el oído no lo percibe. Por eso puede dar buena calidad subjetiva con un SNR modesto, y por eso el SNR es una mala medida para compararlo con otros códecs.

### 2.7 Tasa real, nominal y estimada

Un punto importante de honestidad en los resultados. Cada tasa se etiqueta según cómo se obtuvo:

| Etiqueta | Significado | Códecs |
|---|---|---|
| `actual` | Calculada con los bytes reales del archivo comprimido | DPCM, MP3, neuronal propio |
| `nominal` | Es la configuración del códec; no se genera un bitstream | EnCodec |
| Cota de entropía | Entropía empírica de orden cero de los índices; estimación, no propiedad del códec | Neuronal propio (columna extra) |

---

## 3. Arquitectura del software

Todos los códecs implementan la misma interfaz (`audiocodec/Base.py`), así que el código de evaluación recorre una lista de códecs sin tener un bloque distinto para cada uno.

```
audio (float32, mono, [-1, 1])
        │
   codec.encode(audio, sr)  ──►  EncodedAudio  (payload en bytes, o estado + tasa nominal)
        │
   codec.decode(encoded)    ──►  (audio reconstruido, sr)
        │
   evaluate_codec(...)  ──►  alineación de retardo ─► métricas ─► una fila de tabla
```

- `EncodedAudio` guarda el `payload` (bytes reales) o, si no hay bitstream, una tasa nominal. De ahí salen `size_bytes`, `kbps` y `rate_kind`.
- `Codec.roundtrip` codifica y decodifica midiendo por separado los tiempos de cada mitad.
- `scripts/evaluate.py` produce una tabla por clip y un resumen (media y mediana) por códec.
- Hay pruebas automáticas (`pytest`) de la alineación de retardo, las métricas y el corredor de evaluación.

---

## 4. Los códecs

### 4.1 Referencia: PCM de 16 bits, 16 kHz, mono

La tasa del PCM sin comprimir depende del formato:

```
tasa = frecuencia de muestreo × bits por muestra × canales
```

| Formato | Cálculo | Tasa |
|---|---|---|
| **Este proyecto** (16 kHz, 16 bits, mono) | 16 000 × 16 × 1 | **256 kbps** |
| CD (44.1 kHz, 16 bits, estéreo) | 44 100 × 16 × 2 | 1411 kbps |
| Estudio (48 kHz, 24 bits, estéreo) | 48 000 × 24 × 2 | 2304 kbps |

Los 16 bits por muestra son el estándar; lo que hace más baja la referencia del proyecto es la **frecuencia de muestreo** (16 kHz en lugar de 44.1 kHz) y que el audio es **mono**. A 16 kHz solo se representan frecuencias hasta 8 kHz (teorema de muestreo de Nyquist), suficiente para la inteligibilidad de la voz.

**Todas las razones de compresión del proyecto se calculan contra estos 256 kbps.** El audio de entrada se convierte a mono y 16 kHz antes de evaluar, y la razón usa 2 bytes por muestra. Si se comparara contra un archivo original en otro formato (por ejemplo 44.1 kHz estéreo), las razones serían mucho mayores, pero no sería la misma comparación.

Nota: EnCodec trabaja internamente a 24 kHz; su entrada se remuestrea a esa frecuencia y su salida se devuelve a 16 kHz antes de medir, de modo que todos los códecs se evalúan sobre el mismo formato.

### 4.2 DPCM (predictivo, con pérdida controlada)

- Predictor de primer orden en lazo cerrado, con bloques de 256 muestras.
- Cada bloque guarda su primera muestra y una escala para los residuos cuantizados.
- Se prueban anchos de cuantizador de **2 a 8 bits** y se elige el que deja la tasa real más cerca del objetivo.
- Codificación de entropía de los residuos: **Huffman** propio o **DEFLATE**.
- Formato propio con encabezado, validación estricta al decodificar y detección de datos truncados o sobrantes.

Cota inferior de tasa: con 2 bits por muestra son 32 kbps, más unos 4 kbps de encabezados de bloque (8 bytes por cada 256 muestras), antes de la codificación de entropía. Por eso un objetivo de 16 kbps no se alcanza, y las comparaciones deben hacerse sobre la tasa real.

### 4.3 MP3

Se codifica con `libmp3lame` vía FFmpeg. El payload es el archivo `.mp3` real, así que la tasa es la medida. El par codificador–decodificador introduce un retardo que se compensa en la evaluación (sección 5).

### 4.4 EnCodec (preentrenado)

Modelo de Meta a 24 kHz con RVQ. La tasa se elige entre 1.5, 3, 6, 12 y 24 kbps. Como los códigos se mantienen en memoria y no se escribe un archivo, la tasa se reporta como **nominal**. Se incluye como referencia del estado del arte, no como algo entrenado aquí.

### 4.5 Códec neuronal propio

**Idea:** aprender una transformada (codificador), cuantizarla con pocos bits (RVQ) y aprender a invertirla (decodificador).

```
onda (16 kHz) ─► Encoder ─► latente ─► RVQ ─► índices ─► (bitstream)
                                         │
                                  Decoder ◄── latente cuantizado
```

| Componente | Detalle |
|---|---|
| Encoder | 4 capas convolucionales con paso 2 (reducción de 16×), bloques residuales dilatados, latente de 256 canales, normalización por trama |
| Tasa de tramas | 16 000 / 16 = **1000 tramas por segundo** |
| Cuantizador | RVQ de **2 etapas × 128 entradas** (7 bits por índice) |
| Decoder | Convoluciones transpuestas simétricas, salida `tanh` |
| Entrenamiento del codebook | Actualización por media móvil exponencial (EMA, decay 0.99), reinicio de entradas muertas, inicialización con k-means tras un periodo de calentamiento sin cuantizador, estimador *straight-through* |

**Tasa:**

```
bits por trama = 2 etapas × 7 bits = 14
tasa           = 14 bits × 1000 tramas/s = 14 kbps
```

La tasa medida es ligeramente mayor (≈ 14.4 kbps) por el encabezado del archivo y el relleno hasta completar segmentos de 1 s.

**Bitstream `.ncodec`:** encabezado de 21 bytes (marca `NCOD`, versión, frecuencia de muestreo, número de muestras, etapas, tamaño del codebook, tramas) seguido de los índices empaquetados a 7 bits cada uno. Es un código de **longitud fija**, es decir, no aprovecha la entropía de los índices. La columna "cota de entropía" estima cuánto se podría ahorrar con un codificador de entropía ideal de orden cero.

**Función de pérdida:**

```
L = w_onda · L1(onda) + w_stft · L_STFT_multirresolución + L_codebook + w_commit · L_commit (+ w_mel · L_mel)
```

- `L1(onda)`: error absoluto en el dominio del tiempo.
- `L_STFT`: convergencia espectral y magnitud logarítmica en tres resoluciones de ventana (256, 512 y 1024). Mide magnitudes, no fase.
- `L_commit`: acerca la salida del encoder a las entradas del codebook.
- `L_mel` (opcional): error en escala mel logarítmica. Se implementó y probó, pero sin efecto medible (ver sección 6).

**Datos:** LibriSpeech `dev-clean` (≈ 5.4 horas, ≈ 40 locutores), con partición **disjunta por locutor** (10 % de locutores para validación) para medir generalización a voces no vistas.

### 4.6 Empaquetado de bits desde la teoría de la información

**Principio.** Empaquetar es codificar: asignar a cada símbolo una cadena de bits que el decodificador pueda invertir sin ambigüedad. Tres ideas lo gobiernan.

1. **Límite de entropía.** Para símbolos con distribución `p`, cualquier código decodificable usa en promedio `L̄ ≥ H(X)` bits por símbolo. La **redundancia** `L̄ − H(X)` son bits gastados sin necesidad.
2. **Longitud fija vs variable.**
   - Un código de longitud fija usa `⌈log2 K⌉` bits para un alfabeto de `K` símbolos. Es óptimo solo si los símbolos son (casi) equiprobables.
   - Un código de prefijo de longitud variable, como Huffman, cumple `H ≤ L̄ < H + 1`. Sus longitudes satisfacen la desigualdad de Kraft, `Σ 2^(−l_i) ≤ 1`, y por ser de prefijo se decodifica sin separadores.
3. **Costos que no son entropía:** encabezado, metadatos y relleno hasta el byte. Son casi constantes, así que pesan mucho en archivos cortos y poco en largos.

*Ejemplo ilustrativo (no medido):* cuatro símbolos con probabilidades 1/2, 1/4, 1/8 y 1/8 tienen `H = 1.75` bits. Un código fijo gasta 2 bits; Huffman asigna longitudes 1, 2, 3 y 3, con promedio 1.75 bits, igual a la entropía. Ahorro: 12.5 %.

#### A) Códec clásico: DPCM

```
[ Encabezado: 25 B ][ Metadatos: 8 B por bloque ][ Residuos codificados ]
```

- **Encabezado (25 bytes):** marca `DPCM`, versión, frecuencia de muestreo, número de muestras, tamaño de bloque, bits del cuantizador, tamaño de la zona de residuos y modo de codificación.
- **Metadatos por bloque:** cada bloque de 256 muestras guarda dos `float32` (la escala y la primera muestra). Son 64 bits por 256 muestras, es decir `0.25 bits/muestra ≈ 4 kbps` a 16 kHz. Es un costo fijo que la codificación de entropía no reduce: el precio de adaptar la escala por bloque.
- **Residuos:** uno por muestra, salvo la primera de cada bloque (que va en los metadatos). Se cuantizan con `b` bits (de 2 a 8). Hay tres modos, indicados en el encabezado:

| Modo | Cómo se empaqueta | Idea teórica |
|---|---|---|
| RAW | `b` bits por residuo, seguidos, sin separadores | Longitud fija |
| HUFFMAN | Se envía la tabla de longitudes (1 byte por símbolo, `2^b` bytes) y 4 bytes con el total de bits; los códigos canónicos se reconstruyen a partir de las longitudes | Longitud variable, cercana a `H` |
| DEFLATE | `zlib` sobre el flujo RAW | LZ77 + Huffman |

- **Regla de seguridad:** si el código de entropía no resulta más corto que el RAW, se guarda RAW. Así el empaquetado nunca es peor que la longitud fija (salvo una constante).
- **Por qué ayuda la entropía:** la escala de cada bloque se ajusta a su salto máximo, así que la mayoría de los residuos son pequeños. Eso tiende a concentrar la distribución cerca de cero, con `H < b`, que es lo que Huffman aprovecha. La columna `Entropy compression ratio` mide el cociente entre el tamaño RAW y el codificado.
- **Costo de la tabla:** la tabla de Huffman ocupa `2^b` bytes (256 bytes con `b = 8`), una sobrecarga que solo se amortiza con suficientes muestras.
- **Búsqueda de la tasa:** el codificador prueba `b = 2…8` y se queda con el que deja la **tasa real** más cerca del objetivo.

*MP3, por contraste:* lo empaqueta FFmpeg, no este proyecto. Organiza el flujo en tramas de 1152 muestras, con encabezado, información lateral y valores espectrales codificados con Huffman usando tablas fijas definidas en el estándar, que por eso no se transmiten.

#### B) Códec neuronal: `.ncodec`

```
[ Encabezado: 21 B ][ índices de la etapa 1 (todas las tramas) ][ índices de la etapa 2 (todas las tramas) ]
```

- **Encabezado (21 bytes):** marca `NCOD`, versión, frecuencia de muestreo, número de muestras, número de etapas, tamaño del codebook y número de tramas.
- **Cuerpo:** la matriz `[etapas × tramas]` se aplana por filas y cada índice ocupa **7 bits**, con el bit menos significativo primero. Es un flujo continuo, sin separadores. Solo se rellena al final hasta el byte (de 0 a 7 bits).
- **Decodificación sin separadores:** el decodificador sabe cuántos índices leer porque etapas y tramas están en el encabezado.
- **Tamaño:** `bytes = 21 + ⌈etapas × tramas × 7 / 8⌉`. A 1000 tramas por segundo y 2 etapas son 14 000 bits por segundo.

**Por qué 7 bits es eficiente en el alfabeto.** Con `K = 128 = 2^7`, `⌈log2 K⌉ = 7` exactamente, así que no hay desperdicio por redondeo. Con `K = 100`, por ejemplo, se gastarían 7 bits cuando `log2 100 ≈ 6.64`.

**Dónde sí hay redundancia.** Un código fijo es óptimo solo si los índices son equiprobables. Si algunas entradas del codebook se usan mucho más que otras, `H(índice) < 7` y la redundancia es `7 − H(índice)` bits por índice. El entrenamiento (EMA, reinicio de entradas muertas, inicialización con k-means) busca justamente usar todo el codebook.

**Medición** (modelo cuantizado de la sección 6.4; un clip de entrenamiento de ≈ 6 s, 6000 tramas por etapa):

| Etapa | Entradas usadas | Entrada más frecuente | Entropía H | Perplejidad 2^H | Redundancia 7 − H |
|---|---|---|---|---|---|
| 1 | 128 / 128 | 24.6 % de las tramas | 5.92 bits | 60.6 | 1.08 bits |
| 2 | 128 / 128 | 13.2 % de las tramas | 6.18 bits | 72.5 | 0.82 bits |

- Se usan todas las entradas (no hay colapso del codebook), pero de forma desigual: con uso uniforme cada entrada recibiría el 0.78 % de las tramas, y la más frecuente de la etapa 1 recibe casi una cuarta parte.
- La cota de entropía de orden cero es `5.92 + 6.18 = 12.1 kbps`, un **13.6 % menos** que los 14 kbps de longitud fija.
- Un código Huffman ahorraría como máximo esa fracción, antes de descontar las tablas de longitudes (unos 130 bytes por flujo) y el encabezado.
- No se ha verificado qué tramas concentran la entrada más frecuente. Una hipótesis, sin comprobar, es que son silencios o pausas.
- Es una medición sobre un clip y un modelo poco entrenado, así que sirve como ilustración y no como cifra general.

**Tasa medida mayor que 14 kbps.** La señal se rellena hasta completar segmentos de 1 s y se suma el encabezado. Con `d` segundos de audio:

```
tasa medida = [ 21 + ⌈2 · 7 · 1000 · ⌈d⌉ / 8⌉ ] · 8 / d
```

*Ejemplo ilustrativo (duración hipotética de 5.9 s):* `⌈d⌉ = 6`, hay 84 000 bits de índices, es decir 10 500 bytes más 21 de encabezado, y la tasa medida es `10 521 · 8 / 5.9 ≈ 14.27 kbps`. Cuanto más largo el archivo, más se acerca a 14 kbps.

**Cota de entropía (columna extra de la evaluación).**

```
R_entropía = Σ_etapas H(I_etapa) · tramas / duración
```

- Es la **entropía empírica de orden cero** de cada etapa: lo que lograría un codificador de entropía ideal sin contexto temporal sobre *esa* señal.
- Es una estimación para ese clip, no una propiedad del códec, e ignora el encabezado.
- Si las 128 entradas se usaran de forma uniforme, `H = 7` y no habría ahorro de orden cero. Si se usan pocas (colapso del codebook), `H` baja y la longitud fija desperdicia bits.
- No captura dependencias entre tramas: como `H(I_t | I_{t−1}) ≤ H(I_t)`, un modelo con contexto podría ahorrar más. Según su artículo, EnCodec propone un modelo de lenguaje con ese fin como etapa opcional de codificación de entropía.

#### C) Comparación

| Aspecto | DPCM | Neuronal propio |
|---|---|---|
| Símbolo codificado | Residuo por muestra | Índice de codebook por trama y etapa |
| Código | Variable (Huffman) o DEFLATE, con respaldo a longitud fija | Fijo, 7 bits |
| Distribución esperada | Sesgada hacia cero | Se busca que sea cercana a uniforme (medido: sesgada, perplejidad de 60.6 y 72.5 sobre 128) |
| Encabezado | 25 B | 21 B |
| Metadatos adicionales | 8 B por bloque (≈ 4 kbps) | Ninguno |
| Orden de los bits | Más significativo primero | Menos significativo primero |
| Relleno | Al final del flujo de residuos | Al final del flujo de índices |
| Ahorro posible con entropía | Ya aprovechado | Estimado con la cota de entropía (≈ 13.6 % en la primera medición); no aprovechado |

**Idea central:** el código óptimo se ajusta a la entropía de la fuente. DPCM produce símbolos con distribución sesgada y por eso usa longitud variable; el neuronal está diseñado para producir símbolos aproximadamente uniformes y usa longitud fija. En la primera medición no la logra del todo (entropías de 5.92 y 6.18 bits en lugar de 7), y la teoría cuantifica el desperdicio: unos 1.9 kbps de los 14.

---

## 5. Evaluación

### 5.1 Alineación de retardo

MP3 y otros códecs introducen un retardo de codificación y decodificación. Si no se corrige, el SNR se destruye aunque la calidad sea buena. Se estima el retardo por **correlación cruzada** (búsqueda hasta ±4096 muestras) y se alinean las señales antes de medir. Hay una prueba automática que verifica que se recupera exactamente un retardo conocido.

### 5.2 Métricas

| Métrica | Qué mide | Cómo leerla |
|---|---|---|
| **Tasa (kbps)** y razón vs PCM de 16 bits, 16 kHz, mono (256 kbps) | Costo en bits | Menor es mejor |
| **SNR (dB)** | Fidelidad de la forma de onda muestra a muestra | Mayor es mejor. Exige coincidencia de **fase**; un códec perceptual puede sonar bien con SNR bajo |
| **LSD (dB)** | Diferencia log-espectral media | Menor es mejor. Se puede limitar con un piso para ignorar bandas inaudibles |
| **STOI** (0 a 1) | Inteligibilidad de la voz | Mayor es mejor |
| **PESQ** (≈ 1 a 4.5) | Calidad perceptual de la voz | Mayor es mejor; ≈ 1 es el piso |
| Tiempos de codificación y decodificación | Costo computacional | Los códecs no son comparables en tiempo (implementaciones en Python vs binarios compilados) |

**Advertencia de lectura:** MP3 a 16 kbps muestra un LSD enorme (≈ 32 dB) porque corta las altas frecuencias y esas bandas vacías dominan la medida, aunque su STOI sea de 0.97. Por eso se comparan varias métricas y no solo una.

---

## 6. Resultados

> Todos los resultados vienen de **2 clips** de LibriSpeech y de entrenamientos cortos. Sirven para depurar y entender el sistema, **no** para concluir cuál códec es mejor.

### 6.1 Comparación de códecs (media de 2 clips)

| Códec | Tasa (kbps) | Tipo de tasa | SNR (dB) | STOI | PESQ |
|---|---|---|---|---|---|
| MP3 16k | 16.6 | real | 9.9 | 0.969 | 1.77 |
| MP3 32k | 32.8 | real | 13.8 | 0.993 | 3.20 |
| EnCodec 1.5 | 1.5 | nominal | 2.5 | 0.851 | 1.51 |
| EnCodec 3 | 3.0 | nominal | 4.0 | 0.903 | 2.12 |
| EnCodec 6 | 6.0 | nominal | 5.5 | 0.942 | 2.90 |
| Neuronal propio (checkpoint temprano) | 14.5 | real | 1.2 | 0.615 | 1.06 |

La fila del neuronal corresponde a un modelo apenas entrenado, medido **antes** de los experimentos de la sección 6.2, y no representa su calidad actual. Los resultados de DPCM no están incluidos en esta tabla.

Dos observaciones sí son robustas: (1) EnCodec logra STOI alto con un SNR bajo (5.5 dB a 6 kbps), lo que ilustra que SNR y calidad perceptual no van juntos; (2) a tasa similar, el modelo temprano queda muy por debajo de MP3 y EnCodec.

### 6.2 Diagnóstico del encoder–decoder (sin cuantizador)

Para separar los problemas, se entrenó el modelo **sin cuantizador** sobre clips de entrenamiento y se midió la reconstrucción directa (techo de calidad del par encoder–decoder). Sobre 2 clips:

| Experimento | SNR (dB) | STOI | PESQ |
|---|---|---|---|
| Peso de la pérdida de onda = 1 | −2.1 / −3.5 | 0.795 / 0.789 | 1.26 / 1.35 |
| Peso de la pérdida de onda = 10 | 3.6 / 5.1 | 0.832 / 0.821 | 1.42 / 1.57 |
| Peso 10, 4× más pasos | 4.3 / 6.0 | 0.832 / 0.852 | 1.56 / 1.61 |
| Peso 30 | 3.9 / 5.3 | 0.786 / 0.803 | 1.21 / 1.30 |
| Peso 10, sin normalización del encoder | 4.0 / 5.3 | 0.824 / 0.831 | 1.42 / 1.45 |
| Peso 10, con pérdida mel | 3.5 / 5.2 | 0.811 / 0.829 | 1.39 / 1.52 |

(Cada celda muestra clip 1 / clip 2, reconstrucción directa.)

### 6.3 Lecturas

1. **El peso de la pérdida de onda fue la palanca más fuerte.** Pasar de 1 a 10 subió el SNR unos 6 a 8 dB: con las pérdidas espectrales solas, que miden magnitud y no fase, el modelo ajusta el espectro pero no la forma de onda.
2. **Otros cambios no mostraron efecto claro** dentro del ruido de una sola corrida: más pasos de entrenamiento, quitar la normalización del encoder, y añadir la pérdida mel.
3. **El audio reconstruido resulta inteligible al oído** (apreciación subjetiva del autor, no medida), a pesar de un SNR de solo 3 a 6 dB. Es coherente con 1: se reproduce la envolvente espectral sin reproducir la fase.
4. **En corridas tempranas, el cuantizador no era el cuello de botella:** con un decoder aún malo, la calidad directa y la cuantizada eran casi iguales.

### 6.4 Con cuantizador: una corrida, un clip

Entrenamiento sobre un solo clip de LibriSpeech (≈ 6 s): los primeros 4000 pasos sin cuantizador, luego inicialización con k-means y el resto con cuantización (12 800 pasos en total), con la pérdida mel activa. La comparación usa un recorte de 1 s del mismo clip, que es de entrenamiento.

| Modelo | SNR (dB) | STOI | PESQ |
|---|---|---|---|
| Sin cuantizador (corrida de un clip, 12 800 pasos) | 3.5 | 0.844 | 1.62 |
| Con cuantizador, salida directa del decoder | 1.5 | 0.803 | 1.14 |
| Con cuantizador, **salida cuantizada** | 1.4 | 0.794 | 1.13 |

**Error de cuantización en el espacio latente:** 8.6 % (relativo). El RMS del residuo baja de 1.00 a 0.151 tras la etapa 1 y a 0.083 tras la etapa 2, es decir, la etapa 1 reduce el error unos 16.4 dB y la etapa 2 solo unos 5.1 dB adicionales, un rendimiento decreciente coherente con la cuantización residual.

**Uso del codebook** (6000 tramas por etapa, clip completo): ver la tabla de la sección 4.6 B. Se usan las 128 entradas de ambas etapas, pero de forma desigual.

**Lecturas:**

1. **Cuantizar cuesta poco por sí mismo.** Dentro de este modelo, la salida directa y la cuantizada son casi iguales (STOI 0.803 frente a 0.794), porque el decoder se entrenó con latentes ya cuantizados.
2. **El modelo completo quedó por debajo del entrenado sin cuantizador** (STOI unos 0.05 menos, PESQ unos 0.5 menos). Una interpretación plausible, no probada, es que el presupuesto de 14 bits por trama limita la calidad. No se puede atribuir por completo a eso, porque esta corrida también tuvo la pérdida mel activa y menos pasos efectivos con cuantización. El SNR (1.4 frente a 3.5 dB) entra dentro del ruido de una sola corrida, por lo que el peso del argumento recae en STOI y PESQ.
3. **El uso de las entradas es desigual** y deja una redundancia de 0.8 a 1.1 bits por índice (sección 4.6 B).

Sigue siendo un solo clip de entrenamiento: no dice nada sobre locutores no vistos.

---

## 7. Qué se ha demostrado y qué no

**Implementado y verificado:**
- Interfaz común para cuatro familias de códecs y una evaluación que reporta tasa real o nominal sin confundirlas.
- Formato de bitstream propio (`.ncodec`) con empaquetado a 7 bits y lectura validada.
- Pruebas automáticas de alineación, métricas y corredor de evaluación.
- Un autoencoder convolucional que reconstruye voz inteligible sin cuantizar.
- Una primera medición con cuantizador sobre un clip: calidad, error de cuantización por etapa y uso del codebook (sección 6.4).

**Aún sin medir (no afirmar como resultado):**
- La calidad del códec neuronal **con cuantizador** con un entrenamiento real (hay una primera medición sobre un solo clip, sección 6.4).
- La redundancia **temporal** de los índices: la cota de entropía usada es de orden cero y no mide la dependencia entre tramas consecutivas.
- El desempeño sobre **locutores no vistos**; todos los diagnósticos usaron clips de entrenamiento.
- La comparación a **igual tasa** entre los cuatro códecs con modelos entrenados.
- Los resultados de DPCM en la tabla comparativa.

---

## 8. Trabajo futuro

1. **Repetir la prueba del cuantizador con entrenamiento real.** La primera medición (sección 6.4) usó un solo clip; falta medir calidad y uso del codebook con locutores no vistos.
2. **Entrenamiento real** con la partición por locutor y evaluación sobre clips completos de locutores no vistos.
3. **Reasignación de la tasa**, motivada directamente por la teoría:
   - Bajar la tasa de tramas de 1000 a unas 100 por segundo.
   - Usar más etapas y codebooks más grandes, por ejemplo 6 etapas × 1024 entradas: `6 × 10 bits × 100 tramas/s = 6 kbps`, comparable con EnCodec a 6 kbps.
   - Esto exige generalizar el empaquetado del bitstream, hoy fijo en 7 bits por índice.
4. **Codificación de entropía de los índices.** Hoy se usa longitud fija. En la primera medición la cota de orden cero es 12.1 kbps frente a 14 kbps (≈ 13.6 % menos), un ahorro moderado comparado con rediseñar la tasa de tramas. Falta medir la entropía condicional `H(I_t | I_{t−1})`, que captura la dependencia entre tramas y podría ser menor.
5. **Pérdidas perceptuales adicionales**, como un discriminador con *feature matching*, que es lo que usan los códecs neuronales modernos para mejorar la nitidez.

---

## 9. Preguntas probables y respuestas

**¿Por qué el códec neuronal todavía no supera a MP3 o EnCodec?**  
Porque el modelo es pequeño, se ha entrenado muy poco y con pocos datos (≈ 5 horas frente a cientos de horas de EnCodec), y su asignación de bits no está optimizada: 14 kbps con 1000 tramas por segundo es mucho más que los 6 kbps de EnCodec. El proyecto aún no pretende demostrar que lo supera.

**¿Por qué el SNR es bajo si el audio se entiende?**  
El SNR exige que la forma de onda coincida muestra a muestra, incluyendo la fase. Las pérdidas espectrales solo imponen magnitudes. Se puede reproducir bien la envolvente espectral, que es lo que lleva el contenido fonético, con una fase distinta. Por eso se reportan también STOI y PESQ.

**¿Cómo se calcula la tasa del neuronal?**  
`etapas × bits por índice × tramas por segundo = 2 × 7 × 1000 = 14 kbps`, más el encabezado, medido sobre el archivo real.

**¿Qué relación tiene con el límite de Shannon?**  
El código de índices es de longitud fija, así que no alcanza el límite de entropía de esos símbolos. La cota de entropía de orden cero estima ese margen para una señal concreta. No es `R(D)`: calcular la función tasa–distorsión real de voz no es posible en forma cerrada.

**¿Por qué RVQ y no un solo codebook grande?**  
Representar 14 bits por trama con un solo codebook requeriría `2^14 = 16 384` entradas de 256 dimensiones. Con 2 etapas de 128 entradas, el costo en memoria y en búsqueda es lineal en el número de etapas y la precisión efectiva es la de `128² = 16 384` combinaciones.

**¿Por qué DPCM usa lazo cerrado?**  
Si el predictor usara la señal original, el decodificador (que solo tiene la reconstruida) divergiría del codificador y el error se acumularía. Con la muestra reconstruida anterior ambos calculan lo mismo.

**¿Por qué la tasa de EnCodec se llama "nominal"?**  
Porque en este proyecto sus códigos no se guardan en un archivo; se reporta el ancho de banda configurado, y esa diferencia queda etiquetada en las tablas.

**¿Por qué se parte por locutor y no por clip?**  
Para medir generalización a voces no vistas. Si el mismo locutor aparece en entrenamiento y validación, la validación sobreestima la calidad.

**¿Por qué el neuronal empaqueta con 7 bits fijos y DPCM con Huffman?**  
Porque la forma de la distribución es distinta. Los residuos de DPCM se concentran cerca de cero, así que un código de longitud variable ahorra bits. Los índices del neuronal se diseñan para usar todo el codebook de 128 entradas; si se usaran por igual, 7 bits coincidirían con la entropía. En la primera medición (un clip, modelo poco entrenado) la distribución resultó sesgada: entropías de 5.92 y 6.18 bits en lugar de 7, es decir, una cota de 12.1 kbps frente a 14 kbps. La longitud fija desperdicia entonces entre 0.8 y 1.1 bits por índice, y codificar los índices con Huffman es una mejora posible.

---

## 10. Guion sugerido (≈ 10 minutos)

| Min | Contenido |
|---|---|
| 0–1 | Pregunta central y el plano tasa–distorsión |
| 1–3 | Teoría: entropía, cuantización, predicción, codificación de entropía, codificación perceptual |
| 3–4 | Arquitectura: interfaz común y tasa real vs nominal |
| 4–6 | Los cuatro códecs; detalle del neuronal y cómo sale su tasa de 14 kbps |
| 6–7 | Métricas y por qué el SNR engaña |
| 7–9 | Resultados y diagnósticos (sección 6), con la advertencia de que son pocos clips |
| 9–10 | Qué falta (sección 7) y trabajo futuro (sección 8) |

**Mensaje final sugerido:** el proyecto construye la infraestructura para comparar códecs en términos de tasa y distorsión con medidas honestas, y un prototipo neuronal cuya reconstrucción sin cuantizar ya es inteligible. El siguiente paso es medir el efecto de la cuantización y la generalización a locutores no vistos.
