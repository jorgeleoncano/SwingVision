# SwingVision ⛳📷

**Proyecto final de Visión por Ordenador I (Comillas ICAI)** · Jorge León Cano · Alejandro Royo-Villanova

> En el repositorio están el código, la calibración, la referencia y los resultados. Los vídeos originales de la referencia y de la escena vacía no están, por su tamaño.

SwingVision está pensado para repetir siempre tu mejor swing de golf. El jugador guarda sus mejores swings como referencia, y el programa compara cada swing nuevo con ellos y le dice en qué se ha salido. Las tolerancias salen de lo que varían sus propios swings y se ajustan en `config.py`. Usa solo visión clásica (OpenCV), con el móvil grabando los swings y el portátil para las tarjetas y la demostración en directo.

## Cómo funciona

1. **Calibración** (*offline*): tablero de ajedrez, como en la Práctica 2. Se calibran las dos cámaras: la del móvil, que graba los swings (RMS 0,515 px), y la del portátil, que lee las tarjetas y hace el directo (RMS 0,351 px). Cada imagen se corrige con la calibración de la cámara de la que viene, que se sabe por su tamaño.
2. **Sistema de seguridad**: el jugador enseña cuatro tarjetas, cada una con una forma oscura impresa en papel blanco: triángulo, cuadrado, pentágono y hexágono. Las formas se buscan por sus bordes (Canny): cada región cerrada por bordes y más oscura que lo que tiene alrededor es una candidata. Así no hace falta saber cómo de oscura sale la tinta: una impresión gris delante de una pared gris se detecta igual que una negra. El borde exacto se pone donde el brillo está a medio camino entre la tinta y el papel, el contorno se aproxima por un polígono y se cuentan sus lados. Además tiene que ser una forma rellena, regular, sin color y con papel blanco alrededor. Una tarjeta se acepta con 4 imágenes seguidas iguales y se puede cambiar por la siguiente sin esperar. Si la secuencia es su código, entra.
3. **Segmentación**: se resta el fondo (la escena vacía) para obtener la silueta del jugador. Se corrige el parpadeo de la luz, que aparece al grabar a cámara lenta, y se quitan las sombras.
4. **Tracker**: sigue tres marcas de color, `head` (cabeza), `grip` (manos) y `club` (cabeza del palo), con *bounding boxes* y un filtro de Kalman para cada una. En la cancha son pegatinas en la nariz, el guante y el palo; en el laboratorio, unas gafas fosforito y una cinta en el grip. Cuando la cabeza del palo se sale de la imagen, el ángulo del palo se mide con la varilla (Canny + Hough).
5. **Posiciones P**: encuentra P1 (address), P2, P4 (cima), P6 y P7 (impacto) a partir de las trayectorias.
6. **Comparación**: cada medida se compara con la referencia y se marca como *bien*, *a mejorar* o *mal*. Da una nota de 0 a 10, tres prioridades y dónde empieza el fallo.
7. **Salida de vídeo**: con los FPS. Al acabar el swing: silueta de la referencia sobre el jugador en cada P, imagen estroboscópica y curva de velocidad de la bajada.

El sistema tiene dos modos, que usan el mismo tracker, las mismas medidas y la misma referencia:

- **En directo**: la cámara ve al jugador hacer un swing lento y todo se procesa mientras entra la imagen. Cada posición P se encuentra en el momento en que el jugador pasa por ella y se compara con la referencia. Al terminar da la nota de las posiciones. No mide velocidades ni tempo, porque el swing es lento.
- **Swing grabado**: un swing a velocidad real grabado a cámara lenta. Es el análisis completo, con el tempo y las velocidades.

## Estructura

```bash
.
├── README.md
├── requirements.txt
├── src
│   ├── test.py                  # comprobación de la cámara (material del proyecto)
│   ├── config.py                # TODOS los parámetros: códigos, colores, umbrales, tolerancias y pesos de la nota
│   ├── utils.py                 # funciones de las prácticas (show_images, read_video, draw_lines...)
│   ├── calibration.py           # calibración y corrección de la distorsión
│   ├── security.py              # detector de formas y decodificador de secuencias
│   ├── swing.py                 # segmentación, tracker, posiciones P y medidas
│   ├── comparison.py            # referencia, comparación, nota y salida de vídeo
│   ├── main.py                  # el sistema completo
│   ├── extract_calibration.py   # saca las imágenes del tablero de un vídeo, para la calibración
│   ├── capture_images.py        # lo mismo, con una cámara en directo
│   ├── record_board.py          # graba el tablero con la cámara del portátil
│   ├── calibrate_webcam.py      # calibra la cámara del portátil con esa grabación
│   ├── register_reference.py    # paso offline: crea la referencia y la comprueba
│   ├── evaluate_players.py      # analiza los vídeos de cada jugador y saca la tabla de notas
│   ├── test_security.py         # prueba solo la seguridad y enseña lo que mide el detector
│   ├── test_colors.py           # prueba y ajusta los colores de las marcas
│   ├── test_fps.py              # mide cuántas imágenes por segundo llegan de cada cámara
│   ├── partA_calibration.ipynb  # calibración paso a paso (offline)
│   ├── partB_security.ipynb     # sistema de seguridad paso a paso
│   └── partC_swing.ipynb        # sistema propuesto paso a paso
├── data
│   ├── calibration              # imágenes del tablero (cámara del móvil)
│   ├── calibration_webcam       # vídeo e imágenes del tablero (cámara del portátil)
│   ├── cards                    # tarjetas del sistema de seguridad
│   └── videos
│       ├── empty.mov            # la escena vacía, grabada desde el mismo sitio que los swings
│       ├── reference            # swings del jugador de referencia
│       └── player               # swings a analizar, una carpeta por jugador
└── results                      # calibración, fondos, referencia y resultados de cada jugador
```

## Cómo se usa

Todo se ejecuta desde la carpeta `src`. Los resultados están sacados con `opencv-python` 4.8.0.76, la versión de `requirements.txt`. Con la 5.0.0 en Windows salen los mismos; con la 5.1.0 en Linux la nota del jugador con experiencia sale 6,5 en vez de 6,9.

```bash
pip install -r requirements.txt
cd src

# 1. Calibración (una vez): vídeo del tablero en data/calibration/calibration.mov
python extract_calibration.py      # y después ejecutar partA_calibration.ipynb
#    Cámara del portátil: se graba el tablero 40 s y se calibra (tablero de WEBCAM_PATTERN_SIZE)
python record_board.py
python calibrate_webcam.py

# 2. Referencia (una vez): los swings se indican en REFERENCE_SWINGS, dentro del script
python register_reference.py

# 3. Tabla de notas de los jugadores: los vídeos se indican en PLAYER_SWINGS, dentro del script
python evaluate_players.py

# 4. Sistema completo: tarjetas y análisis del swing grabado
python main.py
```

`main.py` tiene dos partes seguidas, las tarjetas y el swing grabado. Con `LIVE_MODE = True` (en `config.py`) se añade entre las dos el modo en directo:

1. **Tarjetas**: el jugador enseña su código a la cámara. `r` borra la secuencia.
2. **Directo**: con la escena vacía se pulsa `b` para capturar el fondo. El jugador se coloca en el address y se queda quieto hasta que aparece P1. Si el address es como el de la referencia, el programa avisa: "Address correcto: empieza el swing despacio". Después hace el swing despacio. `r` empieza otro swing y `q` termina esta parte.
   El directo tiene su propia referencia, en `results/reference/live_reference.json`. La que va en el proyecto es un swing de Jorge a velocidad real, grabado en el laboratorio a cámara lenta con las marcas rosas. Al terminar un swing, `g` lo añade a la referencia y `x` la borra; `LIVE_REFERENCE_SWINGS` dice cuántos swings hacen falta para empezar a valorar (1). La referencia y el jugador tienen que verse con las mismas marcas y a la misma velocidad: para valorar swings lentos hechos delante de la cámara hay que borrarla y guardar swings lentos, porque un swing lento no pasa por las mismas posiciones que uno a velocidad real.
   El directo enseña también la velocidad de la cabeza del palo, en m/s. La escala sale del propio palo: en el address se mide en píxeles la distancia entre la marca de las manos y la del palo, y su distancia real está en `LIVE_MARKER_DISTANCE` (0,51 m en un pitching wedge de 90,81 cm con nuestras cintas; con otro palo u otras marcas hay que cambiarla, y con `None` no se enseña). Al terminar el swing sale la velocidad máxima de la bajada. Si la marca del palo deja de verse unas imágenes (cerca del impacto se emborrona), la velocidad de ese tramo es la media, medida en línea recta desde donde deja de verse hasta donde vuelve a verse. Si en vez de la cámara se pasa un vídeo guardado a cámara lenta, en `TIME_STRETCH` se indica cuántas veces va más lento para que la velocidad sea la real. En ese caso el swing es a velocidad real, así que la velocidad del palo también cuenta para la nota, con el mismo peso que en el swing grabado, y al terminar sale "Nota del swing" en vez de "Nota de las posiciones".
3. **Swing grabado**: se analiza completo el vídeo a cámara lenta que está en `SWING_VIDEO` (en `config.py`). Por defecto es el del jugador con experiencia.

La cámara se elige con `CAMERA_INDEX` y las marcas del modo en directo con `LIVE_MARKERS`. Para guardar la sesión completa en vídeo (la ventana tal como se ve, con los FPS) se ejecuta `python main.py demo.avi`, o se pone el nombre del archivo en `RECORD_FILE`.

Los códigos de los jugadores, los colores de las marcas, las tolerancias (`K_VERDE`, `K_ROJO`, `TOL_MIN`) y los pesos de la nota también se cambian en `config.py`.

## Montaje

- iPhone fijo, de frente al jugador, grabando a cámara lenta (240 fps). No puede moverse entre un vídeo y otro.
- Un vídeo corto de la escena vacía desde el mismo sitio.
- Tres marcas: `head`, `grip` y `club`. En la cancha, pegatinas en la nariz, el guante y la cabeza del palo, de tres colores distintos o las tres del mismo color. En el laboratorio, unas gafas fosforito y cinta, todo en rosa.
- La referencia y los jugadores se graban con el mismo montaje.
- Si un vídeo se guarda con el efecto de cámara lenta aplicado, se indica en `TIME_STRETCH` (en `config.py`) cuántas veces va más lento.
- En el modo en directo la cabeza se marca con unas gafas cubiertas con el mismo color que las otras dos marcas. El tracker une los trozos que se ven de las gafas en un solo marcador, y el address solo se acepta cuando las tres marcas están en columna.
- Las manos y la cabeza del palo llevan una marca del mismo color. Para no confundirlas, las manos se buscan más cerca que la longitud del palo de donde estaban, y una marca perdida solo se vuelve a coger cuando está claro cuál de las dos es. Aun así, si las dos se pierden a la vez más de un segundo, puede tardar en recuperarlas: las marcas tienen que ser grandes.
- El detector de tarjetas usaba un umbral fijo para la tinta (más oscura que 110 sobre 255). Con la impresora de casa la forma sale gris (115) y la pared de detrás también (110), así que no se detectaba ninguna. Ahora solo cuenta el contraste con el papel de alrededor (brillo de la forma / brillo del papel menor que 0,7; medido: 0,58 con esa impresión gris).
- Cuando la marca del palo se pierde y se vuelve a buscar, solo vale una mancha que esté en una dirección a la que el palo haya podido girar desde la última vez que se vio su ángulo (`MAX_ANGLE_STEP` por imagen). En una prueba en casa la marca se perdió una imagen y el programa cogió otro trozo de cinta que había junto a las manos: el palo saltó de -135 a 61 grados y salió un P2 falso.
- En directo el swing va demasiado rápido para la cámara si el palo gira más de 30 grados entre dos imágenes seguidas (con las marcas del mismo color), o si no se ven ni las manos ni la marca del palo durante más de 0,7 segundos: se avisa y no se valora ni se puede guardar como referencia. Si lo que pasa es que el jugador se va del address sin hacer el swing, el address se vuelve a buscar sin avisar.
- En lo alto de la subida las manos pueden quedar tapadas por la cabeza (o tan cerca de las gafas, que son del mismo color, que no se distinguen de ellas). No es un swing rápido: mientras se siga viendo la marca del palo el swing continúa, y la cima (P4) es el punto más alto en el que se vieron las manos.
- De frente, el palo se ve más corto cuando gira hacia la cámara o hacia atrás (medido en el laboratorio: hasta la mitad). En directo la marca del palo se acepta desde 0,35 hasta 1,3 veces la distancia a las manos que tenía en el address (`LIVE_CLUB_LENGTH_RANGE`).
- La cinta rosa del palo se ve muy pálida cuando se mueve o cuando no le da la luz de frente (mismo tono, saturación de 24 a 31 sobre 255), así que el rosa del directo se acepta desde una saturación de 25 (`LIVE_PINK`).
- En el address la marca del palo es la más baja de la columna. Si el palo lleva más trozos de cinta (uno que las manos no tapan del todo), no se confunden con ella. Hasta que el palo sube (P2), si se pierde una marca el address se vuelve a buscar.
- Si en el impacto no se ve la marca del palo (es el momento más rápido), el impacto sale como "no visible" y no se compara. Se probó a usar la imagen en la que las manos vuelven a su sitio del address, pero eso pasa un poco antes del impacto y bajaba la nota de los propios swings de referencia (de 10 a 8,2).
- Las líneas que pasan por las manos en la dirección del pecho son los brazos y no la varilla: en directo no se usan para medir el ángulo del palo.
- La eliminación de sombras solo se usa con los vídeos de la cancha. En interior, la ropa clara delante de una pared blanca es un poco más oscura que la pared y del mismo color, igual que una sombra, y se borraba casi todo el cuerpo.
- En directo se guarda en `results/<usuario>/directo.avi` lo que ve la cámara, sin dibujos, para poder repetir una sesión.
- En el modo en directo las tres marcas son de color rosa fosforito y se buscan por su color en toda la imagen, no solo donde la imagen cambia respecto al fondo. Así se siguen encontrando delante de una pared blanca, donde la cámara las ve mucho más pálidas. Solo se descartan las zonas donde el fondo ya es rosa, así que no puede haber nada más de ese color moviéndose en la imagen.
- Para el modo en directo: una cámara fija conectada al portátil, de frente al jugador y con el cuerpo entero y el palo dentro de la imagen. El swing tiene que durar unos 6 u 8 segundos.

## Nota

Cada medida se compara con la media de la referencia. La tolerancia sale de lo que varían tus swings de referencia (`K_VERDE` desviaciones), con un mínimo para cada tipo de medida (`TOL_MIN`), así que se puede hacer más o menos exigente. Dentro de la tolerancia da 1 punto, y cuanto más se aleja, menos puntos; un error muy grande resta. La nota es la media de los puntos con pesos: la cima del swing (P4), el giro del palo y las velocidades pesan el triple, y las dos medidas que salen de la silueta pesan la mitad. El address (P1) no cuenta para la nota, porque colocarse bien lo hace cualquiera: sus medidas se enseñan, pero con peso 0 (`POSITION_WEIGHTS` en `config.py`). Se aprueba con un 5.

## Resultados

La idea es la regularidad: la referencia son tus mejores swings, y aquí son cuatro swings de Jorge en la cancha. Para comprobarla, cada uno se compara con una referencia hecha con los otros tres: los cuatro sacan un 10, porque en la cima el giro del palo solo varía ±3° y la velocidad del palo ±1,3 m/s. Para ver qué dice el programa cuando un swing se sale de la referencia, se comparan con ella los swings de otros dos jugadores, grabados igual:

| Swing | Nota | Velocidad del palo | Giro del palo en P4 |
|---|---|---|---|
| Referencia (cada swing frente a los otros tres) | 10.0 | 34.0 m/s | 229° |
| Con experiencia: se sale un poco | 6.9 | 26.6 m/s | 256° |
| Alex, sin experiencia: se sale mucho | 3.4 | 21.8 m/s | 154° |

En los dos casos el programa dice qué mejorar: en qué posición y en qué medida se sale el swing, cuánto, y dónde empieza a salirse.

El modo en directo también se ha probado con dos vídeos grabados en el laboratorio, con las gafas y las cintas rosas, pasados por el programa a 12 imágenes por segundo como si fueran la cámara:

| Vídeo | Swings | Resultado | Marcas vistas (cabeza / manos / palo) |
|---|---|---|---|
| Swings lentos | 5 (de dos jugadores) | Las 5 posiciones en los cinco | 95-97 % / 87-99 % / 91-96 % |
| Swings a cámara lenta | 4 (de dos jugadores) | Las 5 posiciones en tres; en el otro el impacto sale "no visible" | 100 % / 92 % / 96 % |
| Swings a velocidad real | 4 | Aviso de "demasiado rápido" en los cuatro | - |

Las manos no se ven cuando pasan por detrás de la cabeza en lo alto de la subida, y la marca del palo no se ve en el impacto de un swing a velocidad real, porque sale movida y casi transparente.

## Limitaciones

- De los dos jugadores hay un solo swing de cada uno, y los pesos de la nota se han ajustado con ellos. Harían falta más swings para confirmar los resultados.
- La nota mide cuánto se parece un swing al de la referencia, no si es un buen swing.
- La inclinación y el desplazamiento del cuerpo salen de la silueta y son las medidas menos exactas, sobre todo con ropa del color del fondo.
- La cabeza del palo se sale de la imagen en parte de la subida. En esos frames el ángulo del palo se mide con la varilla.
- La escala en metros se ha sacado del diámetro de la bola (42.67 mm), con un error de alrededor del 6 %.
- La calibración se hizo con el tablero a medio metro de la cámara, y el jugador está a varios metros.
- En directo llegan unas 30 imágenes por segundo y el programa procesa unas 20 (se ve en pantalla), así que solo sirve para un swing lento. Si el jugador va rápido el palo se pierde y el programa avisa. El impacto es la posición que más se pierde.
- La velocidad del palo en directo tiene un error de alrededor del 10 %: la escala sale de la longitud del palo en el address, que no está del todo en el plano de la imagen, y el movimiento hacia la cámara no se ve. En un swing a velocidad real la marca del palo deja de verse cerca del impacto: lo que sale ahí es la media de ese tramo en línea recta, que es menor que la velocidad en el impacto.
- Después del impacto el seguimiento deja de ser fiable: en el final del swing las marcas se cruzan y el programa puede confundirlas. No afecta a la nota, porque todas las medidas se toman hasta el impacto. Por eso `main.py` corta el vídeo del swing grabado poco después del impacto (`SWING_WINDOW`, en `config.py`).
- La calibración de la cámara del portátil no cubre bien el tercio de arriba de la imagen: el tablero no llegó a ponerse ahí. La distorsión de esa cámara es pequeña (como mucho 7 px en una esquina), así que el efecto es pequeño.
- En directo, si se compara con la referencia de la cancha, que se grabó con otra cámara, desde otro sitio y a velocidad real, las medidas no son del todo comparables. Por eso el directo tiene su propia referencia de swings lentos.
