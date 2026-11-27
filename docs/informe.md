# Informe del miniproyecto 2

Todas las cifras de este informe salen de `python miniproyecto.py`, y las
figuras son las que ese guion deja en `figuras/`. Las tablas auxiliares
(`semillas.csv`, `errores_por_mes.csv` y `rmse_por_origen.csv`) quedan en
`resultados/` junto a `metricas.csv`. Las cifras son las de la acción de
GitHub, que corre el guion en Linux con CPU en unos 100 segundos, y los
archivos de `figuras/` y `resultados/` son los que deja esa corrida. En macOS
el Random Forest y las redes cambian en los decimales (por ejemplo, el RMSE
del bosque sale 133,08 en lugar de 132,47); las conclusiones no cambian.

## 1. La serie y el modelo a superar

La serie es la misma del miniproyecto 1: ventas mensuales de las licorerías
de Estados Unidos (cerveza, vino y licor, NAICS 4453), en millones de dólares
corrientes y sin ajuste estacional, publicada por el U.S. Census Bureau y
distribuida por FRED con el código `MRTSSM4453USN`. Va de enero de 1992 a
agosto de 2026, 416 meses sin huecos. La ficha está en `datos/README.md`.

`preparar` es la del miniproyecto 1. Interpola los huecos (no hay) y cambia
por $\tilde y_t = T_t + S_t$ de una STL robusta los meses de la pandemia,
entre 2020-03 y 2021-12, cuyo residuo pasa de tres desviaciones. Son siete:
2020-05, 2020-07, 2020-08, 2020-09, 2020-10, 2021-01 y 2021-04. Los 24 meses
del *backtest* quedan como vienen.

![La serie](../figuras/serie.png)

El mejor modelo del miniproyecto 1 fue el
SARIMAX(1,1,1)(1,1,1)$_{12}$ con dos variables de calendario: $v_t$, el
número de viernes y sábados del mes, y $f_t$, el número de festivos
federales. Se ajusta sobre la serie en miles de millones
(`ESCALA = 1000`):

$$y_t = \beta_1 v_t + \beta_2 f_t + \eta_t,\qquad
(1-\phi_1 B)(1-\Phi_1 B^{12})(1-B)(1-B^{12})\,\eta_t = (1+\theta_1 B)(1+\Theta_1 B^{12})\,\varepsilon_t .$$

En el último origen del *backtest* (datos hasta 2025-08) el guion imprime
$\hat\beta_1 = 0{,}0452$ (45 millones por cada viernes o sábado de más),
$\hat\beta_2 = 0{,}0104$, $\hat\phi_1 = -0{,}203$, $\hat\theta_1 = -0{,}469$,
$\hat\Phi_1 = 0{,}098$, $\hat\Theta_1 = -0{,}413$ y $\hat\sigma^2 = 0{,}0077$.
Son siete parámetros.

Al traerlo cambiamos una cosa. En el miniproyecto 1 los festivos salían del
paquete `holidays`, que no está entre las bibliotecas permitidas. Ahora
`festivos_federales` los calcula con sus reglas (fechas fijas con su día
observado, y los lunes y jueves que fija la ley) y da las mismas fechas que
ese paquete entre 1992 y 2027. Las métricas en este *backtest* son:

| Modelo | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| estacional ingenuo | 178,38 | 144,89 | 2,55 |
| SARIMAX(1,1,1)(1,1,1)$_{12}$ + calendario | 121,79 | 98,38 | 1,78 |

El MAE y el MAPE coinciden con los del miniproyecto 1. El RMSE sale 121,79
en lugar de 121,80, la misma diferencia que ya anotamos en el miniproyecto 1
entre macOS y la acción de GitHub (Linux). Esta vez sale 121,79 en los dos
sistemas. Lo más probable es que venga de las bibliotecas, que cambiaron de
versión (`statsmodels` 0.14.6 a 0.15.0, y también `numpy`, `pandas` y
`scipy`): los festivos son las mismas fechas, así que la entrada del modelo
no cambió. Las versiones nuevas quedan fijas en `requirements.txt`.

Queda un límite que viene del miniproyecto 1: la STL que define los
atípicos de 2020-2021 y el valor con que se reemplazan se calcula con los
416 meses, incluidos los 24 del *backtest*. Los meses cambiados están casi
tres años antes del primer origen y los meses de prueba no se tocan.

En el miniproyecto 1, Ljung-Box ya rechazaba que los residuos del SARIMAX
con toda la serie fueran ruido blanco ($Q(12) = 53{,}5$ y $Q(24) = 84{,}9$).
Este guion repite la prueba solo con los meses anteriores al *backtest*: los
residuos tienen una desviación de 86 millones, $Q(12) = 38{,}0$ y
$Q(24) = 57{,}4$, con valor p de 0,000 en ambos. Al SARIMAX le queda
estructura sin modelar, y eso guía la elección de la tercera red en la
parte 4.

## 2. La tabla supervisada

El objetivo es la diferencia con el mismo mes del año anterior, en miles de
millones: $z_t = (y_t - y_{t-12})/1000$ (`OBJETIVO = "dif12"`). Cada fila
$t$ tiene 16 columnas:

- los rezagos $z_{t-k}$, $k = 1,\dots,12$, hechos con `shift(k)`;
- el mes del año, $m_t \in \{1,\dots,12\}$;
- la media de los tres meses anteriores,
  $\bar z^{(3)}_t = \tfrac{1}{3}(z_{t-1}+z_{t-2}+z_{t-3})$, que en código es
  `z.shift(1).rolling(3).mean()`;
- la desviación estándar de los doce meses anteriores,
  $s^{(12)}_t = \operatorname{sd}(z_{t-1},\dots,z_{t-12})$, con
  `z.shift(1).rolling(12).std()`;
- la diferencia de viernes y sábados frente al año anterior,
  $\Delta v_t = v_t - v_{t-12}$.

La última columna la agregamos por lo que aprendimos en el miniproyecto 1:
la exógena bajó el RMSE del SARIMA de 141,19 a 121,80. Sale del calendario,
así que se conoce antes de que empiece el mes y no es fuga. Con la
diferencia como objetivo, lo que cuenta es si el mes trae más o menos
viernes y sábados que el mismo mes del año anterior. Con toda la serie
quedan 392 filas completas; las 24 primeras no tienen sus rezagos, porque
$z$ empieza en el mes 13 y los rezagos piden doce meses más.

### Por qué la diferencia

En el miniproyecto 1 la tendencia de la STL crecía 3,4
veces entre 1992 y 2026, con un salto de nivel en 2020. KNN y los árboles responden con promedios de
filas que ya vieron, así que sobre el nivel no pueden pasar del rango del
entrenamiento. Sobre la diferencia heredan el nivel del año anterior y
aprenden solo el cambio. Lo comprobamos sin tocar el *backtest*:
`comparar_objetivos` entrena hasta 2023-08 y pronostica, en modo recursivo,
de 2023-09 a 2024-08.

| Modelo | RMSE sobre el nivel | RMSE sobre la diferencia |
|---|---|---|
| KNN | 399,6 | 231,2 |
| Random Forest | 281,0 | 200,1 |

KNN sobre el nivel nunca pronostica más de 6.721 millones, aunque diciembre
de 2023 vendió 7.819. Con la diferencia llega a 7.994. Las dos pruebas usan
solo meses anteriores al primer origen.

### La prueba de que ninguna fila ve su mes

`comprobar_sin_fuga` altera
uno por uno los 416 meses de la serie (le suma 1.000 millones a cada uno),
vuelve a armar la tabla y exige que la fila de ese mes quede idéntica. Si
cambia, lanza `AssertionError`. También cuenta cuántas veces cambia la fila
del mes siguiente, para comprobar que el dato alterado sí llega como
rezago. El guion imprime:

```
416 meses alterados uno por uno: ninguna fila cambió con su propio mes;
la fila del mes siguiente cambió en 403 de 415
```

Las 12 que no cambian son filas del primer año, donde $z$ todavía es NaN.
Como control, la misma prueba aplicada a una tabla con la media móvil sin
`shift(1)` detecta que alterar 2024-08 cambia su propia fila en la columna
`media_3`.

### Pronóstico recursivo y escaladores

El modelo se entrena para un mes adelante. Para
pronosticar 12, `recursivo` agrega el mes siguiente como NaN, arma su fila,
pronostica $\hat z_{t+1}$, lo devuelve al nivel con
$\hat y_{t+1} = y_{t-11} + 1000\,\hat z_{t+1}$ y lo escribe en la serie como
si fuera dato. En el segundo paso, `rezago_1` es el $\hat z_{t+1}$ del
primero, y así hasta el mes 12. Desde el mes 13 el término $y_{t-11}$ ya es
un pronóstico, pero con $h = 12$ siempre es un valor observado.

En KNN y SVR el `StandardScaler` vive dentro de
`make_pipeline`, y la clase `Red` calcula la media y la desviación en su
`fit`. `con_tabla` crea un modelo nuevo y lo ajusta con la tabla del
entrenamiento de cada origen, así que ningún escalador ve un mes posterior
al origen.

## 3. Aprendizaje automático

Las rejillas se eligen con la tabla de los meses anteriores al *backtest*:
368 filas, de 1994-01 a 2024-08. La validación es
`TimeSeriesSplit(n_splits=5, test_size=12)`: cinco pliegues que crecen, cada
uno valida 12 meses seguidos y entrena con todos los anteriores. El primero
entrena con 308 filas (1994-01 a 2019-08) y valida 2019-09 a 2020-08; el
último entrena con 356 y valida 2023-09 a 2024-08. `GridSearchCV` ordena las
combinaciones por RMSE medio de validación. Ninguno de los 24 meses del
*backtest* entra en la elección; si entrara, la prueba se volvería
validación y su error dejaría de medir el pronóstico de meses nuevos.

| Modelo | Rejilla | Elegido | RMSE de validación (millones) | Peor combinación |
|---|---|---|---|---|
| KNN | `n_neighbors` ∈ {3, 5, 10, 20} | 5 | 198,8 | 235,6 |
| SVR | `C` ∈ {0,1; 1; 10}, `epsilon` ∈ {0,01; 0,05; 0,1} | C = 1, ε = 0,05 | 297,1 | 314,0 |
| Random Forest | `max_depth` ∈ {4, 8, None}, `min_samples_leaf` ∈ {1, 5, 10} | 8 y 1 | 207,4 | 239,9 |
| XGBoost | `max_depth` ∈ {2, 3, 5}, `learning_rate` ∈ {0,03; 0,1; 0,3} | 2 y 0,03 | 212,7 | 233,1 |

El `epsilon` del SVR está en miles de millones, así que va de 10 a 100
millones; la diferencia tiene una desviación de 171 millones. XGBoost
prefirió árboles de dos niveles que corrigen despacio. La validación mide un
mes adelante sobre la diferencia; el *backtest* mide 12 meses recursivos en
dólares. Por eso las dos cifras no se comparan entre sí, y la que va a la
tabla es la del *backtest*.

![Importancia de las variables](../figuras/importancia.png)

Las cinco columnas que más pesan, ajustadas con lo elegido sobre los meses
anteriores al *backtest*:

| Random Forest | | XGBoost | |
|---|---|---|---|
| `media_3` | 0,332 | `rezago_1` | 0,323 |
| `rezago_2` | 0,192 | `media_3` | 0,257 |
| `rezago_1` | 0,162 | `rezago_2` | 0,143 |
| `rezago_3` | 0,063 | `rezago_3` | 0,049 |
| `dif_viernes_sabados` | 0,051 | `dif_viernes_sabados` | 0,042 |

Los dos ensambles se apoyan en los tres meses anteriores: entre `rezago_1`,
`rezago_2`, `rezago_3` y `media_3`, que los resume, suman 0,75 en el bosque
y 0,77 en XGBoost. La PACF de la misma diferencia, con los mismos meses, sale
de la banda en los rezagos 1, 2, 3, 9, 10 y 12, con valores de 0,68, 0,44 y
0,35 en los tres primeros. Los rezagos 1 a 3 coinciden con lo que usan los
árboles. Del resto de la PACF, el rezago 12 ($-0{,}18$) es el único que los
árboles usan algo: 0,048 en el bosque, casi lo mismo que la variable de
calendario (0,051), y 0,025 en XGBoost. Los rezagos 9 y 10, que también
salen de la banda, pesan alrededor de 0,02, como los demás rezagos de 4 a
11. La variable de calendario queda quinta en los dos modelos. El mes del
año queda en el puesto 13 de 16 en el bosque (0,014) y en el 15 en XGBoost
(0,011), porque la diferencia con hace 12 meses ya quitó el patrón de cada
mes. La figura ordena las columnas por el promedio de los dos modelos.

En el miniproyecto 1 la PACF era la de $w_t = (1-B)(1-B^{12})y_t$, que
salía en los rezagos 1, 2, 4, 8, 9, 11 y 12, entre otros, y llevó a un AR(1)
regular. Aquí la serie tiene una sola diferencia, la estacional, y la
memoria de los tres meses anteriores aparece completa: es la que el
SARIMAX recoge con su $\phi_1$ y su $\theta_1$ sobre la serie diferenciada
otra vez.

| Modelo | RMSE | MAE | MAPE (%) | Parámetros |
|---|---|---|---|---|
| XGBoost | 122,17 | 98,01 | 1,76 | 1.400 |
| Random Forest | 132,47 | 102,39 | 1,85 | 15.676 |
| KNN | 154,54 | 130,67 | 2,33 | 6.080 |
| SVR | 244,49 | 226,09 | 4,01 | 3.231 |

Gana XGBoost, que queda a 0,38 de RMSE del SARIMAX y le gana en MAE (98,01
frente a 98,38) y en MAPE (1,76 frente a 1,78). El SVR queda peor que el
estacional ingenuo. El guion muestra por qué: desde el primer origen
(2024-08) tiene 183 vectores de soporte de 368 filas y un intercepto de +334
millones. En modo recursivo sus entradas se alejan de los vectores de
soporte y el pronóstico vuelve hacia ese intercepto. Para los 12 meses
siguientes pronostica una diferencia media de +213 millones (de +59 a +345),
y la real fue de −160. Ese intercepto viene de los años con crecimiento
alto: la diferencia promedió +110 millones entre 1993 y 2019 y +570 en
2020-2021. En los meses del *backtest* promedia −104. Por eso el SVR
sobreestima todos los meses del año, con un sesgo de −306 millones en
diciembre.

## 4. Aprendizaje profundo

Las tres redes se entrenan con la clase `Red` del repositorio base: Adam con
tasa 0,01, error cuadrático medio, todas las filas en cada época, semilla
2026, y entrada y salida escaladas con la media y la desviación del
entrenamiento del origen.

| Red | Arquitectura | Entrada | Parámetros |
|---|---|---|---|
| MLP | `Linear(16, 32)`, ReLU, `Linear(32, 1)` | las 16 columnas sueltas | 577 |
| LSTM | `LSTM(1, 16)` de una capa y `Linear(16, 1)` sobre el último estado | secuencia de los 12 rezagos, forma (lote, 12, 1), del más viejo al más reciente | 1.233 |
| Híbrido | SARIMAX del miniproyecto 1 más `Linear(16, 8)`, ReLU, `Linear(8, 1)` sobre sus residuos | las 16 columnas de la tabla del residuo | 7 + 145 = 152 |

En el MLP los rezagos son columnas independientes: si se cambia su orden la
red aprende lo mismo. La LSTM los recorre en orden y su salida lee el
estado oculto después del mes más reciente. Por construcción de `Red` solo
recibe los 12 rezagos, sin el mes, las ventanas ni el calendario.

La tercera red es el híbrido:

$$\hat y_{t+k} = \hat y^{\text{SARIMAX}}_{t+k} + \hat r_{t+k},$$

donde $r_t = y_t - \hat y^{\text{SARIMAX}}_t$ es el residuo dentro de la
muestra, sin los 13 primeros, que son de arranque
($d + 12D = 13$). La red ve la tabla supervisada del residuo, con sus
rezagos, el mes, las dos ventanas y el número de viernes y sábados, y
pronostica $\hat r$ de forma recursiva. Lo elegimos por el Ljung-Box de la
sección 1. En el ejemplo de clase el residuo del SARIMA era casi ruido
(valor p de 0,625) y la red no tenía qué corregir. En nuestra serie el valor
p es 0,000, y valía la pena probar si una red recoge lo que el SARIMAX deja.
Una Conv1D o un Transformer habrían recibido la misma secuencia que la LSTM,
sin la variable de calendario.

### Épocas y tamaño

`validar_redes` arma la tabla con los meses anteriores
al *backtest*, entrena con 1994-01 a 2023-08 (356 filas) y valida con
2023-09 a 2024-08. Cada candidata corre 300 épocas y guarda las dos
pérdidas en cada una, en la escala de la red. Para el híbrido, el SARIMAX se
ajusta sin esos 12 meses y sus residuos en ellos salen de `append`, que los
filtra con los coeficientes ya estimados.

![Curvas de pérdida](../figuras/perdida.png)

La línea roja es la pérdida de validación de una red que respondiera
siempre la media del entrenamiento: 2,755 para las redes sobre la serie y
1,535 para el híbrido.

| Candidata | Parámetros | Validación mínima | Época del mínimo | Entrenamiento en la época 300 | Validación en la época 300 |
|---|---|---|---|---|---|
| MLP (8 ocultas) | 145 | 0,579 | 28 | 0,148 | 0,996 |
| MLP (16 ocultas) | 289 | 0,492 | 31 | 0,097 | 0,655 |
| MLP (32 ocultas) | 577 | 0,422 | 23 | 0,037 | 1,178 |
| LSTM (16 ocultas) | 1.233 | 0,720 | 210 | 0,112 | 0,894 |
| Híbrido (MLP de 8) | 152 | 1,309 | 31 | | 4,567 |

En los tres MLP la pérdida de entrenamiento baja durante las 300 épocas y
la de validación toca fondo entre las épocas 23 y 31. Después, en los de 8 y
16 neuronas la validación sube, vuelve a bajar y termina en 0,996 y 0,655,
por encima de sus mínimos (0,579 y 0,492) pero sin alejarse mucho. El de 32
es el que sobreajusta de forma clara: su validación sube casi sin pausa
desde la época 23 y termina en 1,178, casi el triple de su mínimo, mientras
su pérdida de entrenamiento llega a 0,037. Con solo 12 meses de validación
estas curvas son ruidosas, y por eso tomamos la época del mínimo en lugar
de un número fijo. Gana el MLP de 32, con 0,422 en la época 23, y queda
con 23 épocas. La LSTM aprende más despacio: su validación baja hasta la
época 210 con oscilaciones, y su mínimo, 0,720, es peor que el de cualquier
MLP. Recibe menos información que ellos.

En el híbrido, el mínimo de validación (1,309 en la época 31) queda apenas
por debajo de responder la media (1,535). Desde la época 51 la red ya lo
hace peor que la media, y termina en 4,567. El residuo de validación es
además más variable que el de entrenamiento: 106 millones de desviación
frente a 87. La red encuentra poco en el residuo, y lo pierde con unas
veinte épocas de más.

### Cinco semillas

La mejor red en el *backtest* fue el híbrido, con RMSE
de 120,10 y la semilla 2026. Con las semillas 2026, 1, 7, 42 y 11, cada una
por el *backtest* completo (`resultados/semillas.csv`):

| Semilla | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| 2026 | 120,10 | 100,31 | 1,81 |
| 1 | 125,21 | 104,99 | 1,89 |
| 7 | 126,12 | 104,56 | 1,88 |
| 42 | 126,22 | 105,66 | 1,90 |
| 11 | 124,63 | 102,52 | 1,86 |

La media es 124,46 y la desviación 2,52. La semilla 2026, la de la tabla,
es la mejor de las cinco y la única que queda por debajo del SARIMAX
(121,79). La media queda 2,67 por encima del clásico, 1,1 desviaciones. Si
se promedian los cinco pronósticos en cada origen, el RMSE es 123,43,
también peor que el SARIMAX. La diferencia entre el híbrido y el clásico es
del mismo tamaño que lo que cambia el híbrido al cambiar de semilla, así que
con estos 13 orígenes no se puede decir que lo mejore.

## 5. La tabla y la elección

`resultados/metricas.csv`, ordenada por RMSE. Los segundos son los de la
acción de GitHub y cambian un poco entre corridas; las métricas no.

| Modelo | RMSE | MAE | MAPE (%) | Parámetros | Segundos |
|---|---|---|---|---|---|
| Híbrido SARIMAX + MLP, 31 épocas | 120.1 | 100.31 | 1.81 | 152 | 10.7 |
| SARIMAX(1,1,1)(1,1,1)12 + calendario | 121.79 | 98.38 | 1.78 | 7 | 10.0 |
| XGBoost | 122.17 | 98.01 | 1.76 | 1400 | 0.7 |
| MLP (32 ocultas), 23 épocas | 124.69 | 103.09 | 1.87 | 577 | 0.4 |
| Random Forest | 132.47 | 102.39 | 1.85 | 15676 | 2.5 |
| KNN | 154.54 | 130.67 | 2.33 | 6080 | 0.3 |
| LSTM (16 ocultas), 210 épocas | 156.05 | 127.86 | 2.32 | 1233 | 3.1 |
| estacional ingenuo | 178.38 | 144.89 | 2.55 | 0 | 0.0 |
| SVR | 244.49 | 226.09 | 4.01 | 3231 | 0.3 |

![Pronósticos desde el último origen](../figuras/pronosticos.png)

Los tres primeros quedan en 2,07 de RMSE (de 120,10 a 122,17), menos que la
desviación del híbrido entre semillas, y cada uno gana en una métrica:
el híbrido en RMSE, XGBoost en MAE y MAPE. Todos los modelos le ganan al
estacional ingenuo menos el SVR.

Por origen, el ganador cambia mucho. El MLP y KNN tienen el RMSE más
bajo en 3 de los 13 orígenes cada uno; el híbrido, el SARIMAX y XGBoost en
2, y el Random Forest en 1. El MLP gana los tres orígenes seguidos de
2024-11 a 2025-01, y KNN los tres últimos (2025-06 a 2025-08). Ningún modelo domina todo el periodo.

El mes que cada modelo pronostica peor sale de `resultados/errores_por_mes.csv`
(error absoluto medio en millones; sesgo = real − pronóstico):

| Modelo | Peor mes | Error | Sesgo |
|---|---|---|---|
| estacional ingenuo | noviembre | 265 | −260 |
| SARIMAX | junio | 175 | −61 |
| KNN | junio | 185 | −136 |
| SVR | diciembre | 306 | −306 |
| Random Forest | febrero | 226 | −12 |
| XGBoost | febrero | 184 | −30 |
| MLP | enero | 188 | +188 |
| LSTM | enero | 243 | +243 |
| Híbrido | febrero | 159 | −19 |

Las dos redes que trabajan sobre la serie tienen su peor mes en enero, y
siempre por debajo de lo real: el MLP por 188 millones y la LSTM por 243 en
promedio. En enero el SARIMAX falla por 155 y XGBoost por 132. Los peores
meses de los demás modelos se reparten entre junio, noviembre, diciembre y
febrero, así que no hay un mes que todos fallen.

### Por qué las redes no le ganan al SARIMAX

Los meses de prueba tienen algo que el entrenamiento casi no trae: ventas
que caen frente al año anterior. La diferencia con el año anterior promedió
+110 millones entre 1993 y 2019, +570 en 2020-2021 y +23 entre 2022 y
2024-08. En los 24 meses del *backtest* promedia −104. Desde 1993 solo hay
cuatro años con la media negativa: 1993, 1995, 2024 y 2025, y los dos
últimos son los primeros seguidos.

El sesgo de todo el *backtest* (real − pronóstico, en millones) muestra qué
modelos cargaron con la costumbre de crecer:

| Modelo | Sesgo | Meses del año con sesgo negativo |
|---|---|---|
| SVR | −199 | 12 de 12 |
| estacional ingenuo | −117 | 11 de 12 |
| KNN | −74 | 11 de 12 |
| XGBoost | −28 | 9 de 12 |
| SARIMAX | −15 | 6 de 12 |
| Random Forest | +1 | 8 de 12 |
| Híbrido | +3 | 7 de 12 |
| MLP | +21 | 5 de 12 |
| LSTM | +37 | 6 de 12 |

Los que más sobreestiman son los que copian o promedian el pasado: el
estacional ingenuo repite el año anterior, KNN promedia cinco meses
parecidos del entrenamiento y el SVR vuelve a su intercepto. Los árboles, el
SARIMAX y el híbrido quedan casi sin sesgo. Las dos redes sobre la serie
tienen el sesgo contrario: subestiman, sobre todo en enero, y pierden con el
SARIMAX por errores grandes en meses puntuales como ese.

Las redes además ajustan muchos números para las filas que tienen. En el
último origen la tabla tiene 380 filas. El SARIMAX ajusta 7 parámetros, 0,02
por fila; el MLP 577 (1,5 por fila), la LSTM 1.233 (3,2 por fila) y el
Random Forest guarda 15.676 nodos (41 por fila). Con más números que filas,
una red tiene margen para aprenderse el entrenamiento; la curva del MLP de
32 lo muestra desde la época 23. En el híbrido pesa otra cosa: en la
validación su red apenas le gana a responder la media del residuo, así que
tiene poco que corregirle al SARIMAX.

La LSTM queda última entre las redes. Nuestra hipótesis es que le falta
la variable de calendario, que en el miniproyecto 1 bajó el RMSE del SARIMA
de 141,19 a 121,80, y que la LSTM no recibe porque solo ve los 12 rezagos.
No la probamos con una LSTM que sí la reciba. Lo que sí muestra la tabla es
que su RMSE, 156,05, queda por encima del SARIMA sin exógenas, y que su
validación mínima (0,720) ya era la peor de las redes antes del
*backtest*.

## 6. Conclusión

El modelo que pondríamos a pronosticar la serie cada mes es el SARIMAX del
miniproyecto 1. El híbrido tiene el RMSE más bajo de la tabla, pero con la
semilla 2026. Su media con cinco semillas es 124,46, peor que 121,79, y la
diferencia está dentro de lo que cambia al cambiar la semilla. XGBoost queda
a 0,38 de RMSE y gana por 0,37 millones de MAE; con 13 orígenes esa
diferencia no separa a los dos modelos.

En datos, el SARIMAX ajusta 7 parámetros con 392 a 404 meses. XGBoost
guarda 1.400 nodos y necesita la tabla de 380 filas; el híbrido suma 145
pesos de red a los 7 del SARIMAX y, en el último origen, entrena la red con
379 filas de residuos.

En tiempo, el SARIMAX tarda 10,0 segundos en el *backtest* y XGBoost 0,7. Ahí
XGBoost es más barato. El híbrido tarda 10,7 con una semilla, porque ajusta el
SARIMAX y además la red, y para no depender de la suerte habría que entrenar
cinco redes por origen. Antes hay que elegir sus épocas con validación, y la
curva muestra que veinte épocas de más lo dejan peor que no corregir nada.

En explicabilidad, cada coeficiente del SARIMAX se lee: un viernes o sábado
de más suma unos 45 millones, y el $\Theta_1 = -0{,}413$ corrige parte de la
sorpresa del mismo mes del año anterior. De XGBoost sabemos qué columnas
pesan (los tres meses anteriores, el 77 % de la importancia), pero no cuánto
aporta cada una a un pronóstico concreto. Del híbrido solo podemos explicar
la parte del SARIMAX.

Si hubiera que pronosticar mil series como esta, la cuenta cambiaría a favor
de XGBoost. Un solo modelo de árboles entrenado con las filas de todas las
series tendría muchos más datos, mientras que el SARIMAX necesita un ajuste
y una revisión de órdenes por serie. Con una sola serie mensual, el modelo
de 7 parámetros pronostica igual que los de 152 a 1.400 y se puede explicar
coeficiente por coeficiente.

---

## Nota de revisión documental

Se revisó la correspondencia entre la metodología descrita, los procedimientos implementados en `miniproyecto.py`, las métricas reportadas y los archivos generados durante la ejecución automatizada. Se mantiene la conclusión del informe: el SARIMAX se selecciona por su estabilidad, interpretabilidad y desempeño consistente frente a las alternativas evaluadas.