"""Miniproyecto 2: aprendizaje automático y profundo contra el mejor modelo clásico.

Se corre de principio a fin con

    python miniproyecto.py

y deja las figuras en figuras/ y las tablas en resultados/. El informe,
docs/informe.md, cita las cifras y las figuras que produce este guion.

La serie: ventas mensuales de las licorerías de Estados Unidos (cerveza, vino
y licor, NAICS 4453), en millones de dólares, sin ajuste estacional. Fuente:
U.S. Census Bureau, Monthly Retail Trade, tomada de FRED (MRTSSM4453USN). Es
la misma serie del miniproyecto 1.

# Revisión de mantenimiento:
# La implementación, las dependencias y la ejecución automatizada se revisan
# junto con docs/informe.md para conservar la trazabilidad de los resultados.
"""
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
# xgboost va antes que torch: en macOS cada uno trae su propio OpenMP y, si
# torch carga el suyo primero, XGBoost se cae al entrenar. En Linux da igual.
from xgboost import XGBRegressor  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa.arima.model import ARIMA  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.stattools import pacf  # noqa: E402
from torch import nn  # noqa: E402

from comun import (RAIZ, backtest, cargar_serie, estacional_ingenuo,  # noqa: E402
                   fechas_siguientes, rmse)

# Después de importar statsmodels, que al cargarse fija sus propios avisos.
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
FIGURAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)

SEMILLA = 2026
N_PRUEBA = 24          # los meses del backtest, los mismos de comun.backtest

# El último modelo que ajustó cada función modelo(entrenamiento, h). Sirve
# para contar sus parámetros después del backtest.
ULTIMO = {}

# ============================================================
# 1. La serie y el modelo a superar
# ============================================================
ARCHIVO = "datos/ventas_licores_eeuu.csv"
FECHA = "observation_date"
VALOR = "MRTSSM4453USN"
PERIODO = 12
ESCALA = 1000       # los modelos se ajustan en miles de millones de dólares
UMBRAL = 3          # un mes es atípico si su residuo STL pasa 3 desviaciones
CHOQUE = ("2020-03", "2021-12")   # el tramo de la pandemia donde se buscan

# El mejor modelo del miniproyecto 1, con los mismos órdenes.
ORDEN = (1, 1, 1)
ORDEN_ESTACIONAL = (1, 1, 1, PERIODO)
ARRANQUE = ORDEN[1] + PERIODO * ORDEN_ESTACIONAL[1]   # residuos de arranque: 13
NOMBRE_CLASICO = "SARIMAX(1,1,1)(1,1,1)12 + calendario"


def preparar(serie):
    """La misma preparación del miniproyecto 1.

    Interpola los huecos (la serie no tiene) y cambia por tendencia +
    estacional de una STL robusta los meses de la pandemia (2020-03 a
    2021-12) cuyo residuo pasa 3 desviaciones. Los últimos N_PRUEBA meses,
    los del backtest, quedan como vienen.
    """
    serie = serie.interpolate(method="linear")
    stl = STL(serie, period=PERIODO, robust=True).fit()
    z = stl.resid / stl.resid.std()
    en_choque = (serie.index >= CHOQUE[0]) & (serie.index <= CHOQUE[1])
    antes = serie.index < serie.index[-N_PRUEBA]
    meses = serie.index[(z.abs() > UMBRAL) & en_choque & antes]
    limpia = serie.copy()
    limpia[meses] = (stl.trend + stl.seasonal)[meses]
    print(f"  atípicos cambiados ({CHOQUE[0]} a {CHOQUE[1]}): {len(meses)}:",
          [f"{m:%Y-%m}" for m in meses])
    return limpia


# ---------- Calendario ----------
# Las exógenas del SARIMAX salen del calendario y se conocen años antes. Los
# festivos federales se calculan aquí con sus reglas, porque el paquete
# holidays del miniproyecto 1 no está entre las bibliotecas permitidas; dan
# las mismas fechas que ese paquete entre 1992 y 2027.

def _nesimo(anio, mes, dia_semana, n):
    """El n-ésimo día `dia_semana` (lunes = 0) del mes; n = -1 es el último."""
    dias = pd.date_range(f"{anio}-{mes:02d}-01", periods=31, freq="D")
    return dias[(dias.month == mes) & (dias.day_of_week == dia_semana)][n]


def festivos_federales(anios):
    """Festivos federales de EE. UU. y sus días observados (sábado -> viernes, domingo -> lunes)."""
    fechas = []
    for anio in anios:
        fijos = [pd.Timestamp(anio, 1, 1), pd.Timestamp(anio, 7, 4),
                 pd.Timestamp(anio, 11, 11), pd.Timestamp(anio, 12, 25)]
        if anio >= 2021:
            fijos.append(pd.Timestamp(anio, 6, 19))          # Juneteenth
        for fecha in fijos:
            fechas.append(fecha)
            if fecha.day_of_week == 5:
                fechas.append(fecha - pd.Timedelta(days=1))
            elif fecha.day_of_week == 6:
                fechas.append(fecha + pd.Timedelta(days=1))
        fechas += [_nesimo(anio, 1, 0, 2),     # Martin Luther King
                   _nesimo(anio, 2, 0, 2),     # Washington
                   _nesimo(anio, 5, 0, -1),    # Memorial Day
                   _nesimo(anio, 9, 0, 0),     # Labor Day
                   _nesimo(anio, 10, 0, 1),    # Columbus
                   _nesimo(anio, 11, 3, 3)]    # Acción de Gracias
    return pd.DatetimeIndex(sorted(set(fechas)))


def calendario(inicio="1990-01", fin="2030-12"):
    """Viernes y sábados, y festivos federales, de cada mes."""
    indice = pd.date_range(inicio, fin, freq="MS")
    dias = pd.date_range(indice[0], indice[-1] + pd.offsets.MonthEnd(1), freq="D")
    fines = pd.Series(dias.day_of_week.isin([4, 5]), index=dias).resample("MS").sum()
    festivos = pd.Series(1, index=festivos_federales(range(indice[0].year,
                                                           indice[-1].year + 1)))
    festivos = festivos.resample("MS").sum()
    return pd.DataFrame({"viernes_sabados": fines.reindex(indice, fill_value=0),
                         "festivos": festivos.reindex(indice, fill_value=0)},
                        index=indice).astype(float)


CALENDARIO = calendario()


def ajustar_clasico(entrenamiento):
    """El SARIMAX del miniproyecto 1 ajustado sobre `entrenamiento / ESCALA`."""
    return ARIMA(entrenamiento / ESCALA, exog=CALENDARIO.loc[entrenamiento.index],
                 order=ORDEN, seasonal_order=ORDEN_ESTACIONAL).fit()


def modelo_clasico(serie):
    """La función modelo(entrenamiento, h) del mejor modelo del miniproyecto 1:
    SARIMAX(1,1,1)(1,1,1)12 con los viernes y sábados y los festivos de cada
    mes. Solo ve el calendario del entrenamiento y el de los h meses futuros,
    que se conoce en el origen."""
    def modelo(entrenamiento, h):
        ajuste = ajustar_clasico(entrenamiento)
        ULTIMO["modelo"] = ajuste
        futuro = fechas_siguientes(entrenamiento, h)
        return ajuste.forecast(h, exog=CALENDARIO.loc[futuro]).to_numpy() * ESCALA
    return modelo


def graficar_serie(serie, cruda):
    figura, eje = plt.subplots(figsize=(9, 3.4))
    eje.plot(cruda.index, cruda.to_numpy(), color="tab:red", linewidth=0.8,
             label="observada")
    eje.plot(serie.index, serie.to_numpy(), color="tab:blue", label="preparada")
    eje.axvline(serie.index[-N_PRUEBA], color="gray", linestyle="--",
                label="inicio de los 24 meses del backtest")
    eje.set_title("Ventas mensuales de licorerías en EE. UU. (NAICS 4453)")
    eje.set_ylabel("millones de dólares")
    eje.legend(frameon=False, fontsize=9)
    eje.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(FIGURAS / "serie.png", dpi=120)
    plt.close(figura)


def revisar_residuos_clasico(serie):
    """Ljung-Box de los residuos del SARIMAX con los meses anteriores al
    backtest: si queda estructura, una red sobre ellos tiene qué aprender."""
    previa = serie.iloc[:-N_PRUEBA]
    resid = ajustar_clasico(previa).resid.iloc[ARRANQUE:]
    prueba = acorr_ljungbox(resid, lags=[12, 24])
    print(f"  residuos del SARIMAX hasta {previa.index[-1]:%Y-%m}: {len(resid)} meses, "
          f"desviación {resid.std() * ESCALA:,.0f} millones")
    for rezago, fila_lb in prueba.iterrows():
        print(f"    Ljung-Box hasta el rezago {rezago}: Q = {fila_lb['lb_stat']:.1f}, "
              f"valor p {fila_lb['lb_pvalue']:.3f}")


# ============================================================
# 2. La tabla supervisada
# ============================================================
# Lo que aprende cada modelo: "nivel" es la serie tal cual; "dif12" es la
# diferencia con el mismo mes del año anterior. Se elige "dif12": la serie
# crece 3,4 veces en 34 años y cambia de nivel en 2020. Un árbol o un KNN
# sobre el nivel solo devuelve promedios de meses que ya vio; sobre la
# diferencia hereda el nivel del año anterior y aprende solo el cambio.
# comparar_objetivos lo comprueba con los meses anteriores al backtest.
OBJETIVO = "dif12"
REZAGOS = 12
VENTANA = 3


def objetivo(y, que=None):
    """Lo que aprende el modelo, en miles de millones de dólares."""
    que = que or OBJETIVO
    return (y.diff(PERIODO) if que == "dif12" else y) / ESCALA


def a_nivel(y, z, que=None):
    """Del pronóstico del objetivo al nivel: y(t) = y(t-12) + z(t) si z es la diferencia."""
    que = que or OBJETIVO
    return (y.iloc[-PERIODO] + z * ESCALA) if que == "dif12" else z * ESCALA


def tabla_supervisada(z, que=None):
    """Una fila por mes: los rezagos 1 a 12 del objetivo, el mes del año, la
    media móvil de los 3 meses anteriores, su desviación en los 12 meses
    anteriores y la variable de calendario.

    Ninguna columna de la fila t usa z(t): los rezagos son shift(k) con
    k >= 1 y las ventanas se calculan sobre la serie ya corrida un mes. La
    columna de calendario sale de la fecha, no de los datos, y se conoce
    antes de que empiece el mes.
    """
    que = que or OBJETIVO
    X = pd.DataFrame({f"rezago_{k}": z.shift(k) for k in range(1, REZAGOS + 1)},
                     index=z.index)
    X["mes"] = z.index.month
    anterior = z.shift(1)
    X[f"media_{VENTANA}"] = anterior.rolling(VENTANA).mean()
    X["desv_12"] = anterior.rolling(PERIODO).std()
    vs = CALENDARIO["viernes_sabados"]
    if que == "dif12":
        # con la diferencia, lo que importa es cuántos viernes y sábados
        # tiene el mes de más o de menos frente al mismo mes del año anterior
        X["dif_viernes_sabados"] = (vs - vs.shift(PERIODO)).reindex(z.index).to_numpy()
    else:
        X["viernes_sabados"] = vs.reindex(z.index).to_numpy()
    return X


def comprobar_sin_fuga(serie):
    """Prueba de que ninguna fila ve el mes que predice.

    Cambia, uno por uno, el valor de cada mes de la serie (le suma 1.000
    millones) y vuelve a armar la tabla. Si la fila de ese mes cambia, alguna
    columna lo estaba usando y se lanza AssertionError. También comprueba que
    la fila del mes siguiente sí cambie: el valor alterado tiene que llegar
    como rezago_1, o la tabla no estaría leyendo la serie.
    """
    base = tabla_supervisada(objetivo(serie))
    cambian_siguiente = 0
    for i in range(len(serie)):
        alterada = serie.copy()
        alterada.iloc[i] += 1000
        tabla = tabla_supervisada(objetivo(alterada))
        mes = serie.index[i]
        if not tabla.loc[mes].equals(base.loc[mes]):
            raise AssertionError(f"la fila de {mes:%Y-%m} cambia al alterar ese mes")
        if i + 1 < len(serie) and not tabla.iloc[i + 1].equals(base.iloc[i + 1]):
            cambian_siguiente += 1
    print(f"  {len(serie)} meses alterados uno por uno: ninguna fila cambió con su "
          f"propio mes; la fila del mes siguiente cambió en {cambian_siguiente} de "
          f"{len(serie) - 1}")

    # La misma prueba atrapa una columna mal hecha: la media móvil sin shift(1).
    def con_fuga(z):
        X = tabla_supervisada(z)
        X["media_3"] = z.rolling(VENTANA).mean()
        return X
    mes = serie.index[-N_PRUEBA - 1]
    alterada = serie.copy()
    alterada[mes] += 1000
    antes, despues = con_fuga(objetivo(serie)).loc[mes], con_fuga(objetivo(alterada)).loc[mes]
    distintas = list(antes.index[antes != despues])
    print(f"  control: con la media móvil sin shift(1), alterar {mes:%Y-%m} cambia su "
          f"propia fila en {distintas}; la prueba la rechazaría")


def filas_completas(y, que=None):
    z = objetivo(y, que)
    X = tabla_supervisada(z, que)
    completas = X.notna().all(axis=1) & z.notna()
    return X[completas], z[completas]


def recursivo(ajustado, y, h, que=None):
    """Pronóstico recursivo a h meses: pronostica un mes, lo escribe en la
    serie como si fuera dato y sigue con el siguiente. Así el pronóstico del
    mes 1 entra como rezago_1 del mes 2."""
    y = y.copy()
    for _ in range(h):
        y.loc[y.index[-1] + pd.offsets.MonthBegin(1)] = np.nan
        fila_x = tabla_supervisada(objetivo(y, que), que).iloc[[-1]]
        y.iloc[-1] = a_nivel(y.iloc[:-1], ajustado.predict(fila_x)[0], que)
    return y.iloc[-h:].to_numpy()


def con_tabla(fabrica, que=None):
    """Modelo para el backtest: arma la tabla con el entrenamiento del origen,
    ajusta un modelo nuevo y pronostica h meses en modo recursivo. El
    escalador vive dentro del modelo, así que se ajusta en cada origen."""
    def modelo(entrenamiento, h):
        X, z = filas_completas(entrenamiento, que)
        ajustado = fabrica()
        ajustado.fit(X, z)
        ULTIMO["modelo"] = ajustado
        return recursivo(ajustado, entrenamiento, h, que)
    return modelo


def comparar_objetivos(serie):
    """Nivel frente a diferencia sin tocar el backtest: entrena hasta 12 meses
    antes del primer origen y pronostica, en modo recursivo, esos 12 meses."""
    previa = serie.iloc[:-N_PRUEBA]
    entrenamiento, real = previa.iloc[:-12], previa.iloc[-12:]
    print(f"  validación: entrena hasta {entrenamiento.index[-1]:%Y-%m} y pronostica "
          f"{real.index[0]:%Y-%m} a {real.index[-1]:%Y-%m}")
    for nombre, fabrica in (("KNN", knn), ("Random Forest", bosque)):
        for que in ("nivel", "dif12"):
            pronostico = con_tabla(fabrica, que)(entrenamiento, 12)
            print(f"    {nombre:13} sobre {que:5}: RMSE {rmse(real, pronostico):7.1f}, "
                  f"máximo pronosticado {pronostico.max():,.0f} "
                  f"(real {real.max():,.0f}; máximo del entrenamiento "
                  f"{entrenamiento.max():,.0f})")


# ============================================================
# 3. Aprendizaje automático
# ============================================================
# Las cuatro fábricas devuelven un modelo nuevo sin entrenar; con_tabla
# ajusta uno por origen. KNN y SVR llevan el escalador dentro del pipeline.

def knn(n_neighbors=5):
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=n_neighbors))


def svr(C=1.0, epsilon=0.1):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C, epsilon=epsilon))


def bosque(max_depth=None, min_samples_leaf=1):
    return RandomForestRegressor(n_estimators=100, max_depth=max_depth,
                                 min_samples_leaf=min_samples_leaf, random_state=SEMILLA)


def xgboost(max_depth=3, learning_rate=0.1):
    return XGBRegressor(n_estimators=200, max_depth=max_depth, learning_rate=learning_rate,
                        random_state=SEMILLA)


# El objetivo está en miles de millones: la diferencia con el año anterior
# tiene una desviación de unas 0,25 unidades, así que el epsilon de SVR va de
# 10 a 100 millones de dólares.
REJILLAS = {
    "KNN": (knn, {"kneighborsregressor__n_neighbors": [3, 5, 10, 20]}),
    "SVR": (svr, {"svr__C": [0.1, 1.0, 10.0], "svr__epsilon": [0.01, 0.05, 0.1]}),
    "Random Forest": (bosque, {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 10]}),
    "XGBoost": (xgboost, {"max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1, 0.3]}),
}
# Cinco pliegues crecientes de 12 meses cada uno, todos antes del backtest.
VALIDACION = TimeSeriesSplit(n_splits=5, test_size=12)


def sin_prefijo(parametros):
    return {nombre.split("__")[-1]: valor for nombre, valor in parametros.items()}


def ajustar_hiperparametros(serie):
    """Para cada modelo de REJILLAS, la combinación con menor RMSE en
    validación temporal, con la tabla de los meses anteriores al backtest."""
    X, z = filas_completas(serie.iloc[:-N_PRUEBA])
    print(f"  tabla de búsqueda: {len(X)} filas, de {X.index[0]:%Y-%m} a {X.index[-1]:%Y-%m}")
    for i, (entrena, valida) in enumerate(VALIDACION.split(X), 1):
        print(f"    pliegue {i}: entrena {X.index[entrena[0]]:%Y-%m}..{X.index[entrena[-1]]:%Y-%m} "
              f"({len(entrena)} filas), valida {X.index[valida[0]]:%Y-%m}..{X.index[valida[-1]]:%Y-%m}")
    elegidos = {}
    for nombre, (fabrica, rejilla) in REJILLAS.items():
        busqueda = GridSearchCV(fabrica(), rejilla, cv=VALIDACION,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
        busqueda.fit(X, z)
        resultados = pd.DataFrame(busqueda.cv_results_["params"])
        resultados["RMSE"] = -busqueda.cv_results_["mean_test_score"] * ESCALA
        peor = resultados["RMSE"].max()
        elegidos[nombre] = sin_prefijo(busqueda.best_params_)
        print(f"  {nombre}: {len(resultados)} combinaciones; elegida {elegidos[nombre]}, "
              f"RMSE de validación {-busqueda.best_score_ * ESCALA:.1f} millones "
              f"(la peor: {peor:.1f})")
    return elegidos


def revisar_svr(serie, elegido):
    """Por qué el SVR sobreestima: lo que pronostica de diferencia desde el
    primer origen frente a lo que pasó, y el intercepto al que vuelve."""
    entrenamiento = serie.iloc[:-N_PRUEBA]
    X, z = filas_completas(entrenamiento)
    ajustado = svr(**elegido).fit(X, z)
    maquina = ajustado[-1]
    pronostico = recursivo(ajustado, entrenamiento, 12)
    anterior = serie.iloc[-N_PRUEBA - 12:-N_PRUEBA].to_numpy()
    real = serie.iloc[-N_PRUEBA:-N_PRUEBA + 12].to_numpy()
    print(f"  SVR desde {entrenamiento.index[-1]:%Y-%m}: {maquina.support_.size} vectores de "
          f"soporte de {len(X)} filas; intercepto {maquina.intercept_[0] * ESCALA:+.0f} millones")
    print(f"    diferencia pronosticada para los 12 meses: media {np.mean(pronostico - anterior):+.0f} "
          f"(de {np.min(pronostico - anterior):+.0f} a {np.max(pronostico - anterior):+.0f}); "
          f"la real: media {np.mean(real - anterior):+.0f}")


def graficar_importancia(serie, elegidos):
    """Importancia de las variables de Random Forest y XGBoost ajustados con
    lo elegido sobre los meses anteriores al backtest, junto a la PACF de la
    misma diferencia."""
    X, z = filas_completas(serie.iloc[:-N_PRUEBA])
    pesos = pd.DataFrame({
        "Random Forest": bosque(**elegidos["Random Forest"]).fit(X, z).feature_importances_,
        "XGBoost": xgboost(**elegidos["XGBoost"]).fit(X, z).feature_importances_,
    }, index=X.columns)
    orden = pesos.mean(axis=1).sort_values().index
    figura, ejes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for eje, (nombre, color) in zip(ejes, (("Random Forest", "tab:blue"),
                                           ("XGBoost", "tab:orange"))):
        eje.barh(orden, pesos.loc[orden, nombre], color=color)
        eje.set_title(nombre)
        eje.set_xlabel("importancia (suma 1)")
        eje.grid(alpha=0.3, axis="x")
    figura.tight_layout()
    figura.savefig(FIGURAS / "importancia.png", dpi=120)
    plt.close(figura)
    for nombre in pesos.columns:
        arriba = pesos[nombre].sort_values(ascending=False).head(5)
        print(f"  {nombre}, las cinco que más pesan:",
              {columna: round(valor, 3) for columna, valor in arriba.items()})
        print(f"    rezago_12 {pesos.loc['rezago_12', nombre]:.3f}, mes "
              f"{pesos.loc['mes', nombre]:.3f}, puesto del mes "
              f"{int(pesos[nombre].rank(ascending=False)['mes'])} de {len(pesos)}")
    valores, bandas = pacf(z, nlags=PERIODO, alpha=0.05, method="ywm")
    fuera = [k for k in range(1, PERIODO + 1) if not bandas[k, 0] <= 0 <= bandas[k, 1]]
    print("  PACF de la diferencia con hace 12 meses, rezagos fuera de la banda:", fuera)
    print("  PACF:", {k: round(float(valores[k]), 2) for k in range(1, PERIODO + 1)})


# ============================================================
# 4. Aprendizaje profundo en PyTorch
# ============================================================
# Redes pequeñas y pocas épocas: el guion completo tiene que correr en CPU
# en pocos minutos.
EPOCAS_MAXIMAS = 300
TASA = 0.01
# En Colab con GPU la red y sus tensores van a cuda; sin GPU, a la CPU. Red se
# encarga de los dos: las clases de cada red no tienen que mover nada.
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


class Red:
    """Una red de PyTorch con fit y predict, para entrar a la tabla como un
    modelo de scikit-learn. Escala X y z con lo que ve en fit, que es el
    entrenamiento del origen, y devuelve el pronóstico en la escala original.
    Con secuencia=True la red recibe los rezagos en orden, con forma
    (lote, 12, 1), del más viejo al más reciente."""

    def __init__(self, construir, secuencia=False, epocas=EPOCAS_MAXIMAS, semilla=SEMILLA):
        self.construir = construir
        self.secuencia = secuencia
        self.epocas = epocas
        self.semilla = semilla

    def entradas(self, X):
        if self.secuencia:
            columnas = [f"rezago_{k}" for k in range(REZAGOS, 0, -1)]
            x = (X[columnas].to_numpy() - self.media) / self.desv
            return torch.tensor(x[:, :, None], dtype=torch.float32, device=DISPOSITIVO)
        return torch.tensor(self.escala_x.transform(X), dtype=torch.float32, device=DISPOSITIVO)

    def fit(self, X, z, X_val=None, z_val=None):
        torch.manual_seed(self.semilla)
        self.media, self.desv = z.mean(), z.std()
        self.escala_x = StandardScaler().fit(X)
        x = self.entradas(X)
        objetivo_t = torch.tensor(((z - self.media) / self.desv).to_numpy()[:, None],
                                  dtype=torch.float32, device=DISPOSITIVO)
        self.red = self.construir(x.shape[-1]).to(DISPOSITIVO)
        optimizador = torch.optim.Adam(self.red.parameters(), lr=TASA)
        perdida = nn.MSELoss()
        self.perdidas = []
        for _ in range(self.epocas):
            self.red.train()
            optimizador.zero_grad()
            error = perdida(self.red(x), objetivo_t)
            error.backward()
            optimizador.step()
            fila_p = [error.item()]
            if X_val is not None:
                fila_p.append(float(np.mean(((self.predict(X_val) - z_val) / self.desv) ** 2)))
            self.perdidas.append(fila_p)
        return self

    def predict(self, X):
        self.red.eval()
        with torch.no_grad():
            salida = self.red(self.entradas(X)).cpu().numpy()[:, 0]
        return salida * self.desv + self.media


class MLP(nn.Module):
    def __init__(self, entradas, ocultas=16):
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(entradas, ocultas), nn.ReLU(),
                                   nn.Linear(ocultas, 1))

    def forward(self, x):
        return self.capas(x)


class LSTM(nn.Module):
    """nn.LSTM de una capa sobre la secuencia (lote, 12, 1) y una capa lineal
    que lee el último estado oculto, el del mes más reciente."""

    def __init__(self, ocultas=16):
        super().__init__()
        self.celda = nn.LSTM(1, ocultas, num_layers=1, batch_first=True)
        self.salida = nn.Linear(ocultas, 1)

    def forward(self, x):
        estados, _ = self.celda(x)              # (lote, 12, ocultas)
        return self.salida(estados[:, -1, :])   # el estado del rezago_1


# La tercera red: un híbrido. El SARIMAX del miniproyecto 1 pronostica la
# serie y un MLP pronostica lo que el SARIMAX deja en sus residuos. Se elige
# porque en esta serie los residuos del SARIMAX no son ruido blanco
# (Ljung-Box rechaza, ver revisar_residuos_clasico): queda estructura que una
# red puede intentar recoger. El híbrido no pasa por con_tabla: tiene su
# propia función modelo(entrenamiento, h).
NOMBRE_HIBRIDO = "Híbrido SARIMAX + MLP"
OCULTAS_HIBRIDO = 8


def residuos(entrenamiento):
    """El SARIMAX ajustado y sus residuos en millones, sin los 13 de arranque."""
    ajuste = ajustar_clasico(entrenamiento)
    return ajuste, ajuste.resid.iloc[ARRANQUE:] * ESCALA


class Hibrido:
    """Lo que guarda el híbrido ajustado: el SARIMAX y la red de sus residuos."""

    def __init__(self, ajuste, red_residuos):
        self.ajuste, self.red_residuos = ajuste, red_residuos


def hibrido(epocas, semilla=SEMILLA, ocultas=OCULTAS_HIBRIDO):
    """modelo(entrenamiento, h): pronóstico del SARIMAX más el de un MLP
    entrenado sobre sus residuos. La red ve la tabla supervisada del residuo
    (sus rezagos, el mes, las ventanas y el calendario) y pronostica el
    residuo de forma recursiva. Todo se ajusta con el entrenamiento del
    origen."""
    def modelo(entrenamiento, h):
        ajuste, r = residuos(entrenamiento)
        futuro = fechas_siguientes(entrenamiento, h)
        base = ajuste.forecast(h, exog=CALENDARIO.loc[futuro]).to_numpy() * ESCALA
        X, z = filas_completas(r, "nivel")
        red_r = Red(lambda n: MLP(n, ocultas), False, epocas, semilla).fit(X, z)
        ULTIMO["modelo"] = Hibrido(ajuste, red_r)
        return base + recursivo(red_r, r, h, "nivel")
    return modelo


# Las candidatas: nombre, cómo se construye y si recibe la secuencia.
CANDIDATAS = {
    "MLP (8 ocultas)": (lambda n: MLP(n, 8), False),
    "MLP (16 ocultas)": (lambda n: MLP(n, 16), False),
    "MLP (32 ocultas)": (lambda n: MLP(n, 32), False),
    "LSTM (16 ocultas)": (lambda n: LSTM(16), True),
}


def validar_redes(serie):
    """Las épocas de cada red con validación temporal.

    Con los meses anteriores al backtest, los últimos 12 de la tabla quedan de
    validación. Cada candidata se entrena EPOCAS_MAXIMAS épocas y guarda por
    época la pérdida de entrenamiento y la de validación; se elige la época de
    menor pérdida de validación. Entre los MLP se queda el de menor pérdida de
    validación. El híbrido se valida igual sobre los residuos del SARIMAX
    ajustado con esos mismos meses.
    """
    previa = serie.iloc[:-N_PRUEBA]
    X, z = filas_completas(previa)
    X_ent, z_ent, X_val, z_val = X.iloc[:-12], z.iloc[:-12], X.iloc[-12:], z.iloc[-12:]
    print(f"  entrenamiento {X_ent.index[0]:%Y-%m}..{X_ent.index[-1]:%Y-%m} "
          f"({len(X_ent)} filas), validación {X_val.index[0]:%Y-%m}..{X_val.index[-1]:%Y-%m}")
    # Referencia para leer las curvas: la pérdida de validación de una red que
    # siempre respondiera la media del entrenamiento.
    referencia = float(np.mean(((z_val - z_ent.mean()) / z_ent.std()) ** 2))
    print(f"  referencia: pronosticar siempre la media del entrenamiento da {referencia:.3f} "
          f"de pérdida de validación")
    curvas, minimos = {}, {}
    for nombre, (construir, secuencia) in CANDIDATAS.items():
        ajustada = Red(construir, secuencia).fit(X_ent, z_ent, X_val, z_val)
        curvas[nombre] = np.array(ajustada.perdidas)
        mejor = int(np.argmin(curvas[nombre][:, 1]))
        minimos[nombre] = (mejor + 1, curvas[nombre][mejor, 1])
        parametros = sum(p.numel() for p in ajustada.red.parameters())
        print(f"  {nombre}: {parametros} parámetros; validación mínima "
              f"{minimos[nombre][1]:.3f} en la época {mejor + 1}; en la época "
              f"{EPOCAS_MAXIMAS}: entrenamiento {curvas[nombre][-1, 0]:.3f}, "
              f"validación {curvas[nombre][-1, 1]:.3f}")

    # El híbrido, sobre los residuos del SARIMAX. El SARIMAX se ajusta sin los
    # 12 meses de validación; sus residuos en esos meses salen de append, que
    # los filtra con los mismos coeficientes, sin volver a estimarlos.
    entrena, valida = previa.iloc[:-12], previa.iloc[-12:]
    ajuste = ajustar_clasico(entrena)
    extendido = ajuste.append(valida / ESCALA, exog=CALENDARIO.loc[valida.index])
    r = extendido.resid.iloc[ARRANQUE:] * ESCALA
    Xr, zr = filas_completas(r, "nivel")
    ajustada = Red(lambda n: MLP(n, OCULTAS_HIBRIDO), False).fit(
        Xr.iloc[:-12], zr.iloc[:-12], Xr.iloc[-12:], zr.iloc[-12:])
    curvas[NOMBRE_HIBRIDO] = np.array(ajustada.perdidas)
    mejor = int(np.argmin(curvas[NOMBRE_HIBRIDO][:, 1]))
    minimos[NOMBRE_HIBRIDO] = (mejor + 1, curvas[NOMBRE_HIBRIDO][mejor, 1])
    referencia_r = float(np.mean(((zr.iloc[-12:] - zr.iloc[:-12].mean())
                                  / zr.iloc[:-12].std()) ** 2))
    print(f"  {NOMBRE_HIBRIDO} ({len(Xr) - 12} filas de residuos, desviación "
          f"{zr.iloc[:-12].std() * ESCALA:.0f} millones; en validación "
          f"{zr.iloc[-12:].std() * ESCALA:.0f}): "
          f"validación mínima {minimos[NOMBRE_HIBRIDO][1]:.3f} en la época {mejor + 1}; "
          f"en la época {EPOCAS_MAXIMAS}: validación {curvas[NOMBRE_HIBRIDO][-1, 1]:.3f}; "
          f"referencia con la media {referencia_r:.3f}")
    validacion_r = curvas[NOMBRE_HIBRIDO][:, 1]
    cruce = mejor + int(np.argmax(validacion_r[mejor:] > referencia_r))
    print(f"    después del mínimo, la validación del híbrido pasa la referencia en la "
          f"época {cruce + 1}")

    figura, ejes = plt.subplots(1, len(curvas), figsize=(3.2 * len(curvas), 3.2))
    for eje, (nombre, curva) in zip(ejes, curvas.items()):
        eje.plot(range(1, len(curva) + 1), curva[:, 0], label="entrenamiento")
        eje.plot(range(1, len(curva) + 1), curva[:, 1], label="validación")
        eje.axvline(minimos[nombre][0], color="gray", linestyle=":",
                    label="época del mínimo")
        eje.axhline(referencia_r if nombre == NOMBRE_HIBRIDO else referencia,
                    color="red", linewidth=0.8, linestyle="--", label="pronosticar la media")
        eje.set_yscale("log")
        eje.set_title(f"{nombre}\nmínimo de validación en la época {minimos[nombre][0]}",
                      fontsize=9)
        eje.set_xlabel("época")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel("MSE en la escala de la red")
    figura.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
                  fontsize=8, frameon=False)
    figura.tight_layout(rect=(0, 0.07, 1, 1))
    figura.savefig(FIGURAS / "perdida.png", dpi=120)
    plt.close(figura)

    mlps = [nombre for nombre in CANDIDATAS if nombre.startswith("MLP")]
    mlp = min(mlps, key=lambda nombre: minimos[nombre][1])
    print(f"  MLP elegido: {mlp}")
    return {nombre: minimos[nombre][0]
            for nombre in (mlp, "LSTM (16 ocultas)", NOMBRE_HIBRIDO)}


def red(nombre, epocas, semilla=SEMILLA):
    """La fábrica de una red para con_tabla."""
    construir, secuencia = CANDIDATAS[nombre]
    return lambda: Red(construir, secuencia, epocas, semilla)


def modelo_red(nombre, epocas, semilla=SEMILLA):
    """La función modelo(entrenamiento, h) de cada red, el híbrido incluido."""
    if nombre == NOMBRE_HIBRIDO:
        return hibrido(epocas, semilla)
    return con_tabla(red(nombre, epocas, semilla))


SEMILLAS = (2026, 1, 7, 42, 11)


def repetir_con_semillas(serie, nombre, epocas, clasico_rmse):
    """La mejor red con cinco semillas, cada una por el backtest. Guarda
    resultados/semillas.csv y mide también el pronóstico promedio de las
    cinco, que no requiere entrenar nada más."""
    filas, pronosticos = [], []
    for semilla in SEMILLAS:
        grabados = []
        _, promedio = backtest(serie, grabar(modelo_red(nombre, epocas, semilla), grabados))
        pronosticos.append(grabados)
        filas.append({"semilla": semilla, "RMSE": round(promedio["RMSE"], 2),
                      "MAE": round(promedio["MAE"], 2), "MAPE": round(promedio["MAPE"], 2)})
        print(f"    semilla {semilla}: RMSE {promedio['RMSE']:.2f}, MAE {promedio['MAE']:.2f}, "
              f"MAPE {promedio['MAPE']:.2f}")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RESULTADOS / "semillas.csv", index=False)
    media, desv = tabla["RMSE"].mean(), tabla["RMSE"].std()
    print(f"  {nombre}, cinco semillas: RMSE medio {media:.2f}, desviación {desv:.2f} "
          f"(de {tabla['RMSE'].min():.2f} a {tabla['RMSE'].max():.2f})")
    print(f"  diferencia con el clásico ({clasico_rmse:.2f}): {media - clasico_rmse:+.2f}, "
          f"{abs(media - clasico_rmse) / desv:.1f} desviaciones")
    # El promedio de los cinco pronósticos en cada origen, como un pequeño ensamble.
    rmses = []
    for origen in range(len(pronosticos[0])):
        fechas = pronosticos[0][origen][0]
        media_p = np.mean([p[origen][1] for p in pronosticos], axis=0)
        rmses.append(rmse(serie[fechas].to_numpy(), media_p))
    print(f"  promediando los cinco pronósticos en cada origen: RMSE {np.mean(rmses):.2f}")


# ============================================================
# 5. La tabla y la elección
# ============================================================

def contar_parametros(ajustado):
    """Cuántos números guarda el modelo ajustado. En los clásicos y las redes
    son los parámetros; en KNN, los valores que memoriza; en SVR, los vectores
    de soporte y sus coeficientes; en los árboles, los nodos."""
    if isinstance(ajustado, Hibrido):
        return contar_parametros(ajustado.ajuste) + contar_parametros(ajustado.red_residuos)
    if hasattr(ajustado, "params"):
        return len(ajustado.params)
    if isinstance(ajustado, Red):
        return sum(p.numel() for p in ajustado.red.parameters())
    final = ajustado.steps[-1][1] if hasattr(ajustado, "steps") else ajustado
    if isinstance(final, KNeighborsRegressor):
        return final.n_samples_fit_ * final.n_features_in_
    if isinstance(final, SVR):
        return final.support_vectors_.size + final.dual_coef_.size + 1
    if isinstance(final, RandomForestRegressor):
        return sum(arbol.tree_.node_count for arbol in final.estimators_)
    if isinstance(final, XGBRegressor):
        return len(final.get_booster().trees_to_dataframe())
    return 0


# Lo que cada fila pronosticó en el backtest: {modelo: [(fechas, pronóstico)]}
# por origen, y sus métricas por origen. Sirven para los errores por mes y
# para contar en cuántos orígenes gana cada modelo, sin volver a entrenar.
PRONOSTICOS = {}
POR_ORIGEN = {}


def grabar(modelo, grabados):
    """El mismo modelo, que además anota cada pronóstico con sus fechas."""
    def grabado(entrenamiento, h):
        pronostico = np.asarray(modelo(entrenamiento, h))
        grabados.append((fechas_siguientes(entrenamiento, h), pronostico))
        return pronostico
    return grabado


def fila(nombre, serie, modelo):
    ULTIMO.clear()
    PRONOSTICOS[nombre] = []
    inicio = time.perf_counter()
    por_origen, promedio = backtest(serie, grabar(modelo, PRONOSTICOS[nombre]))
    segundos = time.perf_counter() - inicio
    POR_ORIGEN[nombre] = por_origen.set_index("origen")["RMSE"]
    parametros = contar_parametros(ULTIMO["modelo"]) if "modelo" in ULTIMO else 0
    print(f"  {nombre}: RMSE {promedio['RMSE']:.2f}, MAE {promedio['MAE']:.2f}, "
          f"MAPE {promedio['MAPE']:.2f}, {parametros} parámetros, {segundos:.1f} s")
    return {"modelo": nombre, "RMSE": round(promedio["RMSE"], 2),
            "MAE": round(promedio["MAE"], 2), "MAPE": round(promedio["MAPE"], 2),
            "parametros": parametros, "segundos": round(segundos, 1)}


def errores_por_mes(serie):
    """Error absoluto medio del backtest según el mes del año que se
    pronostica, y el mes que cada modelo pronostica peor."""
    tabla = {}
    for nombre, grabados in PRONOSTICOS.items():
        errores = pd.DataFrame([{"mes": fecha.month, "error": serie[fecha] - valor}
                                for fechas, pronostico in grabados
                                for fecha, valor in zip(fechas, pronostico)])
        tabla[nombre] = errores.groupby("mes")["error"].apply(lambda e: e.abs().mean())
        sesgo = errores.groupby("mes")["error"].mean()
        peor = tabla[nombre].idxmax()
        empatados = list(tabla[nombre].index[tabla[nombre].round(0) == round(tabla[nombre][peor])])
        print(f"  {nombre}: peor mes {peor} (error absoluto medio {tabla[nombre][peor]:.0f}, "
              f"sesgo {sesgo[peor]:+.0f}"
              f"{'; empata con ' + str([m for m in empatados if m != peor]) if len(empatados) > 1 else ''}"
              f"); mejor mes {tabla[nombre].idxmin()} ({tabla[nombre].min():.0f}); "
              f"sesgo de todo el backtest {errores['error'].mean():+.0f}; "
              f"meses del año con sesgo negativo: {int((sesgo < 0).sum())} de 12")
    tabla = pd.DataFrame(tabla).round(0).astype(int)
    tabla.to_csv(RESULTADOS / "errores_por_mes.csv")


def victorias_por_origen():
    """En cuántos de los 13 orígenes tiene cada modelo el RMSE más bajo."""
    tabla = pd.DataFrame(POR_ORIGEN)
    tabla.round(2).to_csv(RESULTADOS / "rmse_por_origen.csv")
    ganador = tabla.idxmin(axis=1)
    print("  orígenes ganados:", ganador.value_counts().to_dict())
    print("  ganador de cada origen:", {f"{o:%Y-%m}": g for o, g in ganador.items()})


def graficar_pronosticos(serie, modelos):
    """Pronóstico desde el último origen del backtest de cada modelo elegido."""
    entrenamiento, real = serie.iloc[:-12], serie.iloc[-12:]
    figura, eje = plt.subplots(figsize=(9, 3.6))
    eje.plot(serie.index[-36:], serie.iloc[-36:].to_numpy(), color="black", label="real")
    for nombre, modelo in modelos.items():
        pronostico = modelo(entrenamiento, 12)
        eje.plot(real.index, pronostico, marker="o", markersize=3,
                 label=f"{nombre} (RMSE {rmse(real, pronostico):.1f})")
    eje.set_ylabel("millones de dólares")
    eje.set_title("Pronóstico a 12 meses desde el último origen")
    eje.legend(fontsize=8, loc="lower left")
    eje.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(FIGURAS / "pronosticos.png", dpi=120)
    plt.close(figura)


def pendiente(parte, error):
    print(f"  pendiente: {parte} ({error})")


def main():
    inicio = time.perf_counter()
    cruda = cargar_serie(ARCHIVO, FECHA, VALOR)
    print(f"Serie: {len(cruda)} meses, de {cruda.index[0]:%Y-%m} a "
          f"{cruda.index[-1]:%Y-%m}, {cruda.isna().sum()} vacíos")
    serie = preparar(cruda)
    graficar_serie(serie, cruda)

    print("1. Línea base y modelo a superar")
    filas = [fila("estacional ingenuo", serie,
                  lambda t, h: estacional_ingenuo(t, h, PERIODO))]
    clasico = modelo_clasico(serie)
    filas.append(fila(NOMBRE_CLASICO, serie, clasico))
    print("  coeficientes en el último origen (en miles de millones):",
          ULTIMO["modelo"].params.round(4).to_dict())
    elegidos_para_figura = {NOMBRE_CLASICO: clasico}
    revisar_residuos_clasico(serie)

    print("2. Tabla supervisada")
    X, z = filas_completas(serie)
    print(f"  columnas ({X.shape[1]}): {list(X.columns)}")
    print(f"  filas completas con toda la serie: {len(X)} de {len(serie)}; las "
          f"primeras {len(serie) - len(X)} no tienen sus rezagos")
    print(f"  objetivo {OBJETIVO}: media {z.mean() * ESCALA:.0f}, desviación "
          f"{z.std() * ESCALA:.0f} millones")
    dif = serie.diff(PERIODO)
    tramos = {"1993-2019": dif["1993":"2019"], "2020-2021": dif["2020":"2021"],
              "2022 a 2024-08": dif["2022":"2024-08"],
              "backtest (2024-09 a 2026-08)": dif.iloc[-N_PRUEBA:]}
    print("  diferencia con hace 12 meses, media por tramo (millones):",
          {nombre: round(tramo.mean()) for nombre, tramo in tramos.items()})
    por_anio = dif.groupby(dif.index.year).mean().dropna()
    print("  media por año desde 2019:",
          {anio: round(v) for anio, v in por_anio.loc[2019:].items()})
    print("  años con la media negativa desde 1993:", list(por_anio.index[por_anio < 0]))
    comprobar_sin_fuga(serie)
    comparar_objetivos(serie)

    print("3. Aprendizaje automático")
    elegidos = ajustar_hiperparametros(serie)
    graficar_importancia(serie, elegidos)
    modelos_aa = {nombre: con_tabla(lambda f=fabrica, p=elegidos[nombre]: f(**p))
                  for nombre, (fabrica, _) in REJILLAS.items()}
    filas_aa = [fila(nombre, serie, modelo) for nombre, modelo in modelos_aa.items()]
    filas += filas_aa
    mejor_aa = min(filas_aa, key=lambda f: f["RMSE"])["modelo"]
    elegidos_para_figura[mejor_aa] = modelos_aa[mejor_aa]
    revisar_svr(serie, elegidos["SVR"])

    print("4. Aprendizaje profundo")
    epocas = validar_redes(serie)
    filas_red = [fila(f"{nombre}, {e} épocas", serie, modelo_red(nombre, e))
                 for nombre, e in epocas.items()]
    filas += filas_red
    mejor = min(zip(epocas, filas_red), key=lambda par: par[1]["RMSE"])[0]
    elegidos_para_figura[mejor] = modelo_red(mejor, epocas[mejor])
    print(f"  mejor red: {mejor}; se repite con cinco semillas")
    repetir_con_semillas(serie, mejor, epocas[mejor], filas[1]["RMSE"])

    print("5. La tabla")
    tabla = pd.DataFrame(filas).sort_values("RMSE")
    tabla.to_csv(RESULTADOS / "metricas.csv", index=False)
    print(tabla.to_string(index=False))
    print("Mejor modelo por RMSE:", tabla.iloc[0]["modelo"])
    filas_ultimo = len(filas_completas(serie.iloc[:-12])[0])
    print(f"  meses de entrenamiento: {len(serie) - N_PRUEBA} en el primer origen, "
          f"{len(serie) - 12} en el último; filas de la tabla en el último origen: "
          f"{filas_ultimo}")
    print("  parámetros por fila de entrenamiento (último origen):",
          {f["modelo"]: round(f["parametros"] / filas_ultimo, 2) for f in filas})
    filas_residuos = len(filas_completas(residuos(serie.iloc[:-12])[1], "nivel")[0])
    print(f"  filas de residuos del híbrido en el último origen: {filas_residuos}")
    victorias_por_origen()
    print("Errores por mes del año en el backtest (error = real - pronóstico):")
    errores_por_mes(serie)
    graficar_pronosticos(serie, elegidos_para_figura)
    print(f"Tiempo total: {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
