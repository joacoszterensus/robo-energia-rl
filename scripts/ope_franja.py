"""Barre propensiones, cobertura y OPE en los pueblos de validación de producción."""

import argparse
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import norm, t
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from robo_energia.evaluacion import (  # noqa: E402
    SEMILLA_MUESTREO, evaluar_politicas, fabrica_de_pueblos, media_por_pueblo, referencias, sin_estimador,
)
from robo_energia.historial import ConfigCriterio, CriterioActual, cargar_pueblo, splits_efectivos  # noqa: E402
from robo_energia.metodos.clasificador import armar_dataset  # noqa: E402
from robo_energia.motivos import cargar_politica, postergadas_por_memoria  # noqa: E402
from robo_energia.ope import LogitCondicional, estimar_decisiones, softmax_disponibles  # noqa: E402
from robo_energia.registro import cargar_config, guardar_csv  # noqa: E402

HISTORIAL = RAIZ / "data/processed/historial"
MODELOS = RAIZ.parent / "elec-datos/runs/20261217T224627Z_datos46_base/modelos"
SALIDA = RAIZ / "outputs/results/ope_franja.csv"
VARIANTES = ("prod_e000", "prod_e005", "prod_e020")
SEMILLAS_MODELO = (0, 1, 2)
PROPENSIONES = ("verdadera", "todo", "sin_denuncias", "epsilon_desconocido")
UMBRAL = 5e-5  # Entre los pisos de exploración de e005 y e020 con 2.000 casas.
TRUNCAR = 20.0
COBERTURA_MINIMA = 0.90
ESS_MINIMO = 100
DIFERENCIA_PILOTO = 0.05
REFERENCIA = "criterio_e0"
OBJETIVO_PILOTO = "mezcla_0.5"
DENUNCIAS = {"denuncia_semana", "denuncias_4_semanas", "denuncias_12_semanas"}


@dataclass(frozen=True)
class Objetivo:
    temperatura: float
    modelo: str = "criterio"
    fraccion_modelo: float = 1.0

    def distribucion(self, componente, temperatura_criterio: float):
        candidata = componente(self.modelo, self.temperatura)
        if self.fraccion_modelo == 1:
            return candidata
        base = componente("criterio", temperatura_criterio)
        return (1 - self.fraccion_modelo) * base + self.fraccion_modelo * candidata


def objetivos(config: ConfigCriterio) -> dict[str, Objetivo]:
    return {
        REFERENCIA: Objetivo(config.temperatura),
        "criterio_t0.1": Objetivo(0.1),
        "criterio_topk": Objetivo(0),
        "gbm_t0.02": Objetivo(0.02, "gbm"),
        "gbm_t0.05": Objetivo(0.05, "gbm"),
        "gbm_t0.1": Objetivo(0.1, "gbm"),
        "gbm_topk": Objetivo(0, "gbm"),
        "logistica_t0.05": Objetivo(0.05, "logistica"),
        "logistica_topk": Objetivo(0, "logistica"),
        **{f"mezcla_{peso:g}": Objetivo(0.05, "gbm", peso) for peso in (0.25, 0.5, 0.75)},
    }


def componente(tipo, temperatura, puntajes, disponibles, postergadas):
    if tipo in postergadas:
        sin_memoria = disponibles & ~postergadas[tipo]
        disponibles = np.where(sin_memoria.any(axis=-1, keepdims=True), sin_memoria, disponibles)
    return softmax_disponibles(puntajes[tipo], disponibles, temperatura)


class PoliticaMuestreada:
    """Misma distribución que usa la OPE, con un generador por modelo y pueblo."""

    def __init__(self, objetivo, criterio, modelo, visitas_semana, rng):
        self.objetivo = objetivo
        self.criterio = criterio
        self.modelo = modelo
        self.visitas_semana = visitas_semana
        self.rng = rng
        self.puntajes = {}
        self.postergadas = {}

    def elegir(self, obs):
        tipo = self.objetivo.modelo
        if not self.puntajes or obs.visitas_restantes == self.visitas_semana:
            # Las features de las casas aún disponibles quedan fijas durante la semana.
            if tipo == "criterio" or self.objetivo.fraccion_modelo < 1:
                self.puntajes["criterio"] = self.criterio.puntajes(obs.features)
            if self.modelo is not None:
                self.puntajes[tipo] = self.modelo.puntajes(obs.features)
                postergadas = postergadas_por_memoria(self.modelo, obs.features)
                if postergadas is not None:
                    self.postergadas[tipo] = postergadas
        prob = self.objetivo.distribucion(
            lambda tipo, temp: componente(tipo, temp, self.puntajes, obs.disponibles, self.postergadas),
            self.criterio.config.temperatura,
        )
        return int(self.rng.choice(prob.size, p=prob))


def medir_en_vivo(manifiesto, validacion, familia, modelos):
    crear = fabrica_de_pueblos(manifiesto, "validacion")
    config = ConfigCriterio(**manifiesto["criterio"])
    visitas = manifiesto["visitas_por_semana"]
    refs = referencias(manifiesto)
    metricas, _ = evaluar_politicas(
        crear, validacion, sin_estimador({nombre: refs[nombre] for nombre in ("azar", "criterio", REFERENCIA)}),
    )

    def fabrica(objetivo, modelo, semilla_modelo):
        def crear_politica(pueblo, semilla):
            rng = np.random.default_rng([SEMILLA_MUESTREO, semilla_modelo, semilla])
            criterio = CriterioActual(pueblo.nombres_features, config, rng)
            return PoliticaMuestreada(objetivo, criterio, modelo, visitas, rng)
        return crear_politica

    for semilla in SEMILLAS_MODELO:
        fabricas = {}
        for nombre, objetivo in familia.items():
            if nombre == REFERENCIA or (objetivo.modelo == "criterio" and semilla != SEMILLAS_MODELO[0]):
                continue
            fabricas[nombre] = fabrica(objetivo, modelos[semilla].get(objetivo.modelo), semilla)
        filas, _ = evaluar_politicas(crear, validacion, sin_estimador(fabricas), {"semilla_modelo": semilla})
        metricas.extend(filas)
    return {nombre: media_por_pueblo(metricas, nombre, "aciertos_pct") for nombre in (*familia, "azar", "criterio")}


def features_propension(crudas, indices, escala_balance):
    """Suma a las columnas crudas las dos señales recortadas del criterio (#58)."""
    salida = np.empty((*crudas.shape[:-1], crudas.shape[-1] + 2))
    salida[..., :-2] = crudas
    salida[..., -2] = np.clip(1 - crudas[..., indices["cambio_consumo_propio"]].astype(float), 0, 1)
    balance = crudas[..., indices["balance_transformador_kwh"]].astype(float)
    salida[..., -1] = crudas[..., indices["balance_disponible"]] * np.clip(balance / escala_balance, 0, 1)
    return salida


def cargar_fotos(carpeta, semilla):
    pueblo = cargar_pueblo(carpeta / "entrenamiento" / f"pueblo_{semilla}.npz")
    return pueblo["fotos"][:, :-1].transpose(1, 2, 0), pueblo


def ajustar(carpeta, manifiesto, semillas):
    config = ConfigCriterio(**manifiesto["criterio"])
    nombres = manifiesto["features"]
    indices = {nombre: i for i, nombre in enumerate(nombres)}
    semanas = manifiesto["semanas"]
    fotos = np.empty((len(semillas) * semanas, manifiesto["n_casas"], len(nombres) + 2))
    acciones = []
    for i, semilla in enumerate(semillas):
        crudas, pueblo = cargar_fotos(carpeta, semilla)
        fotos[i * semanas:(i + 1) * semanas] = features_propension(crudas, indices, config.escala_balance_kwh)
        acciones.append(pueblo["accion"].reshape(semanas, -1))
    # Dividir por el desvío mejora el condicionamiento. Un desplazamiento común
    # a todas las casas se cancela en el softmax.
    escala = fotos.reshape(-1, fotos.shape[-1])[::32].std(axis=0)
    escala[escala == 0] = 1
    fotos /= escala
    acciones = np.concatenate(acciones)
    activas = tuple(i for i, nombre in enumerate(nombres) if nombre != "visitada_esta_semana")
    activas += (len(nombres), len(nombres) + 1)
    sin_denuncias = tuple(i for i in activas if i not in {indices[n] for n in DENUNCIAS if n in indices})
    propensiones = {}
    for nombre, columnas, epsilon in (
        ("todo", activas, config.epsilon),
        ("sin_denuncias", sin_denuncias, config.epsilon),
        ("epsilon_desconocido", activas, None),
    ):
        modelo = LogitCondicional.ajustar(fotos, acciones, epsilon=epsilon, columnas=columnas)
        propensiones[nombre] = LogitCondicional(modelo.coeficientes / escala, modelo.epsilon)
        print(f"  {nombre}: ε = {modelo.epsilon:.5f}", flush=True)
    del fotos
    supervisado = armar_dataset(carpeta, "entrenamiento", semillas)
    resultado = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    resultado.fit(supervisado.features, supervisado.hallazgo)
    return propensiones, resultado


def evaluar_pueblo(carpeta, semilla, criterio, familia, modelos, propensiones, resultado, indices):
    fotos, pueblo = cargar_fotos(carpeta, semilla)
    semanas, casas, n_features = fotos.shape
    acciones = pueblo["accion"].reshape(semanas, -1)
    hallazgos = pueblo["hallazgo"].reshape(acciones.shape)
    probabilidades_guardadas = pueblo["prob_accion"].reshape(acciones.shape)
    q = resultado.predict_proba(fotos.reshape(-1, n_features))[:, 1].reshape(semanas, casas)
    features = features_propension(fotos, indices, criterio.config.escala_balance_kwh)
    lineales = {nombre: features @ modelo.coeficientes for nombre, modelo in propensiones.items()}
    puntaje_criterio = criterio.puntajes(fotos.reshape(-1, n_features)).reshape(semanas, casas)
    puntajes, postergadas = {}, {}
    for s, por_tipo in modelos.items():
        puntajes[s] = {"criterio": puntaje_criterio}
        postergadas[s] = {}
        for tipo, modelo in por_tipo.items():
            puntajes[s][tipo] = modelo.puntajes(fotos.reshape(-1, n_features)).reshape(semanas, casas)
            mascara = postergadas_por_memoria(modelo, fotos.reshape(-1, n_features))
            if mascara is not None:
                postergadas[s][tipo] = mascara.reshape(semanas, casas)

    disponibles = np.ones((semanas, casas), dtype=bool)
    filas = np.arange(semanas)
    diagnostico = {nombre: np.empty_like(probabilidades_guardadas) for nombre in PROPENSIONES}
    contribuciones = {
        (politica, propension): np.zeros((*acciones.shape, 5))
        for politica in familia for propension in PROPENSIONES
    }
    piloto = {nombre: np.zeros(acciones.shape) for nombre in (REFERENCIA, OBJETIVO_PILOTO)}
    temp_criterio = criterio.config.temperatura
    epsilon = criterio.config.epsilon
    for visita, accion in enumerate(acciones.T):
        uniforme = disponibles / disponibles.sum(axis=1, keepdims=True)
        mu = {"verdadera": (1 - epsilon) * softmax_disponibles(puntaje_criterio, disponibles, temp_criterio)
              + epsilon * uniforme}
        for nombre, modelo in propensiones.items():
            suave = softmax_disponibles(lineales[nombre], disponibles)
            mu[nombre] = (1 - modelo.epsilon) * suave + modelo.epsilon * uniforme
        registrada = probabilidades_guardadas[:, visita]
        np.testing.assert_allclose(mu["verdadera"][filas, accion], registrada, rtol=1e-12, atol=0)
        mu["verdadera"][filas, accion] = registrada
        for nombre, propension in mu.items():
            diagnostico[nombre][:, visita] = propension[filas, accion]
        r = hallazgos[:, visita]
        for s in modelos:
            @cache
            def calcular(tipo, temperatura):
                return componente(tipo, temperatura, puntajes[s], disponibles, postergadas[s])

            for nombre, objetivo in familia.items():
                if objetivo.modelo == "criterio" and s != SEMILLAS_MODELO[0]:
                    continue
                divisor = 1 if objetivo.modelo == "criterio" else len(modelos)
                pi = objetivo.distribucion(calcular, temp_criterio)
                for tipo, propension in mu.items():
                    ope = estimar_decisiones(pi, propension, accion, r, q, umbral=UMBRAL, truncar=TRUNCAR)
                    truncadas = pi[filas, accion] > TRUNCAR * propension[filas, accion]
                    contribuciones[nombre, tipo][:, visita] += np.column_stack(
                        (ope.cobertura, ope.pesos, ope.ips, ope.dr, truncadas)
                    ) / divisor
                if epsilon > 0 and nombre in piloto:
                    ope = estimar_decisiones(pi, mu["verdadera"], accion, r, q, umbral=UMBRAL)
                    piloto[nombre][:, visita] += ope.dr / divisor
            calcular.cache_clear()
        disponibles[filas, accion] = False
    return contribuciones, diagnostico, (piloto[OBJETIVO_PILOTO] - piloto[REFERENCIA]).ravel()


def resumir_historial(carpeta, manifiesto, familia, modelos, vivo):
    split = splits_efectivos(manifiesto)
    propensiones, resultado = ajustar(carpeta, manifiesto, split["entrenamiento"])
    config = ConfigCriterio(**manifiesto["criterio"])
    nombres = tuple(manifiesto["features"])
    indices = {nombre: i for i, nombre in enumerate(nombres)}
    criterio = CriterioActual(nombres, config, np.random.default_rng(0))
    semillas = split["validacion"]
    datos = [evaluar_pueblo(carpeta, s, criterio, familia, modelos, propensiones, resultado, indices) for s in semillas]
    filas = []
    prop_real = np.concatenate([d[1]["verdadera"].ravel() for d in datos])
    for tipo in PROPENSIONES:
        prop = np.concatenate([d[1][tipo].ravel() for d in datos])
        ajuste = {
            "log_loss": -np.log(prop).mean(),
            "error_relativo_abs_medio_pct": 100 * np.mean(np.abs(prop / prop_real - 1)),
            "error_relativo_abs_mediano_pct": 100 * np.median(np.abs(prop / prop_real - 1)),
            "epsilon_estimado": propensiones[tipo].epsilon if tipo == "epsilon_desconocido" else "",
        }
        for politica in familia:
            por_pueblo = np.stack([d[0][politica, tipo].reshape(-1, 5) for d in datos])
            cobertura, peso, ips, dr, truncadas = por_pueblo.mean(axis=(0, 1))
            suma_pesos_cuadrados = np.square(por_pueblo[:, :, 1]).sum()
            ess = (peso * por_pueblo.shape[0] * por_pueblo.shape[1]) ** 2 / suma_pesos_cuadrados if peso else 0
            verdad = np.array([vivo[politica][s] for s in semillas])
            error_ips = 100 * por_pueblo[:, :, 2].mean(axis=1) - verdad
            error_dr = 100 * por_pueblo[:, :, 3].mean(axis=1) - verdad
            margen_t = t.ppf(0.975, len(semillas) - 1) / np.sqrt(len(semillas))
            filas.append({
                "historial": carpeta.name, "epsilon_historial": config.epsilon, "propension": tipo,
                "politica": politica, "visitas_validacion": len(prop_real), **ajuste,
                "cobertura_pct": 100 * cobertura, "ess_truncado": ess, "truncadas_pct": 100 * truncadas,
                "diagnostico": "no sé" if cobertura < COBERTURA_MINIMA or ess < ESS_MINIMO else "soporte suficiente",
                "verdad_pct": verdad.mean(), "ips_pct": 100 * ips, "dr_pct": 100 * dr,
                "error_ips_pp": error_ips.mean(), "error_ips_ic95_pp": margen_t * error_ips.std(ddof=1),
                "error_dr_pp": error_dr.mean(), "error_dr_ic95_pp": margen_t * error_dr.std(ddof=1),
            })
    piloto = None
    if config.epsilon > 0:
        varianza = np.concatenate([d[2] for d in datos]).var(ddof=1)
        visitas = int(np.ceil(norm.ppf(0.975)**2 * varianza / DIFERENCIA_PILOTO**2))
        piloto = {
            "historial": carpeta.name, "epsilon": config.epsilon, "varianza": varianza,
            "visitas": visitas, "al_azar": int(np.ceil(config.epsilon * visitas)),
        }
    return filas, piloto


def tabla_md(filas, pilotos, vivo):
    acierto_azar = np.mean(list(vivo["azar"].values()))
    acierto_criterio = np.mean(list(vivo["criterio"].values()))
    lineas = [
        "# Evaluar antes de desplegar (#47, parte 1)", "",
        "Ajuste en los pueblos 1000–1039 y evaluación en 1040–1049. La OPE de bandido usa los estados del historial",
        "e ignora los cambios de estado que produciría la política objetivo. La verdad viene de episodios en vivo.",
        "Las políticas de GBM y logística usan las tres semillas guardadas de la tanda de #46. Las temperaturas",
        "operan sobre la probabilidad de hallazgo cruda. Las mezclas usan el criterio ε = 0 y GBM T = 0,05.",
        "El límite top-k desempata por índice. Los modelos conservan la regla sin revisita.", "",
        f"Umbral de propensión {UMBRAL:g}, tope de peso {TRUNCAR:g}. «No sé» si la cobertura media queda por debajo de",
        f"{COBERTURA_MINIMA:.0%} o el tamaño efectivo de muestra (ESS) truncado cae por debajo de {ESS_MINIMO}.",
        "Es una regla de diagnóstico, incluso cuando la propensión es estimada. El CSV conserva IPS y DR también",
        "en esos casos, con el error contra verdad y el margen IC95 pareado por pueblo.", "",
        "## Propensión en validación", "",
        "Log-loss de la elección observada y error relativo absoluto contra la propensión registrada de esa casa.",
        "El logit con todas las señales y el que omite las denuncias usan ε conocido. El tercero lo ajusta.",
        "La comparación con todo incluye la caída y el balance recortados que usa el criterio.", "",
        "| Historial | Propensión | Log-loss | Error relativo medio | Mediano | ε ajustado |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for fila in filas:
        if fila["politica"] == REFERENCIA:
            eps = fila["epsilon_estimado"]
            texto_eps = f"{eps:.4f}" if eps != "" else "—"
            lineas.append(
                f"| {fila['historial']} | {fila['propension']} | {fila['log_loss']:.3f} | "
                f"{fila['error_relativo_abs_medio_pct']:.2f} % | {fila['error_relativo_abs_mediano_pct']:.2f} % | "
                f"{texto_eps} |"
            )
    lineas.extend(["", "## Error de DR en puntos porcentuales", "", "El asterisco marca «no sé» según el diagnóstico.", ""])
    por_clave = {(f["historial"], f["politica"], f["propension"]): f for f in filas}
    for variante in VARIANTES:
        lineas.extend([
            f"### {variante}", "",
            "| Política | Acierto vivo | Cobertura verdadera | DR verdadera | DR todo | DR sin denuncias | DR ε ajustado |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for nombre in vivo:
            if nombre in ("azar", "criterio"):
                continue
            base = por_clave[variante, nombre, "verdadera"]
            celdas = []
            for tipo in PROPENSIONES:
                f = por_clave[variante, nombre, tipo]
                marca = "*" if f["diagnostico"] == "no sé" else ""
                celdas.append(f"{f['error_dr_pp']:+.2f}{marca}")
            lineas.append(
                f"| {nombre} | {base['verdad_pct']:.2f} % | {base['cobertura_pct']:.1f} % | "
                + " | ".join(celdas) + " |"
            )
        lineas.append("")
    lineas.extend([
        "## Tamaño de piloto", "",
        f"Varianza muestral por decisión de DR({OBJETIVO_PILOTO}) − DR({REFERENCIA}), con propensión conocida y",
        "pesos sin recorte para el cálculo de precisión. Visitas totales = techo(1,96² × varianza / 0,05²).",
        "Es la cuenta para un margen IC95 de 5 puntos bajo independencia entre visitas. La fracción ε del",
        "total corresponde a la exploración uniforme. La correlación dentro de un pueblo y los pesos extremos",
        "pueden aumentar el tamaño requerido. Este cálculo no fija la potencia ni corrige el cambio de estados.", "",
        "| Historial | Varianza DR pareada | Visitas con propensión conocida | De ellas, al azar (esperadas, redondeadas) |",
        "|---|---:|---:|---:|",
    ])
    for fila in pilotos:
        lineas.append(
            f"| {fila['historial']} | {fila['varianza']:.4f} | {fila['visitas']:,} | {fila['al_azar']:,} |"
        )
    costo = acierto_criterio - acierto_azar
    lineas.extend([
        "", f"En validación de prod_e005, el azar dio {acierto_azar:.2f} % y el criterio dio {acierto_criterio:.2f} %.",
        f"Mandar 1 de cada 20 visitas al azar te cuesta {costo / 20:.2f} hallazgos esperados cada 100 visitas,",
        f"si cada reemplazo cuesta la diferencia medida de {costo:.2f} puntos. Con 1 de cada 5, cuesta {costo / 5:.2f}.",
    ])
    return "\n".join(lineas) + "\n"


def correr(raiz_historial, ruta_modelos, salida):
    inicio = time.perf_counter()
    manifiestos = {v: cargar_config(raiz_historial / v / "manifiesto.yaml") for v in VARIANTES}
    base = manifiestos["prod_e005"]
    config = ConfigCriterio(**base["criterio"])
    validacion = splits_efectivos(base)["validacion"]
    for otro in manifiestos.values():
        for clave in ("features", "parametros", "fuente_consumos", "grupo_hogares", "semanas", "visitas_por_semana"):
            if otro[clave] != base[clave]:
                raise ValueError(f"Los historiales difieren en {clave}.")
        if splits_efectivos(otro)["validacion"] != validacion:
            raise ValueError("Los historiales deben compartir los pueblos de validación.")
    modelos = {
        s: {tipo: cargar_politica(ruta_modelos / f"{tipo}_s{s}.joblib", "prob_sin_revisita", base["features"])
            for tipo in ("gbm", "logistica")}
        for s in SEMILLAS_MODELO
    }
    familia = objetivos(config)
    print("Políticas en vivo (10 pueblos de validación).", flush=True)
    vivo = medir_en_vivo(base, validacion, familia, modelos)
    filas, pilotos = [], []
    for variante in VARIANTES:
        print(f"{variante}: ajuste y OPE.", flush=True)
        resumen, piloto = resumir_historial(raiz_historial / variante, manifiestos[variante], familia, modelos, vivo)
        filas.extend(resumen)
        if piloto is not None:
            pilotos.append(piloto)
    salida.parent.mkdir(parents=True, exist_ok=True)
    guardar_csv(salida, filas)
    salida.with_suffix(".md").write_text(tabla_md(filas, pilotos, vivo), encoding="utf-8")
    print(f"{len(filas)} filas en {salida} ({time.perf_counter() - inicio:.0f} s).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historial", type=Path, default=HISTORIAL)
    parser.add_argument("--modelos", type=Path, default=MODELOS)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    args = parser.parse_args(argv)
    with threadpool_limits(limits=1):
        correr(args.historial, args.modelos, args.salida)


if __name__ == "__main__":
    main()
