"""Tramos con el sensor de humedad foliar sospechoso de estar atascado.

Nació de comprobar a mano los datos de las tres estaciones: Inorde tuvo 35 días
seguidos (21-feb a 29-mar) marcando la hoja mojada sin secarse ni una hora, con
lecturas de HR tan bajas como el 18%. Una hoja no puede estar mojada con el aire
así de seco; es un sensor colgado, no clima.

Los rangos detectados se EXCLUYEN por defecto: es más probable que un tramo
sospechoso sea un sensor colgado que un dato bueno, así que por prudencia no
entran ni en el entrenamiento ni en las métricas. Aun así se pueden reincluir
uno a uno desde la interfaz, porque el criterio puede tener falsos positivos
(una niebla persistente real también daría una racha larga) y porque, con años
de datos por delante, conviene poder revisarlos en vez de que desaparezcan solos.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from app.modules.data_import.excel_parser import ImportedObservation

# Una hoja "mojada" con el aire por debajo de esto es fisicamente improbable:
# es el umbral que destapó el sensor de Inorde (llegó a verse con HR=18%).
IMPOSSIBLE_RH_MAX = 70.0

# Una racha pegada a 60 min de al menos esto (3 días) es CANDIDATA a sensor colgado,
# pero NO se marca por su duración: en un temporal atlántico de invierno/primavera la
# hoja puede estar mojada varios días seguidos de forma legítima (indicación de L. Meno,
# agrónomo). El criterio es la HUMEDAD RELATIVA, no los días —igual que en el detector de
# seco, se marca solo cuando el tiempo CONTRADICE la lectura—. Una racha larga a 60 min
# solo es sospechosa si en algún momento el aire estuvo demasiado seco para sostener la
# mojadura: si eso pasa y el sensor SIGUE marcando 60, estaba colgado. Si la HR se
# mantuvo alta toda la racha, se conserva (mojadura real por lluvia), sea de 3 o 17 días.
STUCK_RUN_HOURS = 72
# Horas con HR por debajo de IMPOSSIBLE_RH_MAX dentro de la racha para considerarla
# colgada. Se auditó el histórico: las rachas reales por temporal tienen 0 horas de aire
# seco; las colgadas tienen desde 6 h (Inorde ene-2025) hasta el 76%.
STUCK_RUN_DRY_HOURS = 6

# --- Atascado en SECO (el modo de fallo espejo del anterior) ---
# Durante mucho tiempo solo se detectaba el sensor colgado en MOJADO. Un sensor que
# reporte 0 pasa igual de inadvertido y es igual de dañino, porque las etiquetas de
# referencia se vuelven silenciosamente falsas. Se encontró así una racha de 50 días
# secos en Rus (feb-abr 2025) con la HR media al 84,6%.
#
# El criterio es MÁS EXIGENTE que el de atascado en mojado, y la asimetría es
# deliberada: 72 h clavadas en 60 min no las produce la naturaleza, pero 72 h secas
# son de lo más normal. Hace falta además que el aire haya estado saturado buena
# parte del tramo: si la HR estuvo alta la mitad de las horas y la hoja no se mojó
# ni una vez en una semana, el sensor no está midiendo.
DRY_RUN_HOURS = 168          # 7 días seguidos por debajo del umbral de mojadura
DRY_RUN_SATURATED_SHARE = 0.5  # y al menos esta fracción de horas con HR alta
SATURATED_RH_MIN = 90.0

# --- Higrómetro sospechoso ---
# En Inorde (ene-may 2022) y Rus (abr-jun 2025) la HR MEDIA cae al 36% y 42% durante
# meses. En un clima oceánico húmedo eso no es meteorología: es el propio higrómetro.
# Importa porque la HR no es solo una variable más, es la principal predictora: si
# está corrupta, lo están las ENTRADAS, no solo las etiquetas.
IMPLAUSIBLE_RH_WINDOW_DAYS = 30
IMPLAUSIBLE_RH_MEAN = 50.0

_GAP_TOLERANCE = dt.timedelta(hours=1, minutes=5)  # huecos de datos rompen la racha


@dataclass
class SuspectRange:
    start: dt.date
    end: dt.date
    reason: str
    source: str = "auto"  # "auto" | "manual"
    excluded: bool = True  # excluido por defecto: ver docstring del módulo

    def contains(self, day: dt.date) -> bool:
        return self.start <= day <= self.end


def detect_suspect_ranges(observations: list[ImportedObservation]) -> list[SuspectRange]:
    """Cuatro señales independientes, cada una agrupada en rangos de fechas.

    Las dos primeras miran el sensor colgado en MOJADO; la tercera, colgado en SECO;
    la cuarta, el higrómetro. Conviene que sean independientes: cada una detecta un
    modo de fallo distinto y ninguna cubre a las demás.
    """
    ordered = sorted(observations, key=lambda o: o.timestamp)
    ranges: list[SuspectRange] = []
    ranges.extend(_detect_wet_with_dry_air(ordered))
    ranges.extend(_detect_stuck_runs(ordered))
    ranges.extend(_detect_stuck_dry_runs(ordered))
    ranges.extend(_detect_implausible_humidity(ordered))
    return sorted(ranges, key=lambda r: r.start)


def _detect_wet_with_dry_air(ordered: list[ImportedObservation]) -> list[SuspectRange]:
    days = sorted(
        {
            o.timestamp.date()
            for o in ordered
            if o.leaf_wetness_minutes is not None
            and o.leaf_wetness_minutes >= 55
            and o.relative_humidity_pct is not None
            and o.relative_humidity_pct < IMPOSSIBLE_RH_MAX
        }
    )
    return _merge_consecutive_days(
        days, "Hoja mojada con humedad del aire muy baja: posible sensor atascado."
    )


def _detect_stuck_runs(ordered: list[ImportedObservation]) -> list[SuspectRange]:
    """Rachas largas pegadas a 60 min DURANTE LAS CUALES el aire estuvo seco.

    No basta con la duración: una racha larga solo es sospechosa si en algún momento la
    HR bajó lo suficiente como para que la hoja no pudiera seguir mojada (y el sensor,
    pese a ello, siguió marcando 60). Si la HR se mantuvo alta toda la racha, se conserva:
    puede ser mojadura real por temporal (ver nota en las constantes). El criterio es la
    HR, no los días.
    """
    ranges: list[SuspectRange] = []
    run: list[ImportedObservation] = []
    previous_ts: dt.datetime | None = None

    def flush() -> None:
        if len(run) >= STUCK_RUN_HOURS:
            horas_secas = sum(
                1
                for o in run
                if o.relative_humidity_pct is not None
                and o.relative_humidity_pct < IMPOSSIBLE_RH_MAX
            )
            if horas_secas >= STUCK_RUN_DRY_HOURS:
                ranges.append(
                    SuspectRange(
                        start=run[0].timestamp.date(),
                        end=run[-1].timestamp.date(),
                        reason=(
                            f"Racha de {len(run)} horas pegada a 60 min con {horas_secas} h "
                            f"de aire seco (HR<{IMPOSSIBLE_RH_MAX:.0f}%): sensor atascado."
                        ),
                    )
                )
        run.clear()

    for o in ordered:
        if previous_ts is not None and (o.timestamp - previous_ts) > _GAP_TOLERANCE:
            flush()  # un hueco en los datos rompe la racha
        if o.leaf_wetness_minutes == 60:
            run.append(o)
        else:
            flush()
        previous_ts = o.timestamp
    flush()

    return ranges


def _detect_stuck_dry_runs(ordered: list[ImportedObservation]) -> list[SuspectRange]:
    """Rachas largas sin mojadura con el aire saturado buena parte del tiempo.

    Espejo de `_detect_stuck_runs`. Ver la nota sobre la asimetría de umbrales en las
    constantes: una semana seca es normal, una semana seca con la HR por encima del
    90% la mitad de las horas no lo es.
    """
    ranges: list[SuspectRange] = []
    run: list[ImportedObservation] = []
    previous_ts: dt.datetime | None = None

    def flush() -> None:
        if len(run) >= DRY_RUN_HOURS:
            humidities = [o.relative_humidity_pct for o in run if o.relative_humidity_pct is not None]
            if humidities:
                saturated = sum(1 for x in humidities if x >= SATURATED_RH_MIN)
                share = saturated / len(humidities)
                if share >= DRY_RUN_SATURATED_SHARE:
                    ranges.append(
                        SuspectRange(
                            start=run[0].timestamp.date(),
                            end=run[-1].timestamp.date(),
                            reason=(
                                f"Racha de {len(run)} horas seguidas sin mojadura con el "
                                f"{share:.0%} de las horas a HR>={SATURATED_RH_MIN:.0f}%: "
                                "posible sensor atascado en seco."
                            ),
                        )
                    )
        run.clear()

    for o in ordered:
        if previous_ts is not None and (o.timestamp - previous_ts) > _GAP_TOLERANCE:
            flush()
        if o.leaf_wetness_minutes is not None and o.leaf_wetness_minutes < 30:
            run.append(o)
        else:
            flush()
        previous_ts = o.timestamp
    flush()

    return ranges


def _detect_implausible_humidity(ordered: list[ImportedObservation]) -> list[SuspectRange]:
    """Ventanas largas con la HR media imposiblemente baja para un clima oceánico.

    A diferencia de las otras tres señales, esta no cuestiona las etiquetas sino las
    ENTRADAS: si el higrómetro miente, mienten los predictores de todos los modelos.
    """
    valid = [o for o in ordered if o.relative_humidity_pct is not None]
    window = IMPLAUSIBLE_RH_WINDOW_DAYS * 24
    if len(valid) < window:
        return []

    days: set[dt.date] = set()
    total = 0.0
    for index, o in enumerate(valid):
        total += o.relative_humidity_pct
        if index >= window:
            total -= valid[index - window].relative_humidity_pct
        if index >= window - 1 and total / window < IMPLAUSIBLE_RH_MEAN:
            days.update(v.timestamp.date() for v in valid[index - window + 1 : index + 1])

    return _merge_consecutive_days(
        sorted(days),
        f"Media de HR por debajo del {IMPLAUSIBLE_RH_MEAN:.0f}% durante "
        f"{IMPLAUSIBLE_RH_WINDOW_DAYS} días: higrómetro sospechoso.",
    )


def _merge_consecutive_days(days: list[dt.date], reason: str) -> list[SuspectRange]:
    if not days:
        return []
    ranges = []
    start = previous = days[0]
    for day in days[1:]:
        if (day - previous).days <= 1:
            previous = day
            continue
        ranges.append(SuspectRange(start, previous, reason))
        start = previous = day
    ranges.append(SuspectRange(start, previous, reason))
    return ranges


def filter_excluded(
    observations: list[ImportedObservation], ranges: list[SuspectRange]
) -> list[ImportedObservation]:
    """Descarta las observaciones que caen en algún rango marcado como excluded."""
    excluded_ranges = [r for r in ranges if r.excluded]
    if not excluded_ranges:
        return observations
    return [
        o
        for o in observations
        if not any(r.contains(o.timestamp.date()) for r in excluded_ranges)
    ]
