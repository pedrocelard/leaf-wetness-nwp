"""Parseo de exportaciones Excel de estaciones meteorológicas a observaciones normalizadas.

Soporta dos formatos:
  1. SpreadsheetML (el XML de Excel 2003, a veces con extensión .xls a pesar de no
     ser un binario BIFF real) con dos filas de cabecera agrupadas por variable —
     es el formato que exportan estaciones tipo la de example_data/.
  2. Fallback genérico para .xlsx/.xls reales de una sola fila de cabecera,
     emparejando columnas por palabras clave (para otros proveedores futuros).
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

_SS_NS = "urn:schemas-microsoft-com:office:spreadsheet"
_NS = {"ss": _SS_NS}


@dataclass
class ImportedObservation:
    timestamp: dt.datetime
    temperature_c: float | None = None
    temperature_max_c: float | None = None
    temperature_min_c: float | None = None
    dew_point_c: float | None = None
    delta_t_c: float | None = None
    vpd_kpa: float | None = None
    relative_humidity_pct: float | None = None
    relative_humidity_max_pct: float | None = None
    relative_humidity_min_pct: float | None = None
    rainfall_mm: float | None = None
    wind_speed_ms: float | None = None
    leaf_wetness_minutes: float | None = None
    # Variables derivadas precalculadas (p. ej. retardos). Se rellena aparte,
    # tras cargar y ordenar la serie de cada estación (ver app/wetness/features.py),
    # porque los retardos dependen del orden temporal y no de la fila en sí.
    features_extra: dict | None = None

    @property
    def leaf_wetness_pct(self) -> float | None:
        if self.leaf_wetness_minutes is None:
            return None
        return round(min(100.0, max(0.0, self.leaf_wetness_minutes / 60 * 100)), 1)


class ExcelImportError(Exception):
    pass


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c))


def _norm(text: str | None) -> str:
    return _strip_accents((text or "").strip().lower())


def parse_excel(path: str | Path) -> list[ImportedObservation]:
    path = Path(path)
    try:
        return _parse_spreadsheet_ml(path)
    except (ET.ParseError, _NotSpreadsheetMLError):
        return _parse_generic_single_header(path)


class _NotSpreadsheetMLError(Exception):
    pass


def _parse_spreadsheet_ml(path: Path) -> list[ImportedObservation]:
    raw = path.read_bytes().lstrip(b"\xef\xbb\xbf")
    stripped = raw.lstrip()
    if not stripped.startswith(b"<?xml") and not stripped.startswith(b"<Workbook"):
        raise _NotSpreadsheetMLError

    root = ET.fromstring(raw)
    worksheet = root.find("ss:Worksheet", _NS)
    if worksheet is None:
        raise _NotSpreadsheetMLError
    table = worksheet.find("ss:Table", _NS)
    rows = table.findall("ss:Row", _NS)
    if len(rows) < 3:
        raise _NotSpreadsheetMLError

    group_row, sub_row, *data_rows = rows
    column_keys = _resolve_spreadsheet_ml_columns(group_row, sub_row)

    observations: list[ImportedObservation] = []
    for row in data_rows:
        values = _row_values(row)
        fields: dict[str, object] = {}
        timestamp = None
        for (key, unit), value in zip(column_keys, values):
            if key is None or value is None or value == "":
                continue
            if key == "timestamp":
                timestamp = _parse_timestamp(value)
                continue
            number = _to_float(value)
            if number is not None:
                fields[key] = _convert(key, unit, number)
        if timestamp is not None:
            observations.append(ImportedObservation(timestamp=timestamp, **fields))

    return observations


def _row_values(row) -> list[str | None]:
    values = []
    for cell in row.findall("ss:Cell", _NS):
        data = cell.find("ss:Data", _NS)
        values.append(data.text if data is not None else None)
    return values


def _resolve_spreadsheet_ml_columns(group_row, sub_row) -> list[str | None]:
    """Expande la fila de grupos (con celdas MergeAcross) para alinearla 1:1 con
    la fila de subcabeceras, y devuelve la clave de campo normalizada por columna.
    """
    expanded_groups: list[str | None] = []
    for cell in group_row.findall("ss:Cell", _NS):
        data = cell.find("ss:Data", _NS)
        label = data.text if data is not None else None
        span = int(cell.get(f"{{{_SS_NS}}}MergeAcross", "0")) + 1
        expanded_groups.extend([label] * span)

    sub_labels = [
        (cell.find("ss:Data", _NS).text if cell.find("ss:Data", _NS) is not None else None)
        for cell in sub_row.findall("ss:Cell", _NS)
    ]

    keys: list[tuple[str | None, str]] = []
    for group_label, sub_label in zip(expanded_groups, sub_labels):
        keys.append((_map_column(group_label, sub_label), _extract_unit(group_label)))
    return keys


def _extract_unit(group_label: str | None) -> str:
    """La unidad viene entre corchetes en la cabecera de grupo ('Humedad Foliar
    [mín]', 'Velocidad Del Viento [km/h]'). Hay que mirarla: la misma magnitud
    llega en unidades distintas según la estación."""
    match = re.search(r"\[([^\]]+)\]", group_label or "")
    return _norm(match.group(1)) if match else ""


def _convert(field: str, unit: str, value: float) -> float:
    """Lleva el valor a la unidad que declara el nombre del campo."""
    if field == "leaf_wetness_minutes" and unit in ("h", "hora", "horas"):
        return value * 60
    if field == "wind_speed_ms" and unit not in ("m/s", "ms"):
        return value / 3.6  # el export lo da en km/h
    if field in ("temperature_c", "temperature_max_c", "temperature_min_c", "dew_point_c",
                 "delta_t_c") and unit in ("f", "°f"):
        return (value - 32) * 5 / 9
    return value


def _map_column(group_label: str | None, sub_label: str | None) -> str | None:
    group = _norm(group_label)
    sub = _norm(sub_label)

    if not group and sub in ("fecha / hora", "fecha", "fecha/hora"):
        return "timestamp"

    is_avg = sub in ("promedio", "avg", "average", "media")
    is_max = sub in ("max", "maximo")
    is_min = sub in ("min", "minimo")
    is_sum = sub in ("sum", "suma")
    is_time = sub in ("tiempo", "time", "duracion")

    if "aire" in group or ("temperatura" in group and "rocio" not in group):
        if is_avg:
            return "temperature_c"
        if is_max:
            return "temperature_max_c"
        if is_min:
            return "temperature_min_c"
    elif "rocio" in group:
        if is_avg:
            return "dew_point_c"
    elif (
        # Cada estación lo titula a su manera: 'DPV', 'Déficit Presión Vapor'…
        "dpv" in group
        or "vpd" in group
        or "presion vapor" in group
        or "vapour pressure" in group
        or "vapor pressure" in group
    ):
        if is_avg:
            return "vpd_kpa"
    elif "relativa" in group:
        if is_avg:
            return "relative_humidity_pct"
        if is_max:
            return "relative_humidity_max_pct"
        if is_min:
            return "relative_humidity_min_pct"
    elif "precipit" in group or "lluvia" in group:
        if is_sum or is_avg:
            return "rainfall_mm"
    elif "foliar" in group:
        if is_time or is_avg:
            return "leaf_wetness_minutes"
    elif "delta" in group:
        if is_avg:
            return "delta_t_c"
    elif "viento" in group or "wind" in group:
        if is_avg:
            return "wind_speed_ms"

    return None


def _parse_timestamp(value: str) -> dt.datetime | None:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"):
        try:
            return dt.datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _to_float(value: str) -> float | None:
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return None


# --- Fallback genérico: .xlsx/.xls reales con una sola fila de cabecera ---

_GENERIC_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("timestamp", ("fecha", "hora", "timestamp", "date")),
    ("temperature_c", ("temperatura", "temp", "aire")),
    ("relative_humidity_pct", ("humedad relativa", "humedad", "hr ", "rh")),
    ("rainfall_mm", ("precipit", "lluvia", "rain")),
    ("wind_speed_ms", ("viento", "wind")),
    ("leaf_wetness_minutes", ("foliar", "leaf")),
]


def _parse_generic_single_header(path: Path) -> list[ImportedObservation]:
    rows = _read_generic_rows(path)
    if not rows:
        raise ExcelImportError("El archivo no contiene filas de datos.")

    header = [_norm(str(v)) for v in rows[0]]
    column_keys: list[str | None] = []
    used_keys: set[str] = set()
    for header_cell in header:
        matched = None
        for key, keywords in _GENERIC_KEYWORDS:
            if key in used_keys:
                continue
            if any(keyword in header_cell for keyword in keywords):
                matched = key
                break
        column_keys.append(matched)
        if matched:
            used_keys.add(matched)

    if "timestamp" not in used_keys:
        raise ExcelImportError(
            "No se ha encontrado una columna de fecha/hora reconocible en el archivo."
        )

    observations = []
    for row in rows[1:]:
        fields: dict[str, object] = {}
        timestamp = None
        for key, raw_value in zip(column_keys, row):
            if key is None or raw_value in (None, ""):
                continue
            if key == "timestamp":
                timestamp = _coerce_timestamp(raw_value)
            else:
                try:
                    fields[key] = float(raw_value)
                except (TypeError, ValueError):
                    continue
        if timestamp is not None:
            observations.append(ImportedObservation(timestamp=timestamp, **fields))

    return observations


def _coerce_timestamp(value) -> dt.datetime | None:
    if isinstance(value, dt.datetime):
        return value
    if isinstance(value, str):
        return _parse_timestamp(value)
    return None


def _read_generic_rows(path: Path) -> list[list]:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        import openpyxl

        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.worksheets[0]
        return [list(row) for row in sheet.iter_rows(values_only=True)]

    if suffix == ".xls":
        import xlrd

        book = xlrd.open_workbook(str(path))
        sheet = book.sheet_by_index(0)
        return [sheet.row_values(r) for r in range(sheet.nrows)]

    raise ExcelImportError(f"Formato de archivo no soportado: {suffix}")
