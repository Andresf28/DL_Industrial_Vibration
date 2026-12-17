"""Unifica los registros con índice consecutivo por sensor y fechas de origen.

Reproducción desde la raíz del proyecto:
python preparar_aceleraciones.py --salida estudio_final/auditoria_segmentos --salto-segundos 10
python estudio_final/unificar_segmentos.py
"""

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "auditoria_segmentos"


def main():
    audit = json.loads((AUDIT / "auditoria.json").read_text(encoding="utf-8"))
    with Path(audit["fuente"]).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != audit["sha256"]:
        raise ValueError("La fuente cambió: vuelva a ejecutar preparar_aceleraciones.py.")

    frames = [
        pd.read_csv(AUDIT / f"aceleraciones_sensor_{sensor['sensor_id']}.csv")
        for sensor in audit["sensores"]
    ]
    data = pd.concat(frames, ignore_index=True)
    data["ts"] = pd.to_datetime(data["ts"], utc=True)
    data = data.sort_values(["sensor_id", "ts"]).reset_index(drop=True)
    data.insert(1, "indice_muestra", data.groupby("sensor_id").cumcount() + 1)
    data.insert(1, "segmento_id", "s" + data.sensor_id.astype(str)
                + "_t" + data.tramo_id.astype(str))
    segments = pd.read_csv(AUDIT / "tramos.csv")
    segments.insert(1, "segmento_id", "s" + segments.sensor_id.astype(str)
                    + "_t" + segments.tramo_id.astype(str))

    if len(data) != audit["registros_base"] or data.duplicated(["sensor_id", "ts"]).any():
        raise ValueError("Conteo o unicidad inconsistentes con la auditoría.")
    elapsed = data.groupby("sensor_id").ts.diff().dt.total_seconds()
    expected = (elapsed.isna() | elapsed.gt(audit["umbral_interrupcion_s"]))
    expected = expected.groupby(data.sensor_id).cumsum()
    if not expected.eq(data.tramo_id).all():
        raise ValueError("Los límites de los tramos no coinciden con los tiempos.")
    counts = data.groupby("segmento_id").size().sort_index()
    recorded = segments.set_index("segmento_id").registros.sort_index()
    if not counts.equals(recorded):
        raise ValueError("El catálogo de segmentos no coincide con la base.")

    data.to_csv(ROOT / "base_aceleraciones.csv", index=False)
    segments.to_csv(ROOT / "segmentos.csv", index=False)
    print(data.groupby("sensor_id").agg(
        registros=("ts", "size"), segmentos=("segmento_id", "nunique")
    ).to_string())
    print(f"Verificados {len(data):,} registros y {len(segments)} segmentos.")


if __name__ == "__main__":
    main()
