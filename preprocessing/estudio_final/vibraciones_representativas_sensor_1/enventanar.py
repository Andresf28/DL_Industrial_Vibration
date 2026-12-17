"""Una fila por ventana de clasificación, sin asignar etiquetas ni particiones."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "vibraciones_representativas_sensor_1.csv"
AXES = [f"acceleration_{axis}" for axis in "xyz"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tamano", type=int, default=12)
    parser.add_argument("--avance", type=int, default=6)
    args = parser.parse_args()
    size = args.tamano
    step = args.avance
    if size < 2 or not 1 <= step <= size:
        parser.error("Se requiere tamaño >= 2 y 1 <= avance <= tamaño.")

    data = pd.read_csv(SOURCE)
    data.insert(0, "fila_csv_origen", np.arange(1, len(data) + 1))
    data["ts"] = pd.to_datetime(data.ts, utc=True, errors="raise")
    data = data.sort_values(["sensor_id", "indice_muestra"]).reset_index(drop=True)
    assert not data.duplicated(["sensor_id", "indice_muestra"]).any()
    assert data.ts.notna().all()
    assert np.isfinite(data[AXES].to_numpy()).all()

    records, windows, indices, source_rows, summaries = [], [], [], [], []
    covered = set()
    for interval, block in data.groupby("intervalo_seleccionado", sort=False):
        assert block.sensor_id.nunique() == block.segmento_id.nunique() == 1
        assert block.indice_muestra.diff().dropna().eq(1).all()
        deltas = block.ts.diff().dt.total_seconds().dropna()
        assert deltas.gt(0).all() and deltas.le(10).all()
        count = 0
        used = set()
        for start in range(0, len(block) - size + 1, step):
            window = block.iloc[start:start + size]
            values = window[AXES].to_numpy(dtype=np.float64)
            rows = window.fila_csv_origen.to_numpy(dtype=np.int64)
            record = dict(
                ventana_id=f"v{len(records) + 1:05d}",
                sensor_id=int(window.sensor_id.iloc[0]),
                segmento_id=window.segmento_id.iloc[0],
                intervalo_seleccionado=int(interval),
                indice_muestra_inicio=int(window.indice_muestra.iloc[0]),
                indice_muestra_fin=int(window.indice_muestra.iloc[-1]),
                inicio_utc=window.ts.iloc[0].isoformat(),
                fin_utc=window.ts.iloc[-1].isoformat(),
                duracion_s=(window.ts.iloc[-1] - window.ts.iloc[0]).total_seconds(),
                lecturas=size,
            )
            for position, xyz in enumerate(values, start=1):
                record.update({f"{axis}_{position:02d}": value for axis, value in zip("xyz", xyz)})
            records.append(record)
            windows.append(values)
            indices.append(window.indice_muestra.to_numpy(dtype=np.int64))
            source_rows.append(rows)
            used.update(rows.tolist())
            count += 1
        covered.update(used)
        summaries.append(dict(
            intervalo_seleccionado=int(interval), segmento_id=block.segmento_id.iloc[0],
            lecturas_origen=len(block), ventanas=count, lecturas_utilizadas=len(used),
            lecturas_sin_ventana=len(block) - len(used),
        ))
    if not records:
        raise ValueError("No hay intervalos suficientemente largos para crear ventanas.")

    table = pd.DataFrame(records)
    X = np.stack(windows)
    row_matrix = np.stack(source_rows)
    assert X.shape == (len(table), size, 3)
    if step == size:
        assert len(np.unique(row_matrix)) == row_matrix.size
    assert sum(s["lecturas_utilizadas"] for s in summaries) == len(covered)
    unused = data.loc[~data.fila_csv_origen.isin(covered)].copy()
    counts = data.groupby("intervalo_seleccionado").size()
    unused["motivo"] = np.where(
        unused.intervalo_seleccionado.map(counts).lt(size),
        "intervalo_menor_que_ventana", "cola_incompleta",
    )
    assert len(covered) + len(unused) == len(data)

    table.to_csv(ROOT / "ventanas_clasificacion.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(ROOT / "resumen_enventanado.csv", index=False)
    unused.to_csv(ROOT / "lecturas_sin_ventana.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        ROOT / "ventanas_clasificacion.npz", X=X,
        ventana_id=table.ventana_id.to_numpy(dtype=str),
        segmento_id=table.segmento_id.to_numpy(dtype=str),
        intervalo_seleccionado=table.intervalo_seleccionado.to_numpy(dtype=np.int64),
        indice_muestra=np.stack(indices), fila_csv_origen=row_matrix,
        ejes=np.array(AXES),
    )

    # Verificar el archivo final y su correspondencia con las lecturas fuente.
    with np.load(ROOT / "ventanas_clasificacion.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["X"], X)
        source_values = data.set_index("fila_csv_origen").loc[row_matrix.ravel(), AXES].to_numpy()
        np.testing.assert_array_equal(stored["X"].reshape(-1, 3), source_values)
    feature_columns = [f"{axis}_{position:02d}" for position in range(1, size + 1) for axis in "xyz"]
    readback = pd.read_csv(ROOT / "ventanas_clasificacion.csv", float_precision="round_trip")
    np.testing.assert_array_equal(readback[feature_columns].to_numpy(), X.reshape(len(X), -1))

    audit = dict(
        fuente=SOURCE.name, sha256_fuente=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        tamano=size, avance=step, solapamiento=1 - step / size,
        ventanas=len(table), forma_X=list(X.shape), lecturas_origen=len(data),
        lecturas_utilizadas=len(covered), lecturas_sin_ventana=len(unused),
        etiquetas_asignadas=False, particiones_asignadas=False, normalizacion_aplicada=False,
        verificaciones="Valores idénticos a la fuente; ventanas completas dentro de un intervalo y segmento; índices consecutivos; sin huecos >10 s; cobertura contabilizada.",
    )
    (ROOT / "auditoria_enventanado.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = f"""# Ventanas para clasificación

Cada ventana constituye una observación para clasificar. Las ventanas no se enlazan
como una secuencia de predicción ni se asignan objetivos futuros.

- Tamaño: {size} lecturas de aceleración X/Y/Z; avance: {step}; solapamiento: {1-step/size:.0%}.
- Resultado: {len(table)} ventanas; tensor X con forma {X.shape}.
- Lecturas únicas utilizadas: {len(covered)} de {len(data)}.
- Lecturas sin ventana completa: {len(unused)}; se conservan en `lecturas_sin_ventana.csv`.

Se reinicia el enventanado en cada `intervalo_seleccionado`. No se cruzan segmentos,
intervalos seleccionados ni huecos de adquisición. Las colas incompletas y los
intervalos cortos no se rellenan ni se mezclan. El orden interno de las lecturas
se conserva. Con separación de 5 segundos, {size} lecturas abarcan {(size-1)*5} segundos
entre la primera y la última. `duracion_s` registra la duración real.

## Archivos

- `ventanas_clasificacion.csv`: una fila por observación. Las columnas x_01, y_01,
  z_01, ..., x_{size:02d}, y_{size:02d}, z_{size:02d} contienen las {size*3} aceleraciones.
  Identificadores, tiempos y segmentos son metadatos para trazabilidad y división,
  no características de entrada propuestas para el clasificador.
- `ventanas_clasificacion.npz`: las mismas aceleraciones en X, sin aplanar;
  identificadores de ventana, segmento e intervalo, índices originales y filas
  de datos del CSV fuente (desde 1, sin contar cabecera).
- `resumen_enventanado.csv`: cobertura y conteos por intervalo original.
- `lecturas_sin_ventana.csv`: observaciones excluidas del enventanado y motivo.
- `auditoria_enventanado.json`: parámetros, conteos y huella de la fuente.

## Etiquetado y partición posteriores

No se han asignado etiquetas ni train/val/test. Si las etiquetas provienen de una
referencia externa o una regla independiente y ya fijada, se pueden asignar primero
y luego dividir buscando conservar la proporción de clases. Si se aprenden umbrales,
percentiles o agrupaciones con este dataset, se divide primero, se ajusta la regla
solo con train y se aplica sin reajustar a val/test. Lo mismo vale para normalizar.

Tratar cada ventana como un dato de clasificación no garantiza independencia entre
ventanas del mismo episodio. Con solapamiento, no se deben repartir lecturas
compartidas entre conjuntos. Para evaluar generalización a otros segmentos se puede
dividir aleatoriamente por `segmento_id`, manteniendo cada grupo en un único conjunto;
esto no exige una división cronológica. La estrategia de división queda por definir.

Referencia: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage

Reproducción desde la raíz:
`python estudio_final/vibraciones_representativas_sensor_1/enventanar.py --tamano {size} --avance {step}`
"""
    (ROOT / "ENVENTANADO.md").write_text(report, encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
