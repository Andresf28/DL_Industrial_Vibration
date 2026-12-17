"""Partición por segmentos completos y etiquetado ajustado solo con el nuevo train."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
PARTITIONS = ["train", "val", "test"]
TARGET = np.array([0.70, 0.15, 0.15])
SEED = 42
CLASSES = np.array(["variabilidad_baja", "variabilidad_media", "variabilidad_alta"])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_segments(windows):
    sizes = windows.groupby("segmento_id", sort=True).size()
    if not 3 <= len(sizes) <= 12:
        raise ValueError("Se necesitan entre 3 y 12 segmentos para esta búsqueda exhaustiva.")
    best_error = np.inf
    candidates = []
    for assignment in itertools.product(range(3), repeat=len(sizes)):
        counts = np.bincount(assignment, weights=sizes.to_numpy(), minlength=3)
        if (counts == 0).any():
            continue
        error = float(np.sum((counts / len(windows) - TARGET) ** 2))
        if error < best_error - 1e-14:
            best_error, candidates = error, [assignment]
        elif abs(error - best_error) <= 1e-14:
            candidates.append(assignment)
    chosen = candidates[int(np.random.default_rng(SEED).integers(len(candidates)))]
    mapping = dict(zip(sizes.index, [PARTITIONS[index] for index in chosen]))
    return windows.segmento_id.map(mapping).to_numpy(dtype=str), best_error


def main():
    csv_path = SOURCE / "ventanas_clasificacion.csv"
    npz_path = SOURCE / "ventanas_clasificacion.npz"
    windows = pd.read_csv(csv_path, float_precision="round_trip")
    with np.load(npz_path, allow_pickle=False) as stored:
        payload = {key: stored[key].copy() for key in stored.files}
    X = payload["X"]
    assert X.shape == (len(windows), 12, 3) and np.isfinite(X).all()
    assert windows.ventana_id.is_unique and windows.lecturas.eq(12).all()
    for column in ["ventana_id", "segmento_id", "intervalo_seleccionado"]:
        np.testing.assert_array_equal(windows[column], payload[column])
    np.testing.assert_array_equal(payload["ejes"], [f"acceleration_{axis}" for axis in "xyz"])
    columns = [f"{axis}_{i:02d}" for i in range(1, 13) for axis in "xyz"]
    np.testing.assert_array_equal(windows[columns].to_numpy(), X.reshape(len(X), -1))

    # Fijar la partición usando exclusivamente el segmento y su número de ventanas.
    partition, error = split_segments(windows[["segmento_id"]])
    checks = []
    for first, second in itertools.combinations(PARTITIONS, 2):
        record = dict(conjunto_a=first, conjunto_b=second)
        for key in ["segmento_id", "intervalo_seleccionado", "ventana_id", "fila_csv_origen", "indice_muestra"]:
            first_values = set(payload[key][partition == first].ravel().tolist())
            second_values = set(payload[key][partition == second].ravel().tolist())
            intersection = first_values & second_values
            assert not intersection, f"{key} compartido entre {first} y {second}"
            record[f"compartidos_{key}"] = len(intersection)
        checks.append(record)

    means = X.mean(axis=1)
    stds = X.std(axis=1, ddof=1)
    indicator = np.sqrt(np.square(stds).sum(axis=1))
    thresholds = np.quantile(indicator[partition == "train"], [1/3, 2/3], method="linear")
    assert thresholds[0] < thresholds[1]
    labels = np.searchsorted(thresholds, indicator, side="left").astype(np.int64)
    result = windows.copy()
    for i, axis in enumerate("xyz"):
        result[f"media_{axis}"] = means[:, i]
        result[f"desviacion_{axis}"] = stds[:, i]
    result["indicador_variabilidad"] = indicator
    result["particion"] = partition
    result["etiqueta"] = labels
    result["clase"] = CLASSES[labels]
    assert result.groupby("segmento_id").particion.nunique().eq(1).all()
    result.to_csv(ROOT / "ventanas_etiquetadas.csv", index=False, encoding="utf-8-sig")

    summary, balance = [], []
    for name in PARTITIONS:
        selected = partition == name
        part = result.loc[selected]
        part.to_csv(ROOT / f"{name}.csv", index=False, encoding="utf-8-sig")
        subset = {key: value if key == "ejes" else value[selected] for key, value in payload.items()}
        np.savez_compressed(ROOT / f"{name}.npz", **subset, y=labels[selected],
                            clase=CLASSES[labels[selected]], indicador_variabilidad=indicator[selected])
        summary.append(dict(particion=name, ventanas=len(part), porcentaje=100*len(part)/len(result),
                            segmentos=part.segmento_id.nunique(),
                            lecturas_unicas=len(np.unique(payload["fila_csv_origen"][selected]))))
        for label, class_name in enumerate(CLASSES):
            count = int(part.etiqueta.eq(label).sum())
            balance.append(dict(particion=name, etiqueta=label, clase=class_name,
                                ventanas=count, porcentaje_particion=100*count/len(part)))
        with np.load(ROOT / f"{name}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["X"], X[selected])
            np.testing.assert_array_equal(saved["y"], labels[selected])
    groups = result.groupby("segmento_id", sort=True).agg(
        particion=("particion", "first"), ventanas=("ventana_id", "size"),
        intervalos=("intervalo_seleccionado", "nunique"),
    ).reset_index()
    groups.to_csv(ROOT / "asignacion_segmentos.csv", index=False)
    pd.DataFrame(summary).to_csv(ROOT / "resumen_particiones.csv", index=False)
    pd.DataFrame(balance).to_csv(ROOT / "balance_etiquetas.csv", index=False)
    pd.DataFrame(checks).to_csv(ROOT / "verificacion_separacion.csv", index=False)
    model = dict(indicador="sqrt(s_X**2 + s_Y**2 + s_Z**2)", ddof=1,
                 cuantiles=[1/3, 2/3], metodo_cuantil="linear",
                 umbral_baja_media=float(thresholds[0]), umbral_media_alta=float(thresholds[1]),
                 regla="0 si V <= umbral_baja_media; 1 si umbral_baja_media < V <= umbral_media_alta; 2 si V > umbral_media_alta",
                 clases={str(i): str(label) for i, label in enumerate(CLASSES)},
                 ajuste="Solo train de esta división por segmento_id", ventanas_train=int((partition == "train").sum()))
    (ROOT / "modelo_etiquetado.json").write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
    audit = dict(fuentes={p.name: sha256(p) for p in [csv_path, npz_path]}, sha256_script=sha256(Path(__file__)),
                 grupo="segmento_id", semilla_desempate=SEED,
                 proporcion_objetivo=dict(zip(PARTITIONS, TARGET.tolist())),
                 criterio="Mínimo error cuadrático de proporciones, con tres conjuntos no vacíos; solo conteos; desempate aleatorio fijo",
                 error_cuadratico=error, resumen=summary, separacion=checks,
                 ventanas_totales=len(result), ventanas_descartadas=0,
                 normalizacion_aplicada=False, umbrales_ajustados_solo_con_train=True)
    (ROOT / "auditoria.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = []
    for name in PARTITIONS:
        part = result.loc[result.particion.eq(name)]
        counts = [int(part.etiqueta.eq(i).sum()) for i in range(3)]
        lines.append(f"| {name} | {len(part)} | {len(part)/len(result):.2%} | {counts[0]} | {counts[1]} | {counts[2]} |")
    group_lines = [f"| {row.segmento_id} | {row.particion} | {row.ventanas} |" for row in groups.itertuples()]
    report = f"""# División por segmento original

Se conservan las {len(result)} ventanas de 12 lecturas y 50 % de solapamiento de la
carpeta superior. Cada ventana sigue siendo una observación para clasificación.
Todas las ventanas de un mismo `segmento_id` pertenecen a un único conjunto,
incluso cuando proceden de intervalos seleccionados distintos.

## Asignación y conteos

Se examinan todas las asignaciones de los {len(groups)} segmentos a tres conjuntos
no vacíos y se elige la que minimiza la suma de errores cuadrados respecto a
70/15/15. Los empates se resuelven con semilla {SEED}. Solo se usan identificadores
y conteos; no indicadores, etiquetas ni resultados de evaluación. Se fija la
partición antes de calcular los nuevos umbrales. Los segmentos grandes impiden
alcanzar exactamente 70/15/15. No se descartan ventanas para ajustar proporciones.

| Conjunto | Ventanas | Proporción | Baja (0) | Media (1) | Alta (2) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

| Segmento | Conjunto | Ventanas |
|---|---|---:|
{chr(10).join(group_lines)}

## Etiquetas recalculadas con el nuevo train

V = sqrt(s_X² + s_Y² + s_Z²), con desviaciones muestrales dentro de cada ventana,
ddof=1 y sin escalar los ejes. Los cuantiles 1/3 y 2/3 se ajustan exclusivamente
con este nuevo train mediante interpolación lineal:

- Baja (0): V <= {thresholds[0]:.12g}.
- Media (1): {thresholds[0]:.12g} < V <= {thresholds[1]:.12g}.
- Alta (2): V > {thresholds[1]:.12g}.

Los valores exactos están en `modelo_etiquetado.json`. Se aplican a val y test
sin recalcular. Las etiquetas pueden diferir de la división de la carpeta superior
porque cambió train. No se reutilizaron sus etiquetas ni sus umbrales.

## Separación y alcance

Se verificó que no se comparten segmentos, intervalos, ventanas ni lecturas
originales entre ningún par de conjuntos. Los datos X conservan exactamente
los valores del NPZ fuente. Los porcentajes de clases se informan después de fijar
la partición y no se usan para modificarla.

Esta evaluación separa segmentos, pero todos proceden del mismo sensor y solo
se incluyen los intervalos de oscilación previamente seleccionados. No acredita
generalización a otras máquinas ni garantiza independencia física entre segmentos.
Val y test tienen pocos segmentos: sus ventanas solapadas no son observaciones
estadísticamente independientes. Las tres clases son niveles relativos de
variabilidad, no estados de salud o fallas confirmados. Un modelo entrenado con
ellas aprende a reproducir la regla estadística.

## Archivos y uso

- `train.csv`, `val.csv`, `test.csv`: ventanas con aceleraciones, estadísticas,
  metadatos, indicador y etiquetas de esta división.
- `train.npz`, `val.npz`, `test.npz`: X (N, 12, 3), y (N,), identificadores,
  lecturas de origen, clase e indicador; cargar con allow_pickle=False.
- `ventanas_etiquetadas.csv`: todas las ventanas con la nueva partición y etiqueta.
- `asignacion_segmentos.csv`, `resumen_particiones.csv`, `balance_etiquetas.csv`:
  asignación, proporciones y conteos por clase.
- `modelo_etiquetado.json`, `auditoria.json`, `verificacion_separacion.csv`:
  regla, huellas de origen y comprobaciones de separación.

Usar X como entrada e y como objetivo. No incluir automáticamente etiquetas,
indicador, partición o identificadores entre las entradas del modelo. No se ha
normalizado X; cualquier normalizador posterior debe ajustarse solo con train.

Reproducción desde la raíz:
`python estudio_final/vibraciones_representativas_sensor_1/division_por_segmento/dividir_y_etiquetar.py`.
La división anterior permanece en la carpeta superior; no mezclar archivos ni
umbrales de ambas versiones.
"""
    (ROOT / "LEEME.md").write_text(report, encoding="utf-8")
    print(groups.to_string(index=False))
    print("\n".join(lines))
    print(f"Umbrales nuevos: {thresholds.tolist()}")
    print("Verificado: ningún segmento ni lectura compartidos.")


if __name__ == "__main__":
    main()
