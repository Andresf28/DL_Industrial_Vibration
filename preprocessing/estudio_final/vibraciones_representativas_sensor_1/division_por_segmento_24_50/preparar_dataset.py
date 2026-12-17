"""Ventanas de 24 lecturas, avance 12, partición por segmento y etiquetas de train."""

import importlib.util
import itertools
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
SIZE, STEP = 24, 12
PARTITIONS = ["train", "val", "test"]
CLASSES = np.array(["variabilidad_baja", "variabilidad_media", "variabilidad_alta"])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # Reutilizar el enventanado original, escribiendo exclusivamente en esta carpeta.
    windowing = load_module("enventanado_24", SOURCE / "enventanar.py")
    windowing.ROOT = ROOT
    windowing.SOURCE = SOURCE / "vibraciones_representativas_sensor_1.csv"
    previous_arguments = sys.argv[:]
    try:
        sys.argv = [str(Path(__file__)), "--tamano", str(SIZE), "--avance", str(STEP)]
        windowing.main()
    finally:
        sys.argv = previous_arguments
    window_report = ROOT / "ENVENTANADO.md"
    report = window_report.read_text(encoding="utf-8").replace(
        "python estudio_final/vibraciones_representativas_sensor_1/enventanar.py --tamano 24 --avance 12",
        "python estudio_final/vibraciones_representativas_sensor_1/division_por_segmento_24_50/preparar_dataset.py",
    )
    window_report.write_text(report, encoding="utf-8")

    csv_path, npz_path = ROOT / "ventanas_clasificacion.csv", ROOT / "ventanas_clasificacion.npz"
    windows = pd.read_csv(csv_path, float_precision="round_trip")
    with np.load(npz_path, allow_pickle=False) as stored:
        payload = {key: stored[key].copy() for key in stored.files}
    X = payload["X"]
    assert X.shape == (len(windows), SIZE, 3)
    for key in ["ventana_id", "segmento_id", "intervalo_seleccionado"]:
        np.testing.assert_array_equal(windows[key], payload[key])
    features = [f"{axis}_{i:02d}" for i in range(1, SIZE + 1) for axis in "xyz"]
    np.testing.assert_array_equal(windows[features].to_numpy(), X.reshape(len(X), -1))

    # La asignación usa solo segmentos y tamaños, antes de calcular el indicador.
    splitting = load_module("division_segmentos", SOURCE / "division_por_segmento" / "dividir_y_etiquetar.py")
    partition, error = splitting.split_segments(windows[["segmento_id"]])
    checks = []
    for first, second in itertools.combinations(PARTITIONS, 2):
        record = dict(conjunto_a=first, conjunto_b=second)
        for key in ["segmento_id", "intervalo_seleccionado", "ventana_id", "fila_csv_origen", "indice_muestra"]:
            intersection = set(payload[key][partition == first].ravel()) & set(payload[key][partition == second].ravel())
            assert not intersection, f"{key} compartido entre {first} y {second}"
            record[f"compartidos_{key}"] = len(intersection)
        checks.append(record)

    stds, means = X.std(axis=1, ddof=1), X.mean(axis=1)
    indicator = np.sqrt(np.square(stds).sum(axis=1))
    thresholds = np.quantile(indicator[partition == "train"], [1/3, 2/3], method="linear")
    assert np.isfinite(indicator).all() and thresholds[0] < thresholds[1]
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
    result.drop(columns=features).to_csv(ROOT / "estadisticas_ventanas.csv", index=False, encoding="utf-8-sig")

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
            np.testing.assert_array_equal(saved["ventana_id"], part.ventana_id)
    groups = result.groupby("segmento_id", sort=True).agg(
        particion=("particion", "first"), ventanas=("ventana_id", "size"),
        intervalos=("intervalo_seleccionado", "nunique"),
    ).reset_index()
    groups.to_csv(ROOT / "asignacion_segmentos.csv", index=False)
    pd.DataFrame(summary).to_csv(ROOT / "resumen_particiones.csv", index=False)
    pd.DataFrame(balance).to_csv(ROOT / "balance_etiquetas.csv", index=False)
    pd.DataFrame(checks).to_csv(ROOT / "verificacion_separacion.csv", index=False)
    model = dict(indicador="sqrt(s_X**2 + s_Y**2 + s_Z**2)", ddof=1,
                 lecturas_por_ventana=SIZE, avance=STEP, solapamiento=0.5,
                 cuantiles=[1/3, 2/3], metodo_cuantil="linear",
                 umbral_baja_media=float(thresholds[0]), umbral_media_alta=float(thresholds[1]),
                 regla="0 si V <= umbral_baja_media; 1 si umbral_baja_media < V <= umbral_media_alta; 2 si V > umbral_media_alta",
                 clases={str(i): str(label) for i, label in enumerate(CLASSES)},
                 ajuste="Solo train de ventanas de 24 lecturas dividido por segmento_id",
                 ventanas_train=int((partition == "train").sum()))
    (ROOT / "modelo_etiquetado.json").write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
    source_path = SOURCE / "vibraciones_representativas_sensor_1.csv"
    audit = dict(fuentes={str(p.relative_to(SOURCE)): digest(p) for p in [source_path, csv_path, npz_path]},
                 scripts_sha256={str(p.relative_to(SOURCE)): digest(p) for p in
                                 [Path(__file__), SOURCE / "enventanar.py", SOURCE / "division_por_segmento" / "dividir_y_etiquetar.py"]},
                 tamano=SIZE, avance=STEP, solapamiento=0.5, grupo="segmento_id",
                 semilla_desempate=splitting.SEED,
                 proporcion_objetivo=dict(zip(PARTITIONS, splitting.TARGET.tolist())),
                 criterio="Mínimo error cuadrático de proporciones con tres conjuntos no vacíos; solo conteos; desempate con semilla fija",
                 error_cuadratico=error, resumen=summary, separacion=checks,
                 ventanas_totales=len(result), ventanas_descartadas_al_dividir=0,
                 normalizacion_aplicada=False, umbrales_ajustados_solo_con_train=True)
    (ROOT / "auditoria.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = []
    for name in PARTITIONS:
        part = result.loc[result.particion.eq(name)]
        counts = [int(part.etiqueta.eq(i).sum()) for i in range(3)]
        lines.append(f"| {name} | {len(part)} | {len(part)/len(result):.2%} | {counts[0]} | {counts[1]} | {counts[2]} |")
    group_lines = [f"| {row.segmento_id} | {row.particion} | {row.ventanas} |" for row in groups.itertuples()]
    window_audit = json.loads((ROOT / "auditoria_enventanado.json").read_text(encoding="utf-8"))
    readme = f"""# Ventanas de 24 lecturas y división por segmento_id

Fuente: `../vibraciones_representativas_sensor_1.csv`. Se crean ventanas completas
de 24 lecturas de X/Y/Z, avance de 12 y solapamiento del 50 %, reiniciando en cada
intervalo seleccionado. No se mezclan intervalos separados de un mismo segmento.
Cada ventana es una observación de clasificación con 72 aceleraciones de entrada.

Se obtuvieron {len(result)} ventanas y se utilizaron {window_audit['lecturas_utilizadas']}
lecturas únicas. Las {window_audit['lecturas_sin_ventana']} lecturas sin ventana completa
se conservan en `lecturas_sin_ventana.csv`. No se rellenan intervalos cortos ni colas.
Con separación de 5 segundos, una ventana abarca 115 segundos entre sus extremos.

## Partición

Todas las ventanas de un `segmento_id` pertenecen a un único conjunto. Se examinan
las asignaciones de segmentos completos a tres conjuntos no vacíos y se minimiza
el error cuadrático respecto a 70/15/15. Solo se usan los conteos; los empates se
resuelven con semilla {splitting.SEED}. La partición se fija antes del etiquetado.
Los tamaños de los segmentos impiden obtener exactamente las proporciones objetivo.

| Conjunto | Ventanas | Proporción | Baja (0) | Media (1) | Alta (2) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

| Segmento | Conjunto | Ventanas |
|---|---|---:|
{chr(10).join(group_lines)}

Los segmentos sin ventanas de 24 lecturas aparecen en `resumen_enventanado.csv`,
pero no pueden contribuir a train/val/test. Todas las ventanas generadas se asignan.

## Etiquetado

Se mantiene la regla de tres clases: V = sqrt(s_X² + s_Y² + s_Z²), usando desviaciones
estándar muestrales dentro de cada ventana (ddof=1). Los umbrales se recalculan
exclusivamente con el nuevo train: cuantiles 1/3 y 2/3 con interpolación lineal.

- Baja (0): V <= {thresholds[0]:.12g}.
- Media (1): {thresholds[0]:.12g} < V <= {thresholds[1]:.12g}.
- Alta (2): V > {thresholds[1]:.12g}.

Los umbrales exactos están en `modelo_etiquetado.json` y se aplican a val/test sin
ajustes. No se reutilizan etiquetas ni umbrales de las ventanas de 12 lecturas.
Las clases describen variabilidad relativa a esta selección, no fallas verificadas.

## Archivos

- `train.csv`, `val.csv`, `test.csv`: 72 aceleraciones, estadísticas locales,
  indicador, metadatos, partición y etiquetas. Una fila por ventana.
- `train.npz`, `val.npz`, `test.npz`: X (N, 24, 3), y (N,), clase, indicador,
  identificadores, índices y filas originales. Cargar con allow_pickle=False.
- `ventanas_clasificacion.csv/npz`: todas las ventanas antes del etiquetado.
- `ventanas_etiquetadas.csv`: todas las ventanas con su partición y etiqueta.
- `estadisticas_ventanas.csv`: metadatos, estadísticas, indicador y etiquetas.
- `asignacion_segmentos.csv`, `resumen_particiones.csv`, `balance_etiquetas.csv`:
  asignación y conteos. `resumen_enventanado.csv` informa cobertura por intervalo.
- `auditoria.json`, `auditoria_enventanado.json`, `verificacion_separacion.csv`:
  parámetros, huellas de origen y comprobaciones de separación.

Se verifica que no se comparten segmentos, intervalos ni lecturas entre conjuntos.
Los valores originales se conservan sin normalizar. Ajustar cualquier normalizador
posterior solo con train. Las ventanas solapadas dentro de un conjunto siguen
siendo dependientes; esta separación no acredita generalización a otras máquinas.

El notebook anterior de `estudio_final/modelos` está configurado para 12 lecturas;
para usar este dataset requiere cambiar la ruta y el tamaño a 24.

Reproducción desde la raíz:
`python estudio_final/vibraciones_representativas_sensor_1/division_por_segmento_24_50/preparar_dataset.py`.
Este proceso escribe exclusivamente los resultados de esta subcarpeta.
"""
    (ROOT / "LEEME.md").write_text(readme, encoding="utf-8")
    print(groups.to_string(index=False))
    print("\n".join(lines))
    print(f"Umbrales de train: {thresholds.tolist()}")
    print("Verificado: ningún segmento ni lectura compartidos.")


if __name__ == "__main__":
    main()
