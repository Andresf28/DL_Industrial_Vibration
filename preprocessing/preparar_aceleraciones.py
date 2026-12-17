"""Depura y describe aceleraciones sin inferir estados de funcionamiento.

Uso: python preparar_aceleraciones.py [csv] [--salida carpeta] [--salto-segundos 10]
Los segmentos representan continuidad de registro, no estados operativos.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
AXES = ['acceleration_x', 'acceleration_y', 'acceleration_z']


def plot_sensor(data, destination, sensor):
    fig, plots = plt.subplots(3, 2, figsize=(15, 9), layout='constrained')
    for axis, name, color in zip(plots, AXES, ['tab:blue', 'tab:orange', 'tab:green']):
        for _, segment in data.groupby('tramo_id'):
            axis[0].plot(segment.ts, segment[name], color=color, linewidth=.5,
                         marker='.', markersize=1)
        axis[0].set_ylabel(name + '\n(unidades originales)')
        axis[0].grid(alpha=.2)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        axis[0].xaxis.set_major_locator(locator)
        axis[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        axis[1].hist(data[name], bins=min(80, max(5, int(np.sqrt(len(data))))), color=color)
        axis[1].set_xlabel('Valor registrado (unidades originales)')
        axis[1].set_ylabel('Registros únicos')
    plots[0, 0].set_title('Serie observada; sin unir interrupciones > umbral')
    plots[0, 1].set_title('Distribución descriptiva; sin asumir normalidad')
    plots[-1, 0].set_xlabel('Fecha UTC')
    fig.suptitle(f'Sensor {sensor}: aceleraciones sin etiquetas de salud', fontsize=14)
    fig.savefig(destination / f'sensor_{sensor}.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path,
                        default=ROOT / 'vibration_data_202607240925.csv')
    parser.add_argument('--salida', type=Path, default=ROOT / 'analisis_aceleracion')
    parser.add_argument('--salto-segundos', type=float, default=10.)
    args = parser.parse_args()
    if not np.isfinite(args.salto_segundos) or args.salto_segundos <= 0:
        parser.error('--salto-segundos debe ser positivo y finito')
    args.salida.mkdir(parents=True, exist_ok=True)
    columns = ['id', 'sensor_id', 'ts', *AXES]
    original = pd.read_csv(args.csv, usecols=columns, dtype='string')
    original['registro_origen'] = np.arange(1, len(original) + 1)
    data = original.copy()
    data['ts'] = pd.to_datetime(data.ts, errors='coerce', utc=True)
    for col in ['sensor_id', *AXES]:
        data[col] = pd.to_numeric(data[col], errors='coerce').astype(float)
    invalid_sensor = ~np.isfinite(data.sensor_id) | data.sensor_id.mod(1).ne(0)
    invalid_axes = ~np.isfinite(data[AXES]).all(axis=1)
    invalid = invalid_sensor | data.ts.isna() | invalid_axes
    rejected = original.loc[invalid].copy()
    rejected['sensor_invalido'] = invalid_sensor[invalid]
    rejected['fecha_invalida'] = data.ts.isna()[invalid]
    rejected['aceleracion_invalida'] = invalid_axes[invalid]
    rejected.to_csv(args.salida / 'registros_invalidos.csv', index=False)
    data = data.loc[~invalid].copy()
    data['sensor_id'] = data.sensor_id.astype('int64')

    # Identidad de una observación: sensor, instante y valores. No se borra
    # una lectura igual en otro instante. Se conserva su multiplicidad original.
    unique = data.groupby(['sensor_id', 'ts', *AXES], sort=False).agg(
        repeticiones_origen=('registro_origen', 'size'),
        primer_registro_origen=('registro_origen', 'min'),
        primer_id_origen=('id', 'first'),
    ).reset_index().sort_values(['sensor_id', 'ts'], kind='stable')
    conflicts = unique.duplicated(['sensor_id', 'ts'], keep=False)
    unique.loc[conflicts].to_csv(args.salida / 'conflictos_misma_fecha.csv', index=False)
    clean = unique.loc[~conflicts].copy()
    summaries, segments, intervals, statistics, daily = [], [], [], [], []
    for sensor, group in clean.groupby('sensor_id', sort=True):
        group = group.copy()
        delta = group.ts.diff().dt.total_seconds()
        group['delta_t_s'] = delta
        group['tramo_id'] = (delta.isna() | delta.gt(args.salto_segundos)).cumsum()
        group.to_csv(args.salida / f'aceleraciones_sensor_{sensor}.csv', index=False)
        for tramo, g in group.groupby('tramo_id'):
            segments.append(dict(sensor_id=int(sensor), tramo_id=int(tramo),
                                 inicio_utc=str(g.ts.iloc[0]), fin_utc=str(g.ts.iloc[-1]),
                                 registros=len(g),
                                 duracion_s=float((g.ts.iloc[-1]-g.ts.iloc[0]).total_seconds())))
        modes = delta.dropna().mode()
        typical = float(modes.iloc[0]) if len(modes) else None
        sensor_all = unique[unique.sensor_id.eq(sensor)]
        raw_count = int(data.sensor_id.eq(sensor).sum())
        summaries.append(dict(sensor_id=int(sensor), filas_validas_origen=raw_count,
                              observaciones_unicas=len(sensor_all),
                              copias_redundantes=raw_count-len(sensor_all),
                              observaciones_en_conflicto=int(conflicts.loc[sensor_all.index].sum()),
                              registros_base=len(group), tramos=int(group.tramo_id.max()),
                              intervalo_modal_s=typical,
                              mayor_interrupcion_s=float(delta.max()) if delta.notna().any() else None))
        for dt, count in delta.dropna().value_counts().sort_index().items():
            intervals.append(dict(sensor_id=int(sensor), delta_t_s=float(dt), cantidad=int(count)))
        for col in AXES:
            values = group[col]
            statistics.append(dict(sensor_id=int(sensor), variable=col,
                                   n=len(values), media=float(values.mean()),
                                   desviacion_estandar=float(values.std()) if len(values)>1 else None,
                                   mediana=float(values.median()),
                                   mad=float((values-values.median()).abs().median()),
                                   minimo=float(values.min()), p01=float(values.quantile(.01)),
                                   p99=float(values.quantile(.99)), maximo=float(values.max())))
        for date, count in group.groupby(group.ts.dt.strftime('%Y-%m-%d')).size().items():
            daily.append(dict(sensor_id=int(sensor), fecha_utc=date, registros=int(count)))
        plot_sensor(group, args.salida, sensor)
        print(f'Sensor {sensor}: {len(group)} observaciones; {int(group.tramo_id.max())} tramos')

    pd.DataFrame(summaries).to_csv(args.salida / 'resumen_sensores.csv', index=False)
    pd.DataFrame(segments).to_csv(args.salida / 'tramos.csv', index=False)
    pd.DataFrame(intervals).to_csv(args.salida / 'intervalos.csv', index=False)
    pd.DataFrame(statistics).to_csv(args.salida / 'estadisticas_descriptivas.csv', index=False)
    pd.DataFrame(daily).to_csv(args.salida / 'registros_por_dia_utc.csv', index=False)
    with args.csv.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    audit = dict(fuente=str(args.csv.resolve()), sha256=digest,
                 filas_origen=len(original), filas_invalidas=int(invalid.sum()),
                 observaciones_unicas_validas=len(unique),
                 copias_redundantes=len(data)-len(unique),
                 observaciones_en_conflicto=int(conflicts.sum()),
                 registros_base=len(clean), umbral_interrupcion_s=args.salto_segundos,
                 timestamp_exportado='UTC', sensores=summaries)
    (args.salida / 'auditoria.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    rows = '\n'.join(f"| {s['sensor_id']} | {s['filas_validas_origen']:,} | {s['registros_base']:,} | {s['tramos']} | {s['intervalo_modal_s']} |" for s in summaries)
    report = f'''# Base exploratoria de aceleraciones

Se dispone de aceleraciones y marcas de tiempo sin metadatos suficientes de adquisición ni estados de funcionamiento confirmados. El análisis describe los registros; no atribuye salud, fallas ni severidad mecánica.

| Sensor | Filas válidas originales | Observaciones en la base | Tramos de registro | Intervalo modal (s) |
|---|---:|---:|---:|---:|
{rows}

## Tratamiento aplicado

- Se conservan los originales. La fuente y su SHA-256 están en `auditoria.json`.
- Se retiran copias con igual sensor, fecha y aceleraciones; el CSV depurado conserva el número de repeticiones y el primer registro e identificador de origen. El número de registro cuenta filas de datos desde 1, excluyendo la cabecera.
- Los registros inválidos se apartan en `registros_invalidos.csv`. Valores diferentes para un mismo sensor e instante se apartan en `conflictos_misma_fecha.csv` para resolver su orden antes de analizarlos como una secuencia.
- Las fechas se exportan en UTC. La segmentación abre un tramo cuando la separación supera {args.salto_segundos:g} segundos. Es una convención exploratoria configurable; no identifica estados de operación ni garantiza muestreo regular dentro de cada tramo. `delta_t_s` conserva la separación original, incluida la interrupción al inicio de un tramo.
- Se conservan los extremos finitos, sin suavizado, interpolación ni corrección de gravedad. Las unidades permanecen desconocidas.
- Los sensores permanecen separados. El sensor 2 tiene muy pocas observaciones en esta fuente y no debe confundirse con el archivo histórico llamado `vibration_labeled_sensor2.csv`, que se configuró para el sensor 6.

## Resultados y archivos

`aceleraciones_sensor_*.csv`: base por sensor, sin etiquetas de salud. `tramos.csv`: límites y duración de los segmentos. `intervalos.csv`: distribución de separaciones. `estadisticas_descriptivas.csv`: estadísticas por sensor, sin asumir normalidad ni usarlas como límites de alarma. `registros_por_dia_utc.csv`: conteos en días observados; ausencia de fecha significa ausencia de registros, no ausencia de actividad de la máquina.

Las gráficas muestran los valores observados sin unir interrupciones mayores al umbral. Su distribución global puede mezclar condiciones desconocidas. Las líneas entre muestras son una ayuda visual; no reconstruyen la señal entre registros.

![Sensor 1](sensor_1.png)

![Sensor 6](sensor_6.png)

## Alcance del siguiente análisis

1. Describir cambios de nivel y dispersión dentro de los tramos, sin denominarlos fallas ni estados operativos.
2. Si se calculan puntajes de rareza, denominarlos anomalías estadísticas candidatas. Una referencia frecuente o estable no equivale a un estado sano verificado.
3. Reservar sesiones posteriores para evaluar antes de estimar umbrales o seleccionar modelos. No entrenar y validar contra pseudoetiquetas como si fueran fallas confirmadas.
4. Comparar métodos que usen solo la lectura actual con métodos que incluyan historia, si se define una tarea temporal verificable. La longitud de ventana debe expresarse en duración real y respetar huecos.
5. Sin conocer el mecanismo de adquisición, limitar la interpretación a cambios en las aceleraciones registradas: no reconstruir espectros de vibración mecánica ni afirmar anticipación de fallas.

No se asignaron etiquetas normal/leve/crítica, ni se generaron datos sintéticos ni se entrenaron modelos.

## Reproducción

Desde la carpeta del proyecto: `python preparar_aceleraciones.py`. El umbral se configura, por ejemplo, con `--salto-segundos 10`. Las dependencias son pandas, numpy y matplotlib.
'''
    (args.salida / 'LEEME.md').write_text(report, encoding='utf-8')
    print(f'Resultados en {args.salida.resolve()}')


if __name__ == '__main__':
    main()
