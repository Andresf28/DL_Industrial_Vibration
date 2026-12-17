"""Extrae intervalos de oscilación marcada conservando los segmentos originales."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DESTINO = Path(__file__).resolve().parent
FUENTE = DESTINO.parent / "base_aceleraciones.csv"
VENTANA = 24
UMBRAL = 1.0
EJES = [f"acceleration_{eje}" for eje in "xyz"]


def main():
    # Leer como texto permite conservar exactamente los valores de origen.
    original = pd.read_csv(FUENTE, dtype=str, keep_default_na=False)
    original = original.loc[original.sensor_id.eq("1")].copy()
    original["orden"] = original.indice_muestra.astype(int)
    original = original.sort_values("orden").drop(columns="orden").reset_index(drop=True)
    numerico = original[EJES].astype(float)
    conservar = np.zeros(len(original), dtype=bool)
    for _, grupo in original.groupby("segmento_id", sort=False):
        ancho = min(VENTANA, len(grupo))
        if ancho < 2:
            continue
        varianzas = numerico.loc[grupo.index].rolling(ancho).var(ddof=1)
        indicador = np.sqrt(varianzas.sum(axis=1, min_count=3))
        for fin in np.flatnonzero(indicador.to_numpy() >= UMBRAL):
            conservar[grupo.index[fin - ancho + 1:fin + 1]] = True

    salida = original.loc[conservar].copy()
    assert not salida.empty
    nuevo_intervalo = (
        salida.indice_muestra.astype(int).diff().ne(1)
        | salida.segmento_id.ne(salida.segmento_id.shift())
    )
    salida.insert(0, "intervalo_seleccionado", nuevo_intervalo.cumsum().to_numpy())
    ruta = DESTINO / "vibraciones_representativas_sensor_1.csv"
    salida.to_csv(ruta, index=False, encoding="utf-8-sig")

    # Comprobar el archivo exportado contra las filas originales, sin redondeos.
    comprobacion = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(
        comprobacion[original.columns], original.loc[conservar].reset_index(drop=True)
    )
    assert comprobacion.indice_muestra.is_unique
    for _, grupo in salida.groupby("intervalo_seleccionado"):
        assert grupo.segmento_id.nunique() == 1
        assert grupo.indice_muestra.astype(int).diff().dropna().eq(1).all()

    resumen = []
    for numero, grupo in salida.groupby("intervalo_seleccionado"):
        resumen.append(
            f"| {numero} | {grupo.segmento_id.iloc[0]} | "
            f"{grupo.indice_muestra.iloc[0]} | {grupo.indice_muestra.iloc[-1]} | {len(grupo)} |"
        )
    texto = f"""# Vibraciones representativas del sensor 1

Fuente: `../base_aceleraciones.csv`, la misma base de la gráfica proporcionada.
Se seleccionaron {len(salida):,} de {len(original):,} observaciones ({len(salida)/len(original):.2%}),
en {len(resumen)} intervalos pertenecientes a {salida.segmento_id.nunique()} segmentos originales.

## Criterio de selección

Se interpreta «más representativas» como las oscilaciones de mayor amplitud visibles
en la gráfica. Dentro de cada segmento original se recorren ventanas de {VENTANA}
lecturas, con avance de una lectura. Se conserva la ventana completa cuando
sqrt(varianza_X + varianza_Y + varianza_Z) >= {UMBRAL}, usando varianzas muestrales
(ddof=1) en las unidades originales. Se unen las ventanas solapadas sin duplicar filas.
Este umbral es una elección exploratoria para extraer oscilaciones marcadas.

Si un segmento tiene entre 2 y {VENTANA-1} lecturas, se evalúa completo. Un segmento
de una sola lectura no permite medir variabilidad y queda fuera. La medida retira
la media local de cada eje: el nivel constante cercano a 10 en Z no se considera
por sí mismo vibración. No se cruzan límites de segmentos ni se rellenan huecos.
Se conservan todas las lecturas de las ventanas seleccionadas, incluidos cruces
por el nivel de reposo y un pequeño margen en los extremos de las oscilaciones.

## Contenido

`vibraciones_representativas_sensor_1.csv` conserva exactamente las columnas y
valores originales, incluidas fechas UTC, aceleraciones, índice y segmento.
Añade `intervalo_seleccionado` para distinguir bloques separados. `delta_t_s`
conserva su significado original: separación respecto a la fila anterior de la
base fuente, no necesariamente respecto a la fila anterior del CSV recortado.

| Intervalo | Segmento original | Índice inicial | Índice final | Lecturas |
|---|---|---:|---:|---:|
{chr(10).join(resumen)}

`seleccion_sensor_1.png` muestra los datos completos en gris y los intervalos
seleccionados en color, sobre el índice original de la gráfica.

Reproducción desde la raíz del proyecto:
`python estudio_final/vibraciones_representativas_sensor_1/extraer.py`.
El script verifica que los datos exportados coincidan exactamente con la fuente,
que no haya índices duplicados y que cada intervalo pertenezca a un único segmento.
La selección describe amplitud de oscilación; no asigna estados de salud ni fallas.
"""
    (DESTINO / "LEEME.md").write_text(texto, encoding="utf-8")

    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True, layout="constrained")
    for ax, eje, color in zip(axes, EJES, ["#2563eb", "#d97706", "#059669"]):
        ax.plot(original.indice_muestra.astype(int), numerico[eje], color="#cbd5e1", lw=0.6)
        for _, grupo in salida.groupby("intervalo_seleccionado"):
            ax.plot(grupo.indice_muestra.astype(int), grupo[eje].astype(float), color=color, lw=0.7)
        ax.set_ylabel(f"Aceleración {eje[-1].upper()}\n(unidades originales)")
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Índice de muestra original del sensor 1")
    fig.suptitle(f"Sensor 1: intervalos seleccionados en color\n{len(salida):,} lecturas · {len(resumen)} intervalos")
    fig.savefig(DESTINO / "seleccion_sensor_1.png", dpi=150)
    plt.close(fig)
    print(f"Exportado y verificado: {ruta}")
    print(f"Lecturas: {len(salida)}; intervalos: {len(resumen)}")


if __name__ == "__main__":
    main()
