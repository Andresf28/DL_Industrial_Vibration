"""Rebuild both window datasets and compare them with the archived inputs."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
STUDY = BUILD / "estudio_final"
SELECTED = STUDY / "vibraciones_representativas_sensor_1"


def run(script, *args):
    subprocess.run([sys.executable, script, *args], cwd=BUILD, check=True)


def verify(directory, size):
    reference = ROOT / "data" / f"windows_{size}"
    for split in ("train", "val", "test"):
        filename = split + ".npz"
        with np.load(directory / filename) as actual, np.load(reference / filename) as expected:
            for key in expected.files:
                if np.issubdtype(expected[key].dtype, np.floating):
                    np.testing.assert_allclose(actual[key], expected[key], atol=1e-12, rtol=1e-12)
                else:
                    np.testing.assert_array_equal(actual[key], expected[key])
    print(f"Verified all three splits for {size}-reading windows.")


def main():
    # The original scripts write beside their inputs. Stage them away from archived data.
    shutil.copytree(ROOT / "preprocessing", BUILD, dirs_exist_ok=True)
    run(BUILD / "preparar_aceleraciones.py", ROOT / "data/sensor_records.csv.gz",
        "--salida", STUDY / "auditoria_segmentos", "--salto-segundos", "10")
    run(STUDY / "unificar_segmentos.py")
    run(SELECTED / "extraer.py")
    run(SELECTED / "enventanar.py", "--tamano", "12", "--avance", "6")
    short = SELECTED / "division_por_segmento"
    long = SELECTED / "division_por_segmento_24_50"
    run(short / "dividir_y_etiquetar.py")
    run(long / "preparar_dataset.py")
    verify(short, 12)
    verify(long, 24)


if __name__ == "__main__":
    main()
