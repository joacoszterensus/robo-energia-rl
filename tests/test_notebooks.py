"""Los cuatro notebooks: JSON válido, celdas que compilan, sin comprensiones y que corren de punta a punta."""

import ast
import json
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(RAIZ.glob("parte*.ipynb"))
ARCHIVOS_CITADOS = {
    "parte1_pueblo.ipynb": "recetas_robo.png",
    "parte4_que_aprendio.ipynb": "p4_comportamiento.png",
}


def _celdas_de_codigo(ruta):
    cuaderno = json.loads(ruta.read_text(encoding="utf-8"))
    assert cuaderno["nbformat"] == 4
    celdas = []
    for celda in cuaderno["cells"]:
        if celda["cell_type"] == "code":
            celdas.append("".join(celda["source"]))
    return celdas


def test_estan_los_cuatro_notebooks():
    assert len(NOTEBOOKS) == 4


@pytest.mark.parametrize("ruta", NOTEBOOKS, ids=lambda ruta: ruta.name)
def test_las_celdas_compilan(ruta):
    for codigo in _celdas_de_codigo(ruta):
        compile(codigo, ruta.name, "exec")


@pytest.mark.parametrize("ruta", NOTEBOOKS, ids=lambda ruta: ruta.name)
def test_las_celdas_no_tienen_comprensiones(ruta):
    prohibidos = (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)
    for codigo in _celdas_de_codigo(ruta):
        for nodo in ast.walk(ast.parse(codigo)):
            assert not isinstance(nodo, prohibidos), f"{ruta.name}, línea {nodo.lineno}"


@pytest.mark.parametrize("ruta", NOTEBOOKS, ids=lambda ruta: ruta.name)
def test_se_ejecutan_sin_error(ruta, tmp_path, monkeypatch):
    # Los notebooks leen `outputs/results` y guardan en `outputs/figures` desde la raíz: se corren en una
    # carpeta temporal con los resultados del repo, para no pisar las figuras versionadas.
    (tmp_path / "outputs" / "figures").mkdir(parents=True)
    (tmp_path / "outputs" / "results").symlink_to(RAIZ / "outputs" / "results", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)  # sin ventanas: las figuras se ven en el notebook
    espacio = {}
    for codigo in _celdas_de_codigo(ruta):
        exec(compile(codigo, ruta.name, "exec"), espacio)
        plt.close("all")
    figura = ARCHIVOS_CITADOS.get(ruta.name)
    if figura is not None:
        assert (tmp_path / "outputs" / "figures" / figura).is_file()
