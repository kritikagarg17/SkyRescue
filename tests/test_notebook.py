"""The Colab notebook cannot run here, but its structure and syntax can be checked."""

import ast
import json
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "notebooks"
SPRINT_1, SPRINT_3 = "sprint1_colab.ipynb", "sprint3_few_floods_colab.ipynb"
both = pytest.mark.parametrize("name", [SPRINT_1, SPRINT_3])


def load_cells(name):
    notebook = json.loads((FOLDER / name).read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    return notebook["cells"]


@both
def test_code_is_valid_and_has_no_outputs(name):
    """Saved outputs could contain dataset photos, so they must never be committed."""
    for cell in load_cells(name):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))


@both
def test_every_code_cell_follows_an_explanation(name):
    kinds = [cell["cell_type"] for cell in load_cells(name)]
    for index, kind in enumerate(kinds):
        if kind == "code":
            assert kinds[index - 1] == "markdown"


@both
def test_uses_main_by_default_and_never_remakes_the_split(name):
    code = "\n".join("".join(c["source"]) for c in load_cells(name) if c["cell_type"] == "code")
    assert 'BRANCH = "main"' in code
    assert "skyrescue.data.split" not in code
    assert "skyrescue.data.inspect" not in code


def test_sprint_3_only_reads_the_sprint_1_folder():
    """Arm B must stay as it is, so its folder may only be looked at and given to the report."""
    cells = [c for c in load_cells(SPRINT_3) if c["cell_type"] == "code"]
    code = "\n".join("".join(cell["source"]) for cell in cells)
    assert 'OUT = "/content/drive/MyDrive/SkyRescue/sprint3"' in code
    assert code.count("SkyRescue/sprint1") == 1
    assert code.count("--out") == 2
    assert code.count('"--out",\n    OUT,') == 2
    assert '"--baseline-runs",\n    BASELINE,' in code
    assert code.count('"B50",\n    "B20",') == 2
    assert '"A"' not in code and '"B",' not in code
