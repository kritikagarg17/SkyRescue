"""The Colab and Kaggle notebooks cannot run here, but their structure and syntax can be checked."""

import ast
import json
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "notebooks"
SPRINT_1, SPRINT_3 = "sprint1_colab.ipynb", "sprint3_few_floods_colab.ipynb"
GAN = "sprint3_gan_colab.ipynb"
KAGGLE = "sprint3_gan_kaggle.ipynb"
every = pytest.mark.parametrize("name", [SPRINT_1, SPRINT_3, GAN, KAGGLE])


def load_cells(name):
    notebook = json.loads((FOLDER / name).read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    return notebook["cells"]


@every
def test_code_is_valid_and_has_no_outputs(name):
    """Saved outputs could contain dataset photos, so they must never be committed."""
    for cell in load_cells(name):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))


@every
def test_every_code_cell_follows_an_explanation(name):
    kinds = [cell["cell_type"] for cell in load_cells(name)]
    for index, kind in enumerate(kinds):
        if kind == "code":
            assert kinds[index - 1] == "markdown"


@every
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


def test_gan_notebook_checks_space_first_and_waits_for_the_person():
    """Run all must stop after the grids, before anything is chosen or generated."""
    code = ["".join(c["source"]) for c in load_cells(GAN) if c["cell_type"] == "code"]

    def place(text):
        return next(number for number, cell in enumerate(code) if text in cell)

    training = [n for n, cell in enumerate(code) if "gan.train" in cell and "--smoke" not in cell]
    assert place("drive.mount") < place("gan.space") < training[0] < place('"grids"')
    assert place('"grids"') < place("SNAPSHOT = None") < place("gan.generate")
    assert place("gan.generate") < place("REJECTED = None") < place("gan.report")
    for name, command in (("SNAPSHOT", "gan.choose"), ("REJECTED", '"--reject"')):
        cell = code[place(f"{name} = None")]
        assert cell.index("raise RuntimeError") < cell.index(command)
    assert 'OUT = "/content/drive/MyDrive/SkyRescue/gan"' in "\n".join(code)
    assert "ATTEMPT = 1" in code[0]
    assert "train.run" not in "\n".join(code)  # no classifier in this part


def test_kaggle_notebook_order_and_folders():
    cells = load_cells(KAGGLE)
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    everything = "\n".join(code)

    def place(text):
        return next(number for number, cell in enumerate(code) if text in cell)

    smoke = place('"--smoke"')
    training = place('"--hours"')
    assert place('"--check"') < place('"start"') < place("gan.space") < place("data.download")
    assert place("train.prepare") < smoke < training < place('"grids"') < place("SNAPSHOT = None")
    assert place("gan.generate") < place("REJECTED = None") < place('"pack"') == len(code) - 1
    assert '"/tmp/gan"' in code[smoke]  # the smoke run never reaches the output
    assert 'REPO = "/tmp/SkyRescue"' in code[0] and 'OUT = "/kaggle/working/gan"' in code[0]
    assert everything.count('"--attempt",') == everything.count('"2",') == 7
    assert "google.colab" not in everything and "train.run" not in everything
    assert "gan.report" not in everything  # the report needs both attempts


def test_kaggle_run_without_a_person_reaches_the_zip():
    """Save & Run All must not stop at the questions, or the zip would never be made."""
    code = ["".join(c["source"]) for c in load_cells(KAGGLE) if c["cell_type"] == "code"]
    calls = []
    names = {
        "run_step": lambda *command: calls.append(command),
        "sys": type("sys", (), {"executable": "python"}),
        "OUT": "gan",
        "FOLDER": Path("nowhere"),
        "TRAINED": True,
        "display": None,
        "Image": None,
    }
    first = next(number for number, cell in enumerate(code) if "SNAPSHOT = None" in cell)
    for cell in code[first:]:
        exec(cell, names)
    assert [call[2:4] for call in calls] == [("skyrescue.gan.kaggle", "pack")]


def test_kaggle_notebook_asks_the_new_question():
    text = " ".join("".join(c["source"]).replace("\n", " ") for c in load_cells(KAGGLE))
    assert "Is there land in the fake that now looks covered by water?" in text
    assert "private" in text and "review.json" in text
