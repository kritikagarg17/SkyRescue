"""The Colab notebook cannot run here, but its structure and syntax can be checked."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "sprint1_colab.ipynb"


def load_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    return notebook["cells"]


def test_code_is_valid_and_has_no_outputs():
    """Saved outputs could contain dataset photos, so they must never be committed."""
    for cell in load_cells():
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))


def test_every_code_cell_follows_an_explanation():
    kinds = [cell["cell_type"] for cell in load_cells()]
    for index, kind in enumerate(kinds):
        if kind == "code":
            assert kinds[index - 1] == "markdown"


def test_uses_main_by_default_and_never_remakes_the_split():
    code = "\n".join("".join(c["source"]) for c in load_cells() if c["cell_type"] == "code")
    assert 'BRANCH = "main"' in code
    assert "skyrescue.data.split" not in code
    assert "skyrescue.data.inspect" not in code
