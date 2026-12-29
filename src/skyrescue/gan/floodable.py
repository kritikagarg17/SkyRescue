"""Let a person pick the normal photos that could really flood. Only attempt 2 uses the list.

This was decided after seeing attempt 1: water cannot be painted into a photo of the sky. The page
runs on this computer only. It shows allowed normal train photos and never a fake, a validation or a
test photo.

Run with: python -m skyrescue.gan.floodable [--out GAN] [--force]
          python -m skyrescue.gan.floodable --check
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from skyrescue.data.common import SEED, DataError, make_parser, run_command, write_table
from skyrescue.gan.common import CONFIG_FILE, FLOODABLE_CSV, attempt_folder, replace_safely
from skyrescue.gan.data import FLOODABLE_COLUMNS, AllowedPhotos, fakes_needed, read_gan_photos
from skyrescue.train.run import read_json, write_json

RULE = (
    "Seen from above or from a height, with streets, houses, fields or trees on fairly flat ground "
    "that water could cover. Not: only sky, only sea or river, steep mountains, close-ups, night "
    "photos."
)
PER_PAGE = 40
PER_ROW = 5
WANTED = 400  # with this many the picking stops
PROGRESS_JSON = Path("data/interim/floodable_progress.json")  # not in git
SUMMARY_MD = Path("reports/gan_summary.md")
# Seed 42 alone would give the order in which attempt 1 chose its parents, so the first pages would
# show photos whose fakes the person has already seen. The second number gives another order.
PAGE_STREAM = 4
PAGE_CSS = """
.tile { border: 5px solid transparent; border-radius: 8px; }
.tile:has(input:checked) { border-color: #1a9850; }
.tile img { cursor: pointer; }
"""


# --- 1. The picking, without any page -------------------------------------------------


class Picker:
    """Remember what was viewed and picked, and save it after every page."""

    def __init__(self, root: Path, normals: pd.DataFrame, needed: int):
        self.root, self.normals, self.needed = root, normals, needed
        order = np.random.default_rng([SEED, PAGE_STREAM]).permutation(len(normals))
        self.order = normals["path"].iloc[order].tolist()
        self.pages = -(-len(self.order) // PER_PAGE)
        self.viewed_pages = 0
        self.picks: dict[int, list[str]] = {}
        if (root / PROGRESS_JSON).is_file():
            saved = read_json(root / PROGRESS_JSON)
            if saved["order"] != self.order:
                raise DataError(f"{root / PROGRESS_JSON} belongs to another list of photos.")
            self.viewed_pages = saved["viewed_pages"]
            self.picks = {int(page): paths for page, paths in saved["picks"].items()}

    def paths(self, page: int) -> list[str]:
        return self.order[page * PER_PAGE : (page + 1) * PER_PAGE]

    @property
    def viewed(self) -> int:
        return min(self.viewed_pages * PER_PAGE, len(self.order))

    @property
    def picked(self) -> list[str]:
        """Return the picks of all finished pages. A page that is only half done does not count."""
        return [path for page in range(self.viewed_pages) for path in self.picks.get(page, [])]

    @property
    def complete(self) -> bool:
        """Say if the picking is over. Nobody can stop early at a number that looks convenient."""
        saw_all = self.viewed == len(self.order)
        return len(self.picked) >= WANTED or (saw_all and len(self.picked) >= self.needed)

    def first_page(self) -> int:
        """Continue at the first page that is not finished."""
        return min(self.viewed_pages, self.pages - 1) if not self.complete else self.last_page()

    def last_page(self) -> int:
        return max(self.viewed_pages - 1, 0)

    def save(self, page: int, picked: list[str], finished: bool) -> None:
        """Save the ticks of one page. Only a finished page counts as viewed."""
        if page > self.viewed_pages or not set(picked) <= set(self.paths(page)):
            raise DataError("These ticks do not belong to this page. Reload the page.")
        self.picks[page] = picked
        if finished:
            self.viewed_pages = max(self.viewed_pages, page + 1)
        state = {"order": self.order, "viewed_pages": self.viewed_pages, "picks": self.picks}
        replace_safely(self.root / PROGRESS_JSON, lambda part: write_json(state, part))

    def next_page(self, page: int) -> int:
        """Show a new page only while photos are still missing."""
        may_open_new = not self.complete and self.viewed_pages < self.pages
        return min(page + 1, self.viewed_pages if may_open_new else self.last_page())

    def table(self) -> pd.DataFrame:
        """List paths, hashes, groups and the number of viewed photos. No picture is inside."""
        if not self.complete:
            raise DataError(
                f"{len(self.picked)} photos qualify. Go on until {WANTED} do. If you have seen all "
                f"{len(self.order)} photos, {self.needed} are enough."
            )
        rows = self.normals[self.normals["path"].isin(self.picked)]
        return rows.assign(viewed=self.viewed)[FLOODABLE_COLUMNS]

    def status(self, page: int) -> str:
        text = (
            f"**Page {page + 1} of at most {self.pages}. "
            f"{len(self.picked)} of {WANTED} qualify, {self.viewed} photos viewed.**"
        )
        if self.complete:
            text += " That is enough. Press **Save the list**."
        elif self.viewed == len(self.order):
            text += f" You have seen all photos, but at least {self.needed} must qualify."
        return text


def check_may_write(root: Path, out: Path | None, force: bool) -> None:
    """Protect a list that is in use. After attempt 2 has started, even --force does not help."""
    started = out is not None and (attempt_folder(out, 2) / CONFIG_FILE).is_file()
    summary = root / SUMMARY_MD
    if started or (summary.is_file() and "## Attempt 2" in summary.read_text(encoding="utf-8")):
        raise DataError("Attempt 2 has started, so the list of floodable photos is final.")
    if (root / FLOODABLE_CSV).exists() and not force:
        raise DataError(f"{root / FLOODABLE_CSV} already exists. Use --force to replace it.")


def save_list(picker: Picker, out: Path | None, force: bool) -> str:
    """Write the list, and read it back to be sure that attempt 2 will accept it."""
    check_may_write(picker.root, out, force)
    table = picker.table()
    replace_safely(picker.root / FLOODABLE_CSV, lambda part: write_table(table, part))
    read_gan_photos(picker.root, attempt=2)
    return (
        f"Saved: {len(table)} floodable of {picker.viewed} viewed photos in "
        f"{FLOODABLE_CSV.as_posix()}. Commit this file. You can close the page and press Ctrl+C."
    )


# --- 2. The page ----------------------------------------------------------------------


def build_page(picker: Picker, photos: AllowedPhotos, out: Path | None, force: bool):
    """Build the page: 40 photos with a tick box each. A click on a photo also sets the tick."""
    # Imported here because Gradio reads GRADIO_TEMP_DIR, which start() sets, while it is imported.
    import gradio as gr

    def friendly(work, *args):
        try:
            return work(*args)
        except DataError as error:
            raise gr.Error(str(error), print_exception=False) from error

    def show(page: int) -> list:
        """Fill all places. The last page can have fewer photos than places."""
        paths, picked = picker.paths(page), set(picker.picks.get(page, []))
        images, ticks = [], []
        for place in range(PER_PAGE):
            path = paths[place] if place < len(paths) else None
            picture = photos.open(path) if path else None
            images.append(gr.update(value=picture, visible=path is not None))
            ticks.append(gr.update(value=path in picked, visible=path is not None))
        return [page, picker.status(page), *images, *ticks]

    def store(page: int, ticks: tuple, finished: bool) -> None:
        chosen = [path for path, on in zip(picker.paths(page), ticks, strict=False) if on]
        friendly(picker.save, page, chosen, finished)

    def go_on(page: int, *ticks) -> list:
        store(page, ticks, finished=True)
        return show(picker.next_page(page))

    def go_back(page: int, *ticks) -> list:
        store(page, ticks, finished=False)
        return show(max(page - 1, 0))

    def finish(page: int, *ticks) -> str:
        store(page, ticks, finished=False)
        return friendly(save_list, picker, out, force)

    with gr.Blocks(title="Floodable photos", analytics_enabled=False) as page_app:
        gr.Markdown("# Which photos could flood?")
        gr.Markdown(f"Click every photo that fits this rule: **{RULE}**")
        status = gr.Markdown()
        page = gr.State(0)
        images, ticks = [], []
        for start in range(0, PER_PAGE, PER_ROW):
            with gr.Row():
                for place in range(start, min(start + PER_ROW, PER_PAGE)):
                    with gr.Column(min_width=150, elem_classes="tile"):
                        image = gr.Image(
                            show_label=False,
                            interactive=False,
                            height=200,
                            buttons=["fullscreen"],
                            format="jpeg",
                        )
                        tick = gr.Checkbox(label=f"{place + 1}: could flood")
                    # Runs in the browser only, so it reacts at once.
                    image.select(None, tick, tick, js="(on) => !on")
                    images.append(image)
                    ticks.append(tick)
        with gr.Row():
            back = gr.Button("Save and go back")
            forward = gr.Button("Save and go on", variant="primary")
            done = gr.Button("Save the list")
        result = gr.Markdown()
        to_top = "() => window.scrollTo(0, 0)"
        everything = [page, status, *images, *ticks]
        page_app.load(lambda: show(picker.first_page()), outputs=everything)
        back.click(go_back, [page, *ticks], everything).then(None, js=to_top)
        forward.click(go_on, [page, *ticks], everything).then(None, js=to_top)
        done.click(finish, [page, *ticks], result)
    return page_app


def start(root: Path, out: Path | None, force: bool) -> None:
    """Start the page on this computer only. Shown photos are copied to a temporary folder."""
    check_may_write(root, out, force)
    split, normals, floods = read_gan_photos(root)
    photos = AllowedPhotos(root, normals, floods.iloc[:0])  # this page needs no flood photo
    picker = Picker(root, normals, fakes_needed(split))
    with tempfile.TemporaryDirectory(prefix="skyrescue_", ignore_cleanup_errors=True) as folder:
        os.environ["GRADIO_TEMP_DIR"] = folder
        os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
        import gradio as gr

        # System fonts, because the default theme asks Google for its fonts.
        theme = gr.themes.Default(
            font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"]
        )
        print("Every page is saved. Press Ctrl+C to stop, and run the command again to continue.")
        build_page(picker, photos, out, force).launch(
            server_name="127.0.0.1", share=False, inbrowser=True, theme=theme, css=PAGE_CSS
        )


def check(root: Path) -> None:
    """Say if attempt 2 can use the saved list."""
    _, normals, _ = read_gan_photos(root, attempt=2)
    print(f"The list is fine: {len(normals)} floodable photos.")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser("Pick the normal photos that could flood.")
    parser.add_argument("--out", type=Path, help="GAN folder, to see if attempt 2 has started")
    parser.add_argument("--force", action="store_true", help="replace an existing list")
    parser.add_argument("--check", action="store_true", help="only check the saved list")
    args = parser.parse_args(argv)
    if args.check:
        return run_command(lambda: check(args.root))
    return run_command(lambda: start(args.root, args.out, args.force))


if __name__ == "__main__":
    sys.exit(main())
