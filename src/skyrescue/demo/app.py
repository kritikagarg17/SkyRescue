"""The demo in the browser, for this computer only.

Run with: python -m skyrescue.demo.app
"""

import os
import sys
import tempfile
from pathlib import Path

from skyrescue.data.common import CLASSES, DataError, make_parser, run_command
from skyrescue.data.inspect import BROKEN_IMAGE_ERRORS, load_image
from skyrescue.demo.events import Event
from skyrescue.demo.gradcam import EXPLANATION, explain, for_display
from skyrescue.demo.predictor import Prediction, Predictor, load_predictor
from skyrescue.demo.rules import ALERT, NOT_SURE
from skyrescue.demo.video import VideoResult, analyse_video, frame_table

NOTICE = (
    "**Learning project. Not for real emergencies. Works on aerial photos only. It recognises "
    "visible disasters and does not predict them.**"
)
PHOTO_TYPES = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"]
VIDEO_TYPES = [".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"]
MAX_MB = 200
CACHE_CHECK_SECONDS, CACHE_AGE_SECONDS = 600, 3600
# Without Gradio's "share" button, which would upload a picture to a public website.
IMAGE_BUTTONS = ["download", "fullscreen"]
# Gradio forces square tiles in a box of fixed height, so a wide key frame had a large empty area
# above it and its caption was cut off. These rules let every tile be as high as its picture.
KEY_FRAME_CLASS = "key-frames"
PAGE_CSS = f"""
.{KEY_FRAME_CLASS} .grid-wrap {{ max-height: none !important; }}
.{KEY_FRAME_CLASS} .thumbnail-lg {{ aspect-ratio: auto !important; }}
.{KEY_FRAME_CLASS} .thumbnail-lg > img {{ height: auto !important; max-height: 460px; }}
"""
EVENT_HEADERS = ["start", "end", "status", "class", "highest confidence"]


# --- 1. Check the upload --------------------------------------------------------------


def check_upload(path: str | None, types: list[str], kind: str) -> Path:
    """Stop with a friendly sentence if this file cannot work."""
    if not path:
        raise DataError(f"Please choose a {kind} first.")
    file = Path(path)
    if file.suffix.lower() not in types:
        raise DataError(f"This is not a supported {kind}. Please use one of: {', '.join(types)}")
    if file.stat().st_size > MAX_MB * 1024 * 1024:
        raise DataError(f"This file is too large. The limit is {MAX_MB} MB.")
    return file


# --- 2. Photo mode --------------------------------------------------------------------


def readable(class_name: str) -> str:
    return class_name.replace("_", " ")


def describe_status(result: Prediction) -> str:
    """Write the answer in large text. NOT SURE names the two most likely classes."""
    first, second = result.ranking[:2]
    if result.status == NOT_SURE:
        options = " or ".join(
            f"{readable(CLASSES[index])} ({result.probabilities[index]:.0%})"
            for index in (first, second)
        )
        return f"# NOT SURE\n\nIt could be {options}. A person should look at this photo."
    return (
        f"# {result.status}\n\n"
        f"Class: **{readable(result.class_name)}**. "
        f"Calibrated confidence: **{result.confidence:.0%}**."
    )


def analyse_photo(predictor: Predictor, path: str | None) -> tuple:
    """Return status, probabilities, original, heatmap and warnings for one photo."""
    file = check_upload(path, PHOTO_TYPES, "photo")
    try:
        photo = load_image(file)
    except BROKEN_IMAGE_ERRORS as error:
        raise DataError("This photo cannot be read. The file may be damaged.") from error
    result = predictor.predict(photo)
    view = predictor.settings["view"]
    heatmap = explain(predictor.model, photo, result.small, view, result.ranking[0])
    probabilities = {
        readable(name): float(value)
        for name, value in zip(CLASSES, result.probabilities, strict=True)
    }
    warnings = "\n".join(f"- {text} The answer may be less reliable." for text in result.warnings)
    return describe_status(result), probabilities, for_display(photo), heatmap, warnings


# --- 3. Video mode --------------------------------------------------------------------


def as_clock(seconds: float) -> str:
    """Write 75.5 as 1:15.5, the way video players show it."""
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"


def event_row(event: Event) -> list[str]:
    return [
        as_clock(event.start),
        as_clock(event.end),
        event.status,
        readable(event.class_name),
        f"{event.best.prediction.confidence:.0%}",
    ]


def describe_video(result: VideoResult) -> str:
    """Summarise the video in large text. "No alert" is never called safe."""
    statuses = {event.status for event in result.events}
    if ALERT in statuses:
        title = "ALERT"
    elif statuses:
        title = "PLEASE CHECK"
    else:
        title = "NO ALERT"
    notes = "\n".join(f"- {note}" for note in result.notes)
    return f"# {title}\n\n{len(result.frames)} frames were checked.\n\n{notes}"


def show_video(predictor: Predictor, path: str | None, work: Path) -> tuple:
    """Return summary, events, key frames, frame table, annotated video and CSV."""
    file = check_upload(path, VIDEO_TYPES, "video")
    # Gradio has already copied the last result to its own cache, so ours can be replaced.
    folder = work / "video"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink(missing_ok=True)
    result = analyse_video(predictor, file, folder / "annotated.mp4")
    table = frame_table(result.frames)
    csv = folder / "frames.csv"
    table.to_csv(csv, index=False)
    gallery = [
        (
            picture,
            f"{event.status} at {as_clock(event.best.time)}: "
            f"{readable(event.best.prediction.class_name)}, "
            f"{event.best.prediction.confidence:.0%} ({event.best.prediction.status})",
        )
        for picture, event in zip(result.key_frames, result.events, strict=True)
    ]
    shown = table[["time_seconds", "status", "class", "confidence", "quality_warnings"]]
    annotated = str(result.annotated) if result.annotated else None
    events = [event_row(event) for event in result.events]
    return describe_video(result), events, gallery, annotated, shown, str(csv)


# --- 4. The page ----------------------------------------------------------------------


def build_app(predictor: Predictor, work: Path):
    """Build the page without starting a server, so that a test can do it too."""
    # Imported here because Gradio reads GRADIO_TEMP_DIR, which main() sets, while it is imported.
    import gradio as gr

    def friendly(work_function, *args):
        """Show our own messages in the browser instead of a general error."""
        try:
            return work_function(*args)
        except DataError as error:
            raise gr.Error(str(error), print_exception=False) from error

    with gr.Blocks(
        title="SkyRescue demo",
        analytics_enabled=False,
        delete_cache=(CACHE_CHECK_SECONDS, CACHE_AGE_SECONDS),
    ) as app:
        gr.Markdown("# SkyRescue demo")
        gr.Markdown(NOTICE)
        if predictor.warning:
            gr.Markdown(f"**Warning:** {predictor.warning}")

        with gr.Tab("Photo"):
            photo_file = gr.File(label="Aerial photo", file_types=PHOTO_TYPES, type="filepath")
            photo_button = gr.Button("Check photo", variant="primary")
            photo_status = gr.Markdown()
            photo_warnings = gr.Markdown()
            with gr.Row():
                original = gr.Image(label="Original", interactive=False, buttons=IMAGE_BUTTONS)
                heatmap = gr.Image(
                    label="What influenced the answer", interactive=False, buttons=IMAGE_BUTTONS
                )
            gr.Markdown(EXPLANATION)
            probabilities = gr.Label(
                label="All probabilities", num_top_classes=len(CLASSES), show_heading=False
            )
            photo_outputs = [photo_status, probabilities, original, heatmap, photo_warnings]
            # Clear first: otherwise an error would leave the answer of the last photo on screen.
            photo_button.click(lambda: [None] * len(photo_outputs), outputs=photo_outputs).then(
                lambda path: friendly(analyse_photo, predictor, path), photo_file, photo_outputs
            )

        with gr.Tab("Video"):
            video_file = gr.File(label="Aerial video", file_types=VIDEO_TYPES, type="filepath")
            video_button = gr.Button("Check video", variant="primary")
            video_status = gr.Markdown()
            events = gr.Dataframe(headers=EVENT_HEADERS, label="Events", interactive=False)
            gallery = gr.Gallery(
                label="Key frame of each event",
                elem_classes=KEY_FRAME_CLASS,
                height="auto",
                columns=2,
                object_fit="contain",
                fit_columns=False,
                interactive=False,
                buttons=IMAGE_BUTTONS,
            )
            gr.Markdown(EXPLANATION)
            annotated = gr.Video(
                label="Annotated video", interactive=False, height=420, buttons=["download"]
            )
            frames = gr.Dataframe(label="Every checked frame", interactive=False)
            csv = gr.File(label="All frames as CSV", interactive=False)
            video_outputs = [video_status, events, gallery, annotated, frames, csv]
            video_button.click(lambda: [None] * len(video_outputs), outputs=video_outputs).then(
                lambda path: friendly(show_video, predictor, path, work), video_file, video_outputs
            )
    return app


def start(root: Path) -> None:
    """Start the page on this computer only.

    Uploads and results are written to one temporary folder, which is deleted
    when the program ends normally (Ctrl+C). After a crash it can stay behind.
    """
    predictor = load_predictor(root)
    with tempfile.TemporaryDirectory(prefix="skyrescue_", ignore_cleanup_errors=True) as folder:
        os.environ["GRADIO_TEMP_DIR"] = folder
        import gradio as gr

        # System fonts, because the default theme asks Google for its fonts.
        theme = gr.themes.Default(
            font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"]
        )
        print("Press Ctrl+C to stop.")
        build_app(predictor, Path(folder)).launch(
            server_name="127.0.0.1",
            share=False,
            max_file_size=f"{MAX_MB}mb",
            theme=theme,
            css=PAGE_CSS,
        )


def main(argv: list[str] | None = None) -> int:
    args = make_parser("Start the photo and video demo.").parse_args(argv)
    return run_command(lambda: start(args.root))


if __name__ == "__main__":
    sys.exit(main())
