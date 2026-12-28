"""Look at the raw images: what is there, what is broken, what is nearly the same.

Run with: python -m skyrescue.data.inspect
"""

import struct
import sys
from collections import Counter
from pathlib import Path

import imagehash
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from skyrescue.data.common import (
    CLASSES,
    INVENTORY_CSV,
    INVENTORY_REPORT,
    PAIRS_CSV,
    PREVIEW_PNG,
    RAW_DIR,
    SEED,
    DataError,
    file_hash,
    make_parser,
    markdown_table,
    run_command,
    write_table,
    write_text,
)

matplotlib.use("Agg")  # draw to a file; no window, so it also works on Colab and in CI
import matplotlib.pyplot as plt  # noqa: E402

SOURCE = "aider_v1.0"
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp",
}  # fmt: skip
CLASS_KEYWORDS = {
    "collapsed_building": ["collaps", "building"],
    "fire": ["fire"],
    "flood": ["flood"],
    "traffic": ["traffic"],
    "normal": ["normal"],
}
# Everything Pillow is known to raise for a damaged file.
BROKEN_IMAGE_ERRORS = (
    OSError, SyntaxError, ValueError, EOFError, struct.error, Image.DecompressionBombError,
)  # fmt: skip

MAX_DISTANCE = 12
CHUNK_ROWS = 512
PREVIEW_DISTANCES = [0, 2, 4, 6, 8, 10, 12]
PREVIEW_PAIRS = 10
PREVIEW_COLUMNS = 5
THUMBNAIL_PIXELS = 200


# --- 1. Find the images and their classes ---------------------------------------------


def list_files(raw_dir: Path) -> tuple[list[Path], Counter]:
    """Return the image files, plus a count of other file types so nothing is ignored silently.

    macOS adds "__MACOSX" folders and "._name" files to zips. They look like
    images by name but hold only metadata, so they are skipped.
    """
    if not raw_dir.is_dir():
        raise DataError(f"{raw_dir} not found. Run 'python -m skyrescue.data.download' first.")
    images = []
    other_types = Counter()
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
        else:
            other_types[path.suffix.lower() or "(no extension)"] += 1
    if not images:
        raise DataError(f"No images found in {raw_dir}.")
    return images, other_types


def matching_classes(folder_name: str) -> list[str]:
    """Return every class whose keyword appears in the folder name."""
    name = folder_name.lower()
    return [
        class_name
        for class_name, keywords in CLASS_KEYWORDS.items()
        if any(keyword in name for keyword in keywords)
    ]


def map_folders(images: list[Path], raw_dir: Path) -> dict[Path, str]:
    """Map each folder that holds images to one class, or stop.

    A wrong guess here would silently mislabel a whole folder, so an unclear
    name is an error for a human to solve.
    """
    mapping = {}
    unclear = []
    for folder, count in sorted(Counter(path.parent for path in images).items()):
        shown = folder.relative_to(raw_dir).as_posix()
        matches = matching_classes(folder.name)
        print(f"  {shown}: {count} image files -> {' + '.join(matches) or 'no class'}")
        if len(matches) == 1:
            mapping[folder] = matches[0]
        else:
            unclear.append(f"{shown} ({count} files, matches: {', '.join(matches) or 'nothing'})")
    if unclear:
        raise DataError("These folders do not match exactly one class:\n  " + "\n  ".join(unclear))
    return mapping


# --- 2. Read every image --------------------------------------------------------------


def load_image(path: Path) -> Image.Image:
    """Decode the whole image, turned the way a person would see it.

    Image.open reads only the header, so a cut-off file looks fine until the
    pixels are needed. convert() forces the full decode. The EXIF rotation is
    applied because cameras often store a photo sideways plus a "rotate me" tag.
    """
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def describe_image(path: Path) -> dict:
    """Measure one image.

    sha256 finds byte-for-byte copies. phash describes what the image looks
    like, so it also finds resized or recompressed copies. The hash of the
    mirrored image is stored too, because mirroring changes a phash completely.
    """
    image = load_image(path)
    return {
        "width": image.width,
        "height": image.height,
        "sha256": file_hash(path, "sha256"),
        "phash": str(imagehash.phash(image, hash_size=8)),
        "phash_flipped": str(imagehash.phash(ImageOps.mirror(image), hash_size=8)),
    }


def build_inventory(
    images: list[Path], folder_classes: dict[Path, str], root: Path
) -> tuple[pd.DataFrame, list[list[str]]]:
    """Describe every image. Broken files are logged and skipped, not fatal."""
    rows = []
    broken = []
    for number, path in enumerate(images, start=1):
        relative = path.relative_to(root).as_posix()
        try:
            details = describe_image(path)
        except BROKEN_IMAGE_ERRORS as error:
            print(f"  Broken, skipped: {relative} ({error})")
            # Only the error type goes in the report: the message can hold a private local path.
            broken.append([relative, folder_classes[path.parent], type(error).__name__])
            continue
        rows.append(
            {"path": relative, "class": folder_classes[path.parent], "source": SOURCE, **details}
        )
        if number % 500 == 0:
            print(f"  Read {number} of {len(images)}")
    if not rows:
        raise DataError("Every image file is broken.")
    return pd.DataFrame(rows), broken


# --- 3. Compare all pairs -------------------------------------------------------------


def to_bits(hashes: pd.Series) -> np.ndarray:
    """Turn 16-character hex hashes into 64-bit integers, which numpy can compare at once."""
    return np.array([int(text, 16) for text in hashes], dtype=np.uint64)


def find_pairs(inventory: pd.DataFrame, chunk_rows: int = CHUNK_ROWS) -> pd.DataFrame:
    """Find all image pairs at distance 0 to MAX_DISTANCE.

    The distance is the number of differing bits: XOR marks them, bitwise_count
    counts them. Working in chunks of rows avoids one huge n x n table in memory.
    """
    normal = to_bits(inventory["phash"])
    flipped = to_bits(inventory["phash_flipped"])
    found = []
    for start in range(0, len(normal), chunk_rows):
        rows = normal[start : start + chunk_rows, None]
        normal_distance = np.bitwise_count(rows ^ normal)
        flipped_distance = np.bitwise_count(rows ^ flipped)
        distance = np.minimum(normal_distance, flipped_distance)
        first, second = np.nonzero(distance <= MAX_DISTANCE)
        # Keep each pair once and never compare an image with itself.
        once = second > first + start
        first, second = first[once], second[once]
        found.append(
            pd.DataFrame(
                {
                    "a": first + start,
                    "b": second,
                    "distance": distance[first, second].astype(int),
                    "mirrored": flipped_distance[first, second] < normal_distance[first, second],
                }
            )
        )
    pairs = pd.concat(found, ignore_index=True)

    path, class_name, sha = (inventory[name].to_numpy() for name in ("path", "class", "sha256"))
    a, b = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    return pd.DataFrame(
        {
            "path_a": path[a],
            "path_b": path[b],
            "class_a": class_name[a],
            "class_b": class_name[b],
            "distance": pairs["distance"],
            "mirrored": pairs["mirrored"],
            "same_file": sha[a] == sha[b],
        }
    )


# --- 4. Preview picture ---------------------------------------------------------------


def take_evenly(pairs: pd.DataFrame, limit: int, shown: Counter) -> list[int]:
    """Take up to limit pairs, always serving the class shown least so far.

    A plain random sample would be mostly "normal", simply because that class
    is the largest. A pair with two classes counts for both. `shown` is updated,
    so a second call continues where the first one stopped.
    """
    remaining = list(pairs[["class_a", "class_b"]].itertuples(name=None))
    taken = []
    while remaining and len(taken) < limit:
        available = {name for _, *classes in remaining for name in classes}
        neediest = min((name for name in CLASSES if name in available), key=lambda c: shown[c])
        choice = next(item for item in remaining if neediest in item[1:])
        remaining.remove(choice)
        taken.append(choice[0])
        shown.update(set(choice[1:]))
    return taken


def pick_preview_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Choose random example pairs for each preview distance, spread over the classes.

    Byte-identical pairs are always at distance 0 and teach nothing about the
    threshold, so they are used only to fill places that are left over.
    """
    shuffled = pairs.sample(frac=1, random_state=SEED)
    chosen = []
    for distance in PREVIEW_DISTANCES:
        candidates = shuffled[shuffled["distance"] == distance]
        shown = Counter()
        picked = take_evenly(candidates[~candidates["same_file"]], PREVIEW_PAIRS, shown)
        places_left = PREVIEW_PAIRS - len(picked)
        picked += take_evenly(candidates[candidates["same_file"]], places_left, shown)
        chosen += picked
    return pairs.loc[chosen]


def side_by_side(path_a: Path, path_b: Path) -> Image.Image:
    """Put two images next to each other on white, without stretching them."""
    size = (THUMBNAIL_PIXELS, THUMBNAIL_PIXELS)
    canvas = Image.new("RGB", (2 * THUMBNAIL_PIXELS + 6, THUMBNAIL_PIXELS), "white")
    canvas.paste(ImageOps.pad(load_image(path_a), size, color="white"), (0, 0))
    canvas.paste(ImageOps.pad(load_image(path_b), size, color="white"), (THUMBNAIL_PIXELS + 6, 0))
    return canvas


def draw_preview(chosen: pd.DataFrame, root: Path, output: Path) -> None:
    """Draw the chosen pairs, so a person can see which distance still means "same scene"."""
    blocks = []  # each block is one line of the picture: (distance, up to 5 pairs)
    for distance in PREVIEW_DISTANCES:
        pairs = list(chosen[chosen["distance"] == distance].itertuples())
        for start in range(0, max(len(pairs), 1), PREVIEW_COLUMNS):
            blocks.append((distance, pairs[start : start + PREVIEW_COLUMNS]))

    figure, grid = plt.subplots(
        len(blocks), PREVIEW_COLUMNS, figsize=(21, 2.7 * len(blocks)), squeeze=False
    )
    for axes, (distance, pairs) in zip(grid, blocks, strict=True):
        for axis in axes:
            axis.axis("off")
        if not pairs:
            axes[0].text(0, 0.5, f"distance {distance}: no pairs found", fontsize=12)
        for axis, pair in zip(axes, pairs, strict=False):
            axis.imshow(side_by_side(root / pair.path_a, root / pair.path_b))
            notes = " (mirrored)" if pair.mirrored else ""
            notes += " (identical file)" if pair.same_file else ""
            axis.set_title(
                f"distance {distance}{notes}\n{pair.class_a} | {pair.class_b}", fontsize=10
            )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=100)
    plt.close(figure)


# --- 5. Report ------------------------------------------------------------------------


def build_report(
    inventory: pd.DataFrame,
    pairs: pd.DataFrame,
    broken: list[list[str]],
    other_types: Counter,
    folders: list[list],
) -> str:
    """Write down what was measured, so later choices can be explained."""
    class_counts = inventory["class"].value_counts()
    copies = inventory.groupby("sha256").agg(files=("path", "size"), classes=("class", "nunique"))
    copies = copies[copies["files"] > 1]
    distance_counts = pairs["distance"].value_counts()
    sizes = [
        [side, inventory[side].min(), int(inventory[side].median()), inventory[side].max()]
        for side in ("width", "height")
    ]
    sections = [
        "# Inventory summary",
        "Written by `python -m skyrescue.data.inspect`. Do not edit by hand.",
        "## Images per class",
        "Readable images, before duplicates are removed.",
        markdown_table(
            ["class", "images"],
            [[name, class_counts.get(name, 0)] for name in CLASSES]
            + [["**total**", len(inventory)]],
        ),
        "## Folders",
        markdown_table(["folder", "image files", "class"], folders),
        "## Broken files",
        f"{len(broken)} skipped.",
        markdown_table(["path", "class", "error"], broken),
        "## Other files",
        "Not images by extension, so not read.",
        markdown_table(["extension", "files"], [list(item) for item in other_types.items()]),
        "## Image size in pixels",
        markdown_table(["side", "smallest", "median", "largest"], sizes),
        "## Exact duplicates",
        f"- Sets of identical files: {len(copies)}\n"
        f"- Extra copies in those sets: {(copies['files'] - 1).sum()}\n"
        f"- Sets that appear in more than one class: {(copies['classes'] > 1).sum()}",
        "## Pairs at each distance",
        "Perceptual hash distance, the smaller of normal and mirrored. "
        "Distance 0 includes the exact duplicates.",
        markdown_table(
            ["distance", "pairs"],
            [[d, distance_counts.get(d, 0)] for d in range(MAX_DISTANCE + 1)],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def inspect(root: Path) -> None:
    """Run all steps and save the results."""
    raw_dir = root / RAW_DIR
    images, other_types = list_files(raw_dir)
    print("Folders with images:")
    folder_classes = map_folders(images, raw_dir)

    print(f"Reading {len(images)} image files...")
    inventory, broken = build_inventory(images, folder_classes, root)
    print("Comparing all pairs...")
    pairs = find_pairs(inventory)
    write_table(inventory, root / INVENTORY_CSV)
    write_table(pairs, root / PAIRS_CSV)

    print("Drawing the preview...")
    draw_preview(pick_preview_pairs(pairs), root, root / PREVIEW_PNG)

    files_per_folder = Counter(path.parent for path in images)
    folders = [
        [folder.relative_to(raw_dir).as_posix(), files_per_folder[folder], class_name]
        for folder, class_name in folder_classes.items()
    ]
    report = build_report(inventory, pairs, broken, other_types, folders)
    write_text(report, root / INVENTORY_REPORT)
    print(
        f"Done: {len(inventory)} readable images, {len(broken)} broken, {len(pairs)} close pairs."
    )
    print(f"Report: {root / INVENTORY_REPORT}")
    print(f"Look at {root / PREVIEW_PNG} to choose the threshold for the split command.")


def main(argv: list[str] | None = None) -> int:
    args = make_parser("List, check and compare the raw images.").parse_args(argv)
    return run_command(lambda: inspect(args.root))


if __name__ == "__main__":
    sys.exit(main())
