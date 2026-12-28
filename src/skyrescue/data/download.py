"""Download AIDER, check that it arrived intact, and unzip it safely.

Run with: python -m skyrescue.data.download
"""

import http.client
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from skyrescue.data.common import RAW_DIR, DataError, file_hash, make_parser, run_command

URL = "https://zenodo.org/records/3888300/files/AIDER.zip?download=1"
MD5 = "1ad4eb02ed156e8dfa19986ff382e58b"
CHUNK_BYTES = 1024 * 1024


def fetch(url: str, target: Path) -> None:
    """Download url to target in pieces, printing progress."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as file:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(CHUNK_BYTES):
                file.write(chunk)
                done += len(chunk)
                percent = f" ({done / total:.0%})" if total else ""
                print(f"\rDownloaded {done / 1e6:.1f} MB{percent}", end="", flush=True)
        print()
    except (OSError, http.client.HTTPException) as error:
        raise DataError(
            f"Download failed: {error}. Check your internet connection and disk space, "
            "then run the command again."
        ) from error


def download_checked(url: str, md5: str, zip_path: Path) -> None:
    """Download to a .part file and rename it only if the MD5 is right.

    This way a file with the final name is always a complete, correct download.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = zip_path.with_name(zip_path.name + ".part")
    try:
        fetch(url, part_path)
        actual = file_hash(part_path, "md5")
        if actual != md5:
            raise DataError(
                f"Wrong MD5: expected {md5}, got {actual}. The download is damaged or the file "
                "changed on the server. It was deleted; run the command again."
            )
        part_path.replace(zip_path)
    finally:
        part_path.unlink(missing_ok=True)


def check_member_name(name: str) -> None:
    """Refuse a zip entry that could be written outside the target folder ("zip slip").

    Windows and Linux rules are both checked, because "C:\\x" or "..\\x" looks
    harmless on Linux but escapes on Windows.
    """
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if posix.is_absolute() or windows.drive or windows.root or ".." in windows.parts:
        raise DataError(f"Unsafe path in zip, nothing was unzipped: {name!r}")


def safe_unzip(zip_path: Path, target: Path) -> None:
    """Check every path first, unzip to a temporary folder, then rename it.

    An interrupted unzip leaves only the temporary folder, so a half-filled
    target can never be mistaken for the full dataset.
    """
    temporary = target.with_name(target.name + "_partial")
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                check_member_name(member.filename)
            shutil.rmtree(temporary, ignore_errors=True)
            archive.extractall(temporary)
        if target.exists():
            shutil.rmtree(target)
        temporary.rename(target)
    except (OSError, zipfile.BadZipFile) as error:
        raise DataError(
            f"Could not unzip {zip_path}: {error}. Close programs that use the data folder, "
            "check your disk space, then run the command again."
        ) from error


def download(root: Path, url: str = URL, md5: str = MD5) -> None:
    """Do only the steps that are still needed, so the command is safe to repeat."""
    target = root / RAW_DIR
    zip_path = target.parent / "AIDER.zip"

    if zip_path.exists() and file_hash(zip_path, "md5") == md5:
        print(f"{zip_path} is already downloaded and valid.")
        if target.exists():
            print(f"{target} is already unzipped. Nothing to do.")
            return
    else:
        print(f"Downloading {url}")
        download_checked(url, md5, zip_path)
        print("MD5 is correct.")

    print("Unzipping...")
    safe_unzip(zip_path, target)
    print(f"Done: {target}")


def main(argv: list[str] | None = None) -> int:
    args = make_parser("Download and unzip the AIDER dataset.").parse_args(argv)
    return run_command(lambda: download(args.root))


if __name__ == "__main__":
    sys.exit(main())
