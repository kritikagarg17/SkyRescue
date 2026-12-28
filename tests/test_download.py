import urllib.error
import urllib.request
import zipfile

import pytest

from skyrescue.data.common import RAW_DIR, DataError, file_hash
from skyrescue.data.download import download, safe_unzip


def make_zip(path, names):
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, "content")
    return path


def test_download_unzips_then_skips(tmp_path, monkeypatch):
    source = make_zip(tmp_path / "source.zip", ["AIDER/fire/a.txt"])
    md5 = file_hash(source, "md5")
    download(tmp_path, source.as_uri(), md5)
    assert (tmp_path / RAW_DIR / "AIDER/fire/a.txt").read_text() == "content"

    def no_network(*args, **kwargs):
        raise AssertionError("a valid file must not be downloaded again")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    download(tmp_path, source.as_uri(), md5)


def test_wrong_md5_is_refused_and_deleted(tmp_path):
    source = make_zip(tmp_path / "source.zip", ["a.txt"])
    with pytest.raises(DataError, match="Wrong MD5"):
        download(tmp_path, source.as_uri(), "0" * 32)
    assert list((tmp_path / RAW_DIR).parent.iterdir()) == []


def test_offline_gives_clear_error(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise urllib.error.URLError("no connection")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(DataError, match="internet connection"):
        download(tmp_path)


@pytest.mark.parametrize(
    "name", ["../evil.txt", "ok/../../evil.txt", "/evil.txt", "..\\evil.txt", "C:\\evil.txt"]
)
def test_unsafe_zip_path_is_blocked(tmp_path, name):
    archive = make_zip(tmp_path / "bad.zip", ["good.txt", name])
    with pytest.raises(DataError, match="Unsafe path"):
        safe_unzip(archive, tmp_path / "inside" / "out")
    assert not (tmp_path / "inside").exists()
    assert not list(tmp_path.rglob("evil.txt"))
