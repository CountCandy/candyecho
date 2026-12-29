"""Saving files, including Windows' habit of locking them for a moment."""
import os

import pytest

from longecho import files


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(files, "_WAIT_SECONDS", 0)


def test_writes_text_and_bytes_and_leaves_nothing_behind(tmp_path):
    path = tmp_path / "new" / "a.json"
    files.write_atomic(path, "é\n")
    assert files.read_text(path) == "é\n"
    files.write_atomic(path, b"RIFF")
    assert path.read_bytes() == b"RIFF"
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]


def test_waits_out_a_short_lock(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    real, refusals = os.replace, iter([True, True, False])

    def locked_for_a_moment(source, target):
        if next(refusals):
            raise PermissionError("[WinError 5] Access is denied")
        real(source, target)

    monkeypatch.setattr(os, "replace", locked_for_a_moment)
    files.write_atomic(path, "saved")
    assert path.read_text() == "saved"


def test_a_lasting_lock_is_reported(tmp_path, monkeypatch):
    def locked(source, target):
        raise PermissionError("denied")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError):
        files.write_atomic(tmp_path / "a.json", "x")
