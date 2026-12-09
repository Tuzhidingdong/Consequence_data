from __future__ import annotations

from pathlib import Path

from consequence_data import io_utils


def test_atomic_write_text_retries_permission_error_and_completes(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "nested" / "run_manifest.json"
    real_replace = io_utils.os.replace
    attempts = 0
    delays: list[float] = []

    def flaky_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise PermissionError(5, "simulated Windows sharing violation")
        return real_replace(source, destination)

    monkeypatch.setattr(io_utils.os, "replace", flaky_replace)
    monkeypatch.setattr(io_utils.time, "sleep", delays.append)

    io_utils.atomic_write_text(target, '{"ok": true}\n')

    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert attempts == 3
    assert delays == [0.02, 0.04]
    assert not list(target.parent.glob(".*.tmp"))


def test_atomic_write_bytes_retries_winerror_32(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "payload.bin"
    real_replace = io_utils.os.replace
    attempts = 0

    def flaky_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            error = OSError("sharing violation")
            error.winerror = 32
            raise error
        return real_replace(source, destination)

    monkeypatch.setattr(io_utils.os, "replace", flaky_replace)
    monkeypatch.setattr(io_utils.time, "sleep", lambda _delay: None)

    io_utils.atomic_write_bytes(target, b"evidence")

    assert attempts == 2
    assert target.read_bytes() == b"evidence"
