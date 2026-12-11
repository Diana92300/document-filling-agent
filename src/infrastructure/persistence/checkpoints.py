import fcntl
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

CHECKPOINT_DIR = Path(__file__).resolve().parents[3] / ".checkpoints"


def get_checkpoint_dir(key: str) -> Path:
    return CHECKPOINT_DIR / key


def get_lock_path(key: str) -> Path:
    return CHECKPOINT_DIR / f"{key}.lock"


def save_progress(directory: Path, key: str, value) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False)
    Path(file.name).replace(directory / f"{key}.json")


@contextmanager
def lock_checkpoints(key: str) -> Iterator[TextIO]:

    lock_path = get_lock_path(key)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        lock_file = open(lock_path, "a")
        fcntl.flock(lock_file, fcntl.LOCK_SH)
        if lock_path.exists() and os.stat(lock_path).st_ino == os.fstat(lock_file.fileno()).st_ino:
            break
        lock_file.close()
    try:
        yield lock_file
    finally:
        lock_file.close()


def remove_checkpoints(lock_file: TextIO, key: str) -> bool:
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    shutil.rmtree(get_checkpoint_dir(key), ignore_errors=True)
    get_lock_path(key).unlink()
    return True
