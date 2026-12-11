import json
from pathlib import Path
from typing import Any

from src.domain.exceptions import InputDataError


def load_json(file_path: Path) -> dict[str, Any]:
    try:
        with open(file_path, encoding="utf-8") as file:
            data = json.load(file)

    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InputDataError(f"Could not load JSON: {error}") from error

    if not isinstance(data, dict):
        raise InputDataError("JSON root must be an object")

    return data
