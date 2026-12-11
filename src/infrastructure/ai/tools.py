import json
import unicodedata
from typing import Any


def get_value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if not isinstance(value, str):
        return "unsupported"

    text = value.strip()
    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return "string"
        if isinstance(parsed, list):
            return "string with JSON array"
        if isinstance(parsed, dict):
            return "string with JSON object"
    return "string"


def simplify_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    letters = []
    for character in decomposed:
        if not unicodedata.combining(character):
            letters.append(character)
    return "".join(letters).casefold()
