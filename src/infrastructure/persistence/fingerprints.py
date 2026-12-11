import hashlib
import json
from pathlib import Path
from typing import Any

from src.domain.models.field import DetectedField


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_template(template_path: Path) -> str:
    return hashlib.sha256(template_path.read_bytes()).hexdigest()


def fingerprint_fields(fields: list[DetectedField]) -> str:
    rows = []
    for field in fields:
        location = field.location
        rows.append(
            [
                field.field_id,
                str(field.kind),
                location.xml_part,
                location.paragraph_index,
                location.start_offset,
                location.end_offset,
                location.expected_text,
            ]
        )
    return sha256_text(json.dumps(rows, ensure_ascii=False))


def describe_value_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") or text.startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return "string"
            return "string with " + describe_value_type(parsed)
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "null" if value is None else "unsupported"


def fingerprint_schema(data: dict[str, Any]) -> str:
    rows = [[key, describe_value_type(value)] for key, value in data.items()]
    return sha256_text(json.dumps(rows, ensure_ascii=False))


def fingerprint_data(data: dict[str, Any]) -> str:
    return sha256_text(json.dumps(data, ensure_ascii=False, sort_keys=True))
