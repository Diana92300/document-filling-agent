import json
from typing import Any

from src.domain.models.catalog import DataCatalogEntry
from src.infrastructure.ai.tools import get_value_type

MAX_ITEM_KEYS = 20
MAX_PREVIEW_CHARACTERS = 200


def mask_value(value: str) -> str:
    masked = []
    for character in value[:80]:
        if character.isdigit():
            masked.append("9")
        elif character.isalpha() and character.isupper():
            masked.append("A")
        elif character.isalpha():
            masked.append("a")
        else:
            masked.append(character)
    return "".join(masked)


def get_list(value: Any) -> list | None:
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, list) else None


def build_catalog(data: dict[str, Any], expose_values: bool) -> list[DataCatalogEntry]:

    entries = []
    id_width = max(2, len(str(len(data))))
    for position, (key, value) in enumerate(data.items(), start=1):
        value_type = get_value_type(value)
        preview = ""
        shape = ""
        if expose_values and value is not None:
            preview = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            if len(preview) > MAX_PREVIEW_CHARACTERS:
                preview = preview[:MAX_PREVIEW_CHARACTERS] + "..."
        elif value_type in ("string", "number"):
            shape = mask_value(str(value))

        items = get_list(value)
        item_keys: list[str] = []
        for item in items or []:
            if isinstance(item, dict):
                item_keys.extend(str(name) for name in item if str(name) not in item_keys)
        entries.append(
            DataCatalogEntry(
                key=key,
                key_id=f"k{position:0{id_width}d}",
                value_type=value_type,
                shape=shape,
                value_preview=preview,
                item_count=len(items) if items is not None else None,
                item_keys=tuple(item_keys[:MAX_ITEM_KEYS]),
            )
        )
    return entries
