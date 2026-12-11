import json
from datetime import datetime
from typing import Any

from src.domain.exceptions import MappingValidationError, TransformationError
from src.domain.models.field import DetectedField, PlaceholderKind
from src.domain.models.mapping import FieldMapping, TransformationKind


def is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def get_list_item(mapping: FieldMapping, value: Any) -> Any:
    name = mapping.transformation.name
    if mapping.part_index is None or mapping.part_index < 0:
        raise TransformationError(f"{name} needs a part_index of 0 or more")

    items = value
    if isinstance(value, str):
        try:
            items = json.loads(value)
        except json.JSONDecodeError as error:
            raise TransformationError(f"{name} value is not valid JSON") from error

    if not isinstance(items, list):
        raise TransformationError(f"{name} needs a list")
    if mapping.part_index >= len(items):
        raise TransformationError(
            f"{name} part_index {mapping.part_index} is out of range ({len(items)} items)"
        )
    return items[mapping.part_index]


def get_list_value(mapping: FieldMapping, value: Any) -> str:
    item = get_list_item(mapping, value)
    if not is_scalar(item):
        raise TransformationError("LIST_ITEM item must be text or a number")
    return str(item)


def get_record_value(mapping: FieldMapping, value: Any) -> str:
    if mapping.record_key is None or mapping.record_key == "":
        raise TransformationError("RECORD_VALUE needs a non-empty record_key")

    record = get_list_item(mapping, value)
    if not isinstance(record, dict):
        raise TransformationError("RECORD_VALUE item must be a JSON object")
    if mapping.record_key not in record:
        raise TransformationError(f"RECORD_VALUE record has no key {mapping.record_key!r}")

    record_value = record[mapping.record_key]
    if record_value is None:
        raise TransformationError(f"RECORD_VALUE value for {mapping.record_key!r} is null")
    if not is_scalar(record_value):
        raise TransformationError("RECORD_VALUE value must be text or a number")
    return str(record_value)


def match_option(mapping: FieldMapping, value: Any) -> bool:
    if mapping.expected_option is None or mapping.expected_option == "":
        raise TransformationError("MATCH_OPTION needs a non-empty expected_option")
    if not isinstance(value, str):
        raise TransformationError("MATCH_OPTION needs a string JSON value")
    return value == mapping.expected_option


def extract_between(mapping: FieldMapping, value: Any) -> str:
    start_marker = mapping.start_marker
    end_marker = mapping.end_marker
    if start_marker is None or start_marker == "":
        raise TransformationError("EXTRACT_BETWEEN needs a non-empty start_marker")
    if end_marker is None or end_marker == "":
        raise TransformationError("EXTRACT_BETWEEN needs a non-empty end_marker")
    if not isinstance(value, str):
        raise TransformationError("EXTRACT_BETWEEN needs a string JSON value")

    start_count = value.count(start_marker)
    if start_count != 1:
        raise TransformationError(
            f"start_marker {start_marker!r} must appear exactly once (found {start_count})"
        )

    text_after_start = value[value.index(start_marker) + len(start_marker) :]
    end_count = text_after_start.count(end_marker)
    if end_count != 1:
        raise TransformationError(
            f"end_marker {end_marker!r} must appear exactly once after start_marker "
            f"(found {end_count})"
        )

    extracted = text_after_start[: text_after_start.index(end_marker)]
    if extracted == "":
        raise TransformationError("EXTRACT_BETWEEN found no text between the markers")
    return extracted


def split_text(mapping: FieldMapping, value: Any) -> str:
    if mapping.separator is None or mapping.separator == "":
        raise TransformationError("SPLIT_TEXT needs a non-empty separator")
    if mapping.part_index is None or mapping.part_index < 0:
        raise TransformationError("SPLIT_TEXT needs a part_index of 0 or more")

    text = str(value)
    if mapping.separator not in text:
        raise TransformationError(f"SPLIT_TEXT separator {mapping.separator!r} is not in the value")

    parts = text.split(mapping.separator)
    if mapping.part_index >= len(parts):
        raise TransformationError(
            f"SPLIT_TEXT part_index {mapping.part_index} is out of range ({len(parts)} parts)"
        )
    return parts[mapping.part_index]


def extract_date_part(mapping: FieldMapping, value: Any) -> str:
    try:
        date = datetime.fromisoformat(str(value))
    except ValueError as error:
        raise TransformationError("Invalid date") from error

    if mapping.transformation == TransformationKind.EXTRACT_DAY:
        return f"{date.day:02d}"
    if mapping.transformation == TransformationKind.EXTRACT_MONTH:
        return f"{date.month:02d}"
    return f"{date.year:04d}"


def resolve_value(mapping: FieldMapping, data: dict[str, Any]) -> str | bool:
    if mapping.transformation == TransformationKind.CLEAR:
        return ""

    value = data.get(mapping.source_key)
    if value is None:
        raise MappingValidationError(f"Missing or null value: {mapping.source_key}")

    match mapping.transformation:
        case TransformationKind.LIST_ITEM:
            return get_list_value(mapping, value)
        case TransformationKind.RECORD_VALUE:
            return get_record_value(mapping, value)

    if not is_scalar(value):
        raise MappingValidationError("Unsupported value type")

    match mapping.transformation:
        case TransformationKind.IDENTITY:
            return str(value)
        case TransformationKind.MATCH_OPTION:
            return match_option(mapping, value)
        case TransformationKind.EXTRACT_BETWEEN:
            return extract_between(mapping, value)
        case TransformationKind.SPLIT_TEXT:
            return split_text(mapping, value)
        case (
            TransformationKind.EXTRACT_DAY
            | TransformationKind.EXTRACT_MONTH
            | TransformationKind.EXTRACT_YEAR
        ):
            return extract_date_part(mapping, value)
        case _:
            raise TransformationError(f"Unsupported transformation: {mapping.transformation}")


def build_replacements(
    fields: list[DetectedField],
    mappings: list[FieldMapping],
    data: dict[str, Any],
) -> list[tuple[DetectedField, str | bool]]:
    fields_by_id = {}
    used_ids = set()
    replacements = []

    for field in fields:
        fields_by_id[field.field_id] = field

    for mapping in mappings:
        field = fields_by_id.get(mapping.field_id)

        if field is None:
            raise MappingValidationError("Unknown field ID")

        if mapping.field_id in used_ids:
            raise MappingValidationError("Duplicate field mapping")

        value = resolve_value(mapping, data)

        if field.kind == PlaceholderKind.CHECKBOX and not isinstance(value, bool):
            raise MappingValidationError(f"Checkbox {field.field_id} needs MATCH_OPTION")
        if field.kind != PlaceholderKind.CHECKBOX and isinstance(value, bool):
            raise MappingValidationError(f"MATCH_OPTION is only for checkboxes: {field.field_id}")

        replacements.append((field, value))
        used_ids.add(mapping.field_id)

    return replacements
