import re

from src.domain.models.document import DocumentParagraph, ParsedDocument
from src.domain.models.field import DetectedField, LogicalField, LogicalFieldKind, PlaceholderKind

BLANK_KINDS = (PlaceholderKind.UNDERSCORE, PlaceholderKind.DOTTED)
BLANK_CHARACTERS = "_.…"
LABEL_PATTERN = re.compile(r"\([^()]*\)")
DATE_SEPARATOR_PATTERN = re.compile(r"^\s?[/.\-]\s?$")
DAY_WORDS = ("ziua", "zi", "day")
MONTH_WORDS = ("luna", "month")
YEAR_WORDS = ("anul", "an", "year")
MAX_CONTINUATION_GAP = 2
MAX_CHECKBOX_DISTANCE = 4
MAX_OPTION_CHARACTERS = 150


def paragraphs_by_location(document: ParsedDocument) -> dict[tuple[str, int], DocumentParagraph]:
    paragraphs = {}
    for paragraph in document.paragraphs:
        paragraphs[(paragraph.xml_part, paragraph.paragraph_index)] = paragraph
    return paragraphs


def is_label_line(text: str) -> bool:
    if LABEL_PATTERN.search(text) is None:
        return False
    return LABEL_PATTERN.sub("", text).strip() == ""


def next_text_paragraph(
    paragraphs: dict[tuple[str, int], DocumentParagraph], xml_part: str, index: int
) -> DocumentParagraph | None:
    index += 1
    while (xml_part, index) in paragraphs:
        paragraph = paragraphs[(xml_part, index)]
        if paragraph.text.strip() != "":
            return paragraph
        index += 1
    return None


def previous_text(
    paragraphs: dict[tuple[str, int], DocumentParagraph], xml_part: str, index: int
) -> str:
    index -= 1
    while (xml_part, index) in paragraphs:
        text = paragraphs[(xml_part, index)].text.strip()
        if text != "":
            return text
        index -= 1
    return ""


def last_word(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    if len(words) == 0:
        return ""
    return words[-1]


def group_fields_by_paragraph(
    fields: list[DetectedField],
) -> dict[tuple[str, int], list[DetectedField]]:
    by_paragraph: dict[tuple[str, int], list[DetectedField]] = {}
    for field in fields:
        location = (field.location.xml_part, field.location.paragraph_index)
        if location not in by_paragraph:
            by_paragraph[location] = []
        by_paragraph[location].append(field)
    for paragraph_fields in by_paragraph.values():
        paragraph_fields.sort(key=lambda field: field.location.start_offset)
    return by_paragraph


def find_date_groups(
    paragraph_text: str, blanks: list[DetectedField]
) -> list[tuple[list[DetectedField], list[str]]]:
    groups = []
    position = 0
    while position + 2 < len(blanks):
        three = blanks[position : position + 3]
        gap_1 = paragraph_text[three[0].location.end_offset : three[1].location.start_offset]
        gap_2 = paragraph_text[three[1].location.end_offset : three[2].location.start_offset]

        parts: list[str] = []
        if DATE_SEPARATOR_PATTERN.match(gap_1) and DATE_SEPARATOR_PATTERN.match(gap_2):
            parts = ["day", "month", "year"]
        else:
            text_before = paragraph_text[: three[0].location.start_offset]
            words = [last_word(text_before), last_word(gap_1), last_word(gap_2)]
            for word in words:
                if word in DAY_WORDS:
                    parts.append("day")
                elif word in MONTH_WORDS:
                    parts.append("month")
                elif word in YEAR_WORDS:
                    parts.append("year")
            if sorted(parts) != ["day", "month", "year"]:
                parts = []

        if len(parts) == 3:
            groups.append((three, parts))
            position += 3
        else:
            position += 1
    return groups


def find_inline_label(paragraph_text: str, field: DetectedField) -> str:
    match = re.match(r"\s*(\([^()]*\))", paragraph_text[field.location.end_offset :])
    if match is None:
        return ""
    return match.group(1)


def is_paragraph_end(paragraph_text: str, field: DetectedField) -> bool:
    return paragraph_text[field.location.end_offset :].strip() == ""


def is_paragraph_start(paragraph_text: str, field: DetectedField) -> bool:
    return paragraph_text[: field.location.start_offset].strip() == ""


def continues_sentence(paragraph_text: str, field: DetectedField) -> bool:
    text_after = LABEL_PATTERN.sub("", paragraph_text[field.location.end_offset :])
    return any(character.isalpha() for character in text_after)


def find_layout_reason(
    field: DetectedField,
    paragraph_text: str,
    paragraphs: dict[tuple[str, int], DocumentParagraph],
) -> str:

    location = field.location
    if not field.context.startswith("reason=empty paragraph;") and not field.context.startswith(
        "reason=consecutive spaces;"
    ):
        return ""

    if field.context.startswith("reason=empty paragraph;"):
        if previous_text(paragraphs, location.xml_part, location.paragraph_index).endswith(":"):
            return ""
        return "empty spacing paragraph"

    text_before = paragraph_text[: location.start_offset]
    text_after = paragraph_text[location.end_offset :]
    if text_after.strip() == "":
        return "spaces at the end of the line"
    if is_label_line(paragraph_text):
        return "spaces between notes in brackets"
    if text_before.endswith("\t") or text_after.startswith("\t"):
        return "spaces next to tabs (column alignment)"
    if text_before.rstrip()[-1:] in BLANK_CHARACTERS or text_after.lstrip()[:1] in BLANK_CHARACTERS:
        return "spaces next to another blank"
    if text_before.rstrip().endswith(")") or text_after.lstrip().startswith("("):
        return "spaces next to a note in brackets"
    return ""


def prepare_logical_fields(
    document: ParsedDocument, fields: list[DetectedField]
) -> list[LogicalField]:
    paragraphs = paragraphs_by_location(document)
    by_paragraph = group_fields_by_paragraph(fields)
    fields_by_id = {field.field_id: field for field in fields}

    labels: dict[str, str] = {}
    date_groups: list[tuple[list[DetectedField], list[str]]] = []
    continuations: list[tuple[list[DetectedField], str]] = []
    grouped_ids: set[str] = set()

    for (xml_part, index), paragraph_fields in by_paragraph.items():
        text = paragraphs[(xml_part, index)].text
        blanks = [field for field in paragraph_fields if field.kind in BLANK_KINDS]

        for field in blanks:
            inline_label = find_inline_label(text, field)
            if inline_label != "":
                labels[field.field_id] = inline_label
        below = next_text_paragraph(paragraphs, xml_part, index)
        if below is not None and is_label_line(below.text):
            notes = LABEL_PATTERN.findall(below.text)
            unlabelled = [field for field in blanks if field.field_id not in labels]
            if len(notes) == len(unlabelled):
                for field, note in zip(unlabelled, notes, strict=True):
                    labels[field.field_id] = note
            else:
                for field in unlabelled:
                    labels[field.field_id] = "notes on the next line: " + " ".join(notes)

        for group, parts in find_date_groups(text, blanks):
            date_groups.append((group, parts))
            for field in group:
                grouped_ids.add(field.field_id)

    for (xml_part, index), paragraph_fields in by_paragraph.items():
        text = paragraphs[(xml_part, index)].text
        blanks = [
            field
            for field in paragraph_fields
            if field.kind in BLANK_KINDS and field.field_id not in grouped_ids
        ]

        position = 0
        while position + 1 < len(blanks):
            first, second = blanks[position], blanks[position + 1]
            gap = text[first.location.end_offset : second.location.start_offset]
            if 0 < len(gap) <= MAX_CONTINUATION_GAP and gap.strip(" ") == "":
                continuations.append(([first, second], "one blank written as two on one line"))
                grouped_ids.update((first.field_id, second.field_id))
                position += 2
            else:
                position += 1

        if len(blanks) == 0:
            continue
        last_blank = blanks[-1]
        if last_blank.field_id in grouped_ids or not is_paragraph_end(text, last_blank):
            continue
        text_before = text[: last_blank.location.start_offset]
        if not any(character.isalpha() for character in text_before):
            continue  # a line with only a blank: a list entry, not a continued sentence
        below = next_text_paragraph(paragraphs, xml_part, index)
        while below is not None and is_label_line(below.text):
            below = next_text_paragraph(paragraphs, xml_part, below.paragraph_index)
        if below is None:
            continue
        below_fields = by_paragraph.get((xml_part, below.paragraph_index), [])
        if len(below_fields) == 0:
            continue
        first_below = below_fields[0]
        if (
            first_below.kind in BLANK_KINDS
            and first_below.field_id not in grouped_ids
            and is_paragraph_start(below.text, first_below)
            and continues_sentence(below.text, first_below)
        ):
            continuations.append(([last_blank, first_below], "blank continues on the next line"))
            grouped_ids.update((last_blank.field_id, first_below.field_id))

    option_texts: dict[str, str] = {}
    option_groups: dict[str, str] = {}
    previous_box: DetectedField | None = None
    ordered_fields = sorted(
        fields,
        key=lambda field: (
            field.location.xml_part,
            field.location.paragraph_index,
            field.location.start_offset,
        ),
    )
    for field in ordered_fields:
        if field.kind == PlaceholderKind.RESERVED_SPACE:
            continue
        if field.kind != PlaceholderKind.CHECKBOX:
            previous_box = None
            continue
        text = paragraphs[(field.location.xml_part, field.location.paragraph_index)].text
        option_text = " ".join(text[field.location.end_offset :].split())
        option_texts[field.field_id] = option_text[:MAX_OPTION_CHARACTERS]
        group_id = field.field_id
        if (
            previous_box is not None
            and previous_box.location.xml_part == field.location.xml_part
            and field.location.paragraph_index - previous_box.location.paragraph_index
            <= MAX_CHECKBOX_DISTANCE
        ):
            group_id = option_groups[previous_box.field_id]
        option_groups[field.field_id] = group_id
        previous_box = field

    logical_fields: list[LogicalField] = []
    for group, parts in date_groups:
        logical_fields.append(
            LogicalField(
                logical_id=group[0].field_id,
                kind=LogicalFieldKind.DATE,
                field_ids=tuple(field.field_id for field in group),
                date_parts=tuple(parts),
                label=labels.get(group[0].field_id, ""),
                reason="day, month and year blanks of one date",
            )
        )
    for group, reason in continuations:
        group_label = ""
        for field in group:
            group_label = group_label or labels.get(field.field_id, "")
        logical_fields.append(
            LogicalField(
                logical_id=group[0].field_id,
                kind=LogicalFieldKind.CONTINUED,
                field_ids=tuple(field.field_id for field in group),
                label=group_label,
                reason=reason,
            )
        )
    for field in fields:
        if field.field_id in grouped_ids:
            continue
        text = paragraphs[(field.location.xml_part, field.location.paragraph_index)].text
        layout_reason = ""
        if field.kind == PlaceholderKind.RESERVED_SPACE:
            layout_reason = find_layout_reason(field, text, paragraphs)
        logical_fields.append(
            LogicalField(
                logical_id=field.field_id,
                kind=LogicalFieldKind.SINGLE,
                field_ids=(field.field_id,),
                label=labels.get(field.field_id, ""),
                option_text=option_texts.get(field.field_id, ""),
                option_group=option_groups.get(field.field_id, ""),
                layout_only=layout_reason != "",
                reason=layout_reason,
            )
        )

    detection_order = {field.field_id: position for position, field in enumerate(fields)}
    logical_fields.sort(key=lambda logical_field: detection_order[logical_field.logical_id])
    check_every_field_once(logical_fields, fields_by_id)
    return logical_fields


def check_every_field_once(
    logical_fields: list[LogicalField], fields_by_id: dict[str, DetectedField]
) -> None:
    seen: list[str] = []
    for logical_field in logical_fields:
        seen.extend(logical_field.field_ids)
    if sorted(seen) != sorted(fields_by_id):
        raise ValueError("every detected field must belong to exactly one logical field")
