import re

from src.domain.models.document import DocumentParagraph, DocumentTable, ParsedDocument
from src.domain.models.field import DetectedField, FieldLocation, PlaceholderKind

CHECKBOX_TEXT = "|_|"
PLACEHOLDER_PATTERN = re.compile(r"\|_\||_{2,}|[.…]{2,}")

SPACE_RUN_PATTERN = re.compile(r"[ \u00a0]{5,}")
TAB_RUN_PATTERN = re.compile(r"\t+")
UNDERLINED_BLANK_PATTERN = re.compile(r"[ \u00a0]{3,}|\t+")


def get_column_header(table: DocumentTable, column_index: int) -> str:
    if len(table.rows) == 0:
        return ""

    for header_cell in table.rows[0].cells:
        first_column = header_cell.column_index
        last_column = header_cell.column_index + header_cell.column_span - 1
        if first_column <= column_index <= last_column:
            header_text = ""
            for paragraph in header_cell.paragraphs:
                header_text += paragraph.text.strip() + " "
            return header_text.strip()

    return ""


def get_nearby_text(paragraphs: tuple[DocumentParagraph, ...], position: int, step: int) -> str:
    xml_part = paragraphs[position].xml_part
    position += step

    while 0 <= position < len(paragraphs) and paragraphs[position].xml_part == xml_part:
        text = paragraphs[position].text.strip()
        if text != "":
            return text[:80]
        position += step

    return ""


def overlaps(start: int, end: int, taken: list[tuple[int, int, str]]) -> bool:
    for taken_start, taken_end, _ in taken:
        if start < taken_end and taken_start < end:
            return True
    return False


def find_reserved_spaces(
    paragraph: DocumentParagraph, previous_is_blank: bool
) -> list[tuple[int, int, str]]:
    text = paragraph.text

    if text.strip() == "":
        if paragraph.has_tab_leader:
            reason = "empty paragraph with tab leader"
        elif paragraph.has_bottom_border:
            reason = "empty paragraph with bottom border"
        elif previous_is_blank:
            return []
        else:
            reason = "empty paragraph"
        return [(0, len(text), reason)]

    candidates: list[tuple[int, int, str]] = []

    for range_start, range_end in paragraph.underlined_ranges:
        for match in UNDERLINED_BLANK_PATTERN.finditer(text, range_start, range_end):
            candidates.append((match.start(), match.end(), "underlined whitespace"))

    if paragraph.has_tab_leader:
        for match in TAB_RUN_PATTERN.finditer(text):
            if not overlaps(match.start(), match.end(), candidates):
                candidates.append((match.start(), match.end(), "tab leader"))

    for match in SPACE_RUN_PATTERN.finditer(text):
        if text[: match.start()].strip() == "":
            continue
        if not overlaps(match.start(), match.end(), candidates):
            candidates.append((match.start(), match.end(), "consecutive spaces"))

    return candidates


def detect_fields(document: ParsedDocument) -> list[DetectedField]:
    detected_fields: list[DetectedField] = []
    field_number = 1

    for paragraph in document.paragraphs:
        for match in PLACEHOLDER_PATTERN.finditer(paragraph.text):
            matched_text = match.group()

            if matched_text == CHECKBOX_TEXT:
                kind = PlaceholderKind.CHECKBOX
            elif matched_text.startswith("_"):
                kind = PlaceholderKind.UNDERSCORE
            else:
                kind = PlaceholderKind.DOTTED

            location = FieldLocation(
                xml_part=paragraph.xml_part,
                paragraph_index=paragraph.paragraph_index,
                start_offset=match.start(),
                end_offset=match.end(),
                expected_text=matched_text,
            )

            detected_fields.append(
                DetectedField(
                    field_id=f"f{field_number:03d}",
                    kind=kind,
                    location=location,
                    context=paragraph.text,
                )
            )
            field_number += 1

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if len(cell.paragraphs) != 1 or cell.paragraphs[0].text.strip() != "":
                    continue

                empty_paragraph = cell.paragraphs[0]
                location = FieldLocation(
                    xml_part=empty_paragraph.xml_part,
                    paragraph_index=empty_paragraph.paragraph_index,
                    start_offset=0,
                    end_offset=len(empty_paragraph.text),
                    expected_text=empty_paragraph.text,
                )
                header_text = get_column_header(table, cell.column_index)
                context = (
                    f"table={table.table_id} row={row.row_index} "
                    f"column={cell.column_index} header={header_text!r}"
                )

                detected_fields.append(
                    DetectedField(
                        field_id=f"f{field_number:03d}",
                        kind=PlaceholderKind.TABLE_CELL,
                        location=location,
                        context=context,
                    )
                )
                field_number += 1

    table_paragraphs = set()
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for cell_paragraph in cell.paragraphs:
                    table_paragraphs.add((cell_paragraph.xml_part, cell_paragraph.paragraph_index))

    previous_is_blank = False
    previous_part = ""

    for position, paragraph in enumerate(document.paragraphs):
        if paragraph.xml_part != previous_part:
            previous_is_blank = False
            previous_part = paragraph.xml_part

        is_blank = paragraph.text.strip() == ""
        in_table = (paragraph.xml_part, paragraph.paragraph_index) in table_paragraphs
        if is_blank and in_table:
            previous_is_blank = False
            continue

        for start, end, reason in find_reserved_spaces(paragraph, previous_is_blank):
            location = FieldLocation(
                xml_part=paragraph.xml_part,
                paragraph_index=paragraph.paragraph_index,
                start_offset=start,
                end_offset=end,
                expected_text=paragraph.text[start:end],
            )
            context = (
                f"reason={reason}; "
                f"previous={get_nearby_text(document.paragraphs, position, -1)!r}; "
                f"text={paragraph.text[:120]!r}; "
                f"next={get_nearby_text(document.paragraphs, position, 1)!r}"
            )

            detected_fields.append(
                DetectedField(
                    field_id=f"f{field_number:03d}",
                    kind=PlaceholderKind.RESERVED_SPACE,
                    location=location,
                    context=context,
                )
            )
            field_number += 1

        previous_is_blank = is_blank

    return detected_fields
