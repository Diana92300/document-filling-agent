import re

from src.domain.exceptions import DocumentParsingError
from src.domain.models.document import DocumentParagraph, ParsedDocument
from src.domain.models.field import DetectedField
from src.domain.models.section import DocumentSection

BODY_PART = "word/document.xml"

FORM_LABEL_PATTERN = re.compile(r"^(anexa\s+(la\s+)?)?formular(ul)?\s*(nr\.?)?\s*\d", re.IGNORECASE)


def get_table_paragraph_indexes(document: ParsedDocument) -> set[int]:
    return {
        paragraph.paragraph_index
        for table in document.tables
        if table.xml_part == BODY_PART
        for row in table.rows
        for cell in row.cells
        for paragraph in cell.paragraphs
    }


def segment_document(
    document: ParsedDocument, fields: list[DetectedField]
) -> list[DocumentSection]:
    body_paragraphs = [p for p in document.paragraphs if p.xml_part == BODY_PART]
    if len(body_paragraphs) == 0:
        raise DocumentParsingError("The document has no body paragraphs")

    table_indexes = get_table_paragraph_indexes(document)
    starts = [
        (paragraph.paragraph_index, paragraph.text.strip())
        for paragraph in body_paragraphs
        if paragraph.paragraph_index not in table_indexes
        and FORM_LABEL_PATTERN.match(paragraph.text.strip())
    ]
    if len(starts) == 0 or starts[0][0] > 0:
        starts.insert(0, (0, "Document start"))

    ranges = []
    for position, (start, title) in enumerate(starts):
        if position + 1 < len(starts):
            end = starts[position + 1][0] - 1
        else:
            end = body_paragraphs[-1].paragraph_index
        ranges.append((BODY_PART, start, end, title))

    other_parts = []
    for paragraph in document.paragraphs:
        if paragraph.xml_part != BODY_PART and paragraph.xml_part not in other_parts:
            other_parts.append(paragraph.xml_part)
    for part in other_parts:
        last_index = max(p.paragraph_index for p in document.paragraphs if p.xml_part == part)
        ranges.append((part, 0, last_index, part))

    field_ids_by_range: list[list[str]] = [[] for _ in ranges]
    for field in fields:
        location = field.location
        matches = [
            position
            for position, (part, start, end, _title) in enumerate(ranges)
            if location.xml_part == part and start <= location.paragraph_index <= end
        ]
        if len(matches) != 1:
            raise DocumentParsingError(f"{field.field_id} belongs to {len(matches)} sections")
        field_ids_by_range[matches[0]].append(field.field_id)

    return [
        DocumentSection(
            section_id=f"s{position + 1:03d}",
            title=title,
            xml_part=part,
            start_paragraph=start,
            end_paragraph=end,
            field_ids=tuple(field_ids_by_range[position]),
        )
        for position, (part, start, end, title) in enumerate(ranges)
    ]


def get_section_paragraphs(
    document: ParsedDocument, section: DocumentSection
) -> list[DocumentParagraph]:
    return [
        paragraph
        for paragraph in document.paragraphs
        if paragraph.xml_part == section.xml_part
        and section.start_paragraph <= paragraph.paragraph_index <= section.end_paragraph
    ]
