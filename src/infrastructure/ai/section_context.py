from src.domain.models.document import DocumentParagraph, DocumentTable, ParsedDocument
from src.domain.models.field import DetectedField
from src.domain.models.section import DocumentSection
from src.infrastructure.documents.segmenter import get_section_paragraphs


def mark_fields(
    paragraph: DocumentParagraph,
    paragraph_fields: list[DetectedField],
    marker_labels: dict[str, str],
) -> str:
    text = paragraph.text
    for field in sorted(
        paragraph_fields, key=lambda item: item.location.start_offset, reverse=True
    ):
        marker = marker_labels.get(field.field_id, field.field_id)
        text = (
            text[: field.location.start_offset]
            + f" [[{marker}]] "
            + text[field.location.end_offset :]
        )
    return " ".join(text.split())


def render_table(
    table: DocumentTable,
    fields_by_paragraph: dict[int, list[DetectedField]],
    marker_labels: dict[str, str],
) -> list[str]:
    first_paragraph = table.rows[0].cells[0].paragraphs[0].paragraph_index
    lines = [f"table {table.table_id} (starts at p{first_paragraph}):"]
    for row in table.rows:
        cell_texts = []
        for cell in row.cells:
            parts = [
                mark_fields(
                    paragraph, fields_by_paragraph.get(paragraph.paragraph_index, []), marker_labels
                )
                for paragraph in cell.paragraphs
            ]
            cell_texts.append(" / ".join(part for part in parts if part != ""))
        row_name = "header" if row.row_index == 0 else f"row {row.row_index}"
        lines.append(f"  {row_name}: " + " | ".join(cell_texts))
    return lines


def build_section_text(
    document: ParsedDocument,
    section: DocumentSection,
    fields: list[DetectedField],
    marker_labels: dict[str, str],
) -> str:

    fields_by_paragraph: dict[int, list[DetectedField]] = {}
    for field in fields:
        if field.field_id in section.field_ids:
            fields_by_paragraph.setdefault(field.location.paragraph_index, []).append(field)

    table_by_first_paragraph: dict[int, DocumentTable] = {}
    table_paragraphs: set[int] = set()
    for table in document.tables:
        indexes = [
            p.paragraph_index for row in table.rows for cell in row.cells for p in cell.paragraphs
        ]
        if table.xml_part == section.xml_part and indexes:
            if section.start_paragraph <= min(indexes) <= section.end_paragraph:
                table_by_first_paragraph[min(indexes)] = table
                table_paragraphs.update(indexes)

    lines = [f"Section {section.section_id}: {section.title}"]
    for paragraph in get_section_paragraphs(document, section):
        index = paragraph.paragraph_index
        if index in table_by_first_paragraph:
            lines.extend(
                render_table(table_by_first_paragraph[index], fields_by_paragraph, marker_labels)
            )
        if index in table_paragraphs:
            continue
        text = mark_fields(paragraph, fields_by_paragraph.get(index, []), marker_labels)
        if text != "":
            lines.append(f"p{index}: {text}")
    return "\n".join(lines)
