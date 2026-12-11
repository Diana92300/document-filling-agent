import zipfile
from pathlib import Path

from lxml import etree

from src.domain.exceptions import DocumentParsingError
from src.domain.models.document import (
    DocumentCell,
    DocumentParagraph,
    DocumentRow,
    DocumentTable,
    ParsedDocument,
)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


def get_part_names(archive: zipfile.ZipFile) -> list[str]:
    parts = ["word/document.xml"]

    for prefix in ("word/header", "word/footer"):
        for name in sorted(archive.namelist()):
            if name.startswith(prefix) and name.endswith(".xml"):
                parts.append(name)

    return parts


def get_text_elements(paragraph: etree._Element) -> list[etree._Element]:
    elements = []

    for element in paragraph.iter(W + "t", W + "tab", W + "br", W + "cr"):
        parent = next(element.iterancestors(W + "p"), None)

        if parent is not paragraph:
            continue

        if next(element.iterancestors(MC + "Fallback"), None) is not None:
            continue

        if element.tag == W + "tab" and element.getparent().tag != W + "r":
            continue

        elements.append(element)

    return elements


def get_element_text(element: etree._Element) -> str:
    if element.tag == W + "t":
        return element.text or ""
    if element.tag == W + "tab":
        return "\t"
    return "\n"


def get_paragraph_text(paragraph: etree._Element) -> str:
    text_parts = []
    for element in get_text_elements(paragraph):
        text_parts.append(get_element_text(element))
    return "".join(text_parts)


def is_underlined(element: etree._Element) -> bool:
    underline = element.getparent().find(f"{W}rPr/{W}u")
    return underline is not None and underline.get(W + "val") not in (None, "none")


def get_underlined_ranges(paragraph: etree._Element) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    offset = 0

    for element in get_text_elements(paragraph):
        piece = get_element_text(element)

        if piece != "" and is_underlined(element):
            if len(ranges) > 0 and ranges[-1][1] == offset:
                ranges[-1] = (ranges[-1][0], offset + len(piece))
            else:
                ranges.append((offset, offset + len(piece)))

        offset += len(piece)

    return ranges


def has_tab_leader(properties: etree._Element) -> bool:
    for tab_stop in properties.findall(f"{W}tabs/{W}tab"):
        if tab_stop.get(W + "val") == "clear":
            continue
        if tab_stop.get(W + "leader") not in (None, "none"):
            return True
    return False


def has_bottom_border(properties: etree._Element) -> bool:
    bottom = properties.find(f"{W}pBdr/{W}bottom")
    return bottom is not None and bottom.get(W + "val") not in (None, "none", "nil")


def get_style_hints(archive: zipfile.ZipFile, parser: etree.XMLParser) -> tuple[set[str], set[str]]:
    leader_styles: set[str] = set()
    border_styles: set[str] = set()

    if "word/styles.xml" not in archive.namelist():
        return leader_styles, border_styles

    root = etree.fromstring(archive.read("word/styles.xml"), parser=parser)
    for style in root.iter(W + "style"):
        properties = style.find(W + "pPr")
        if properties is None:
            continue
        if has_tab_leader(properties):
            leader_styles.add(style.get(W + "styleId"))
        if has_bottom_border(properties):
            border_styles.add(style.get(W + "styleId"))

    return leader_styles, border_styles


def get_paragraph_hints(
    paragraph: etree._Element, leader_styles: set[str], border_styles: set[str]
) -> tuple[bool, bool]:
    properties = paragraph.find(W + "pPr")
    if properties is None:
        return False, False

    style = properties.find(W + "pStyle")
    style_id = None
    if style is not None:
        style_id = style.get(W + "val")

    tab_leader = has_tab_leader(properties) or style_id in leader_styles

    # A border set directly on the paragraph wins over the style's border.
    if properties.find(f"{W}pBdr/{W}bottom") is not None:
        bottom_border = has_bottom_border(properties)
    else:
        bottom_border = style_id in border_styles

    return tab_leader, bottom_border


def get_number_setting(setting: etree._Element | None, default: int) -> int:
    if setting is None:
        return default
    return int(setting.get(W + "val"))


def is_merge_continuation(row_cells: list[dict], column_index: int) -> bool:
    for cell in row_cells:
        if cell["column_index"] == column_index and cell["merge"] == "continue":
            return True
    return False


def parse_table(
    table_element: etree._Element,
    table_id: str,
    part: str,
    table_index: int,
    paragraph_by_element: dict[etree._Element, DocumentParagraph],
) -> DocumentTable:
    rows_of_cells: list[list[dict]] = []
    for row_element in table_element.findall(W + "tr"):
        column_index = get_number_setting(row_element.find(f"{W}trPr/{W}gridBefore"), 0)
        row_cells = []

        for cell_element in row_element.findall(W + "tc"):
            column_span = get_number_setting(cell_element.find(f"{W}tcPr/{W}gridSpan"), 1)

            vertical_merge = cell_element.find(f"{W}tcPr/{W}vMerge")
            if vertical_merge is None:
                merge = "none"
            elif vertical_merge.get(W + "val") == "restart":
                merge = "restart"
            else:
                merge = "continue"

            cell_paragraphs = []
            for paragraph_element in cell_element.iter(W + "p"):
                closest_cell = next(paragraph_element.iterancestors(W + "tc"), None)
                if closest_cell is cell_element and paragraph_element in paragraph_by_element:
                    cell_paragraphs.append(paragraph_by_element[paragraph_element])

            row_cells.append(
                {
                    "column_index": column_index,
                    "column_span": column_span,
                    "merge": merge,
                    "paragraphs": tuple(cell_paragraphs),
                }
            )
            column_index += column_span

        rows_of_cells.append(row_cells)

    rows = []
    for row_index, row_cells in enumerate(rows_of_cells):
        cells = []
        for cell in row_cells:
            if cell["merge"] == "continue":
                continue

            row_span = 1
            if cell["merge"] == "restart":
                for later_row_cells in rows_of_cells[row_index + 1 :]:
                    if not is_merge_continuation(later_row_cells, cell["column_index"]):
                        break
                    row_span += 1

            cells.append(
                DocumentCell(
                    column_index=cell["column_index"],
                    paragraphs=cell["paragraphs"],
                    column_span=cell["column_span"],
                    row_span=row_span,
                )
            )
        rows.append(DocumentRow(row_index=row_index, cells=tuple(cells)))

    return DocumentTable(
        table_id=table_id,
        xml_part=part,
        table_index=table_index,
        rows=tuple(rows),
    )


def parse_document(file_path: Path) -> ParsedDocument:
    paragraphs = []
    tables = []

    parser = etree.XMLParser(
        resolve_entities=False,
        load_dtd=False,
        no_network=True,
    )

    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            leader_styles, border_styles = get_style_hints(archive, parser)

            for part in get_part_names(archive):
                root = etree.fromstring(archive.read(part), parser=parser)

                index = 0
                paragraph_by_element = {}

                for paragraph in root.iter(W + "p"):
                    if next(paragraph.iterancestors(MC + "Fallback"), None) is not None:
                        continue

                    tab_leader, bottom_border = get_paragraph_hints(
                        paragraph, leader_styles, border_styles
                    )
                    document_paragraph = DocumentParagraph(
                        xml_part=part,
                        paragraph_index=index,
                        text=get_paragraph_text(paragraph),
                        underlined_ranges=tuple(get_underlined_ranges(paragraph)),
                        has_tab_leader=tab_leader,
                        has_bottom_border=bottom_border,
                    )
                    paragraphs.append(document_paragraph)
                    paragraph_by_element[paragraph] = document_paragraph

                    index += 1

                table_index = 0
                for table_element in root.iter(W + "tbl"):
                    if next(table_element.iterancestors(MC + "Fallback"), None) is not None:
                        continue

                    table_id = f"t{len(tables) + 1:03d}"
                    table = parse_table(
                        table_element, table_id, part, table_index, paragraph_by_element
                    )
                    tables.append(table)
                    table_index += 1

    except (OSError, zipfile.BadZipFile, KeyError, ValueError, etree.XMLSyntaxError) as error:
        raise DocumentParsingError(f"Could not read DOCX: {error}") from error

    return ParsedDocument(
        filename=file_path.name,
        paragraphs=tuple(paragraphs),
        tables=tuple(tables),
    )
