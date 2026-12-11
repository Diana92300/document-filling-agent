import zipfile
from pathlib import Path

from lxml import etree

from src.domain.exceptions import DocumentParsingError, DocumentValidationError
from src.infrastructure.documents.parser import W, get_part_names, parse_document

PROTECTED_TAGS = (W + "tblPr", W + "tblPrEx", W + "tblGrid", W + "trPr", W + "tcPr", W + "sectPr")


def get_layout(xml: bytes) -> tuple[list[tuple[str, bytes]], dict[str, int]]:
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    root = etree.fromstring(xml, parser=parser)

    protected = []
    for element in root.iter(*PROTECTED_TAGS):
        tag_name = etree.QName(element).localname
        protected.append((tag_name, etree.tostring(element)))

    page_breaks = 0
    for element in root.iter(W + "br"):
        if element.get(W + "type") == "page":
            page_breaks += 1

    counts = {
        "tables": len(list(root.iter(W + "tbl"))),
        "rows": len(list(root.iter(W + "tr"))),
        "cells": len(list(root.iter(W + "tc"))),
        "page breaks": page_breaks,
        "page-break-before settings": len(list(root.iter(W + "pageBreakBefore"))),
    }
    return protected, counts


def get_table_shapes(file_path: Path) -> list[tuple[str, list[list[tuple[int, int, int]]]]]:
    shapes = []
    for table in parse_document(file_path).tables:
        rows = []
        for row in table.rows:
            cells = []
            for cell in row.cells:
                cells.append((cell.column_index, cell.column_span, cell.row_span))
            rows.append(cells)
        shapes.append((table.table_id, rows))
    return shapes


def validate_document(template_path: Path, output_path: Path) -> None:
    try:
        with (
            zipfile.ZipFile(template_path, "r") as template,
            zipfile.ZipFile(output_path, "r") as output,
        ):
            broken_entry = output.testzip()
            if broken_entry is not None:
                raise DocumentValidationError(f"Output archive entry is corrupted: {broken_entry}")

            output_names = output.namelist()
            for required_name in ("[Content_Types].xml", "word/document.xml"):
                if required_name not in output_names:
                    raise DocumentValidationError(f"Output is not a DOCX: missing {required_name}")

            if sorted(template.namelist()) != sorted(output_names):
                raise DocumentValidationError("Output archive entries differ from the template")

            content_parts = get_part_names(template)

            for name in template.namelist():
                template_bytes = template.read(name)
                output_bytes = output.read(name)

                if name not in content_parts:
                    if template_bytes != output_bytes:
                        raise DocumentValidationError(f"Non-content entry changed: {name}")
                    continue

                template_protected, template_counts = get_layout(template_bytes)
                output_protected, output_counts = get_layout(output_bytes)

                for label in template_counts:
                    if template_counts[label] != output_counts[label]:
                        raise DocumentValidationError(
                            f"{name}: number of {label} changed "
                            f"({template_counts[label]} -> {output_counts[label]})"
                        )

                if len(template_protected) != len(output_protected):
                    raise DocumentValidationError(f"{name}: number of layout settings changed")

                for index in range(len(template_protected)):
                    if template_protected[index] != output_protected[index]:
                        tag_name = template_protected[index][0]
                        raise DocumentValidationError(
                            f"{name}: {tag_name} settings changed (number {index + 1})"
                        )

        if get_table_shapes(template_path) != get_table_shapes(output_path):
            raise DocumentValidationError("Table rows, cells or merged cells changed")

    except (
        OSError,
        KeyError,
        zipfile.BadZipFile,
        etree.XMLSyntaxError,
        DocumentParsingError,
    ) as error:
        raise DocumentValidationError(f"Could not validate DOCX: {error}") from error
