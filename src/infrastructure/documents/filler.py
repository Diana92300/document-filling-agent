import zipfile
from copy import deepcopy
from pathlib import Path

from lxml import etree

from src.domain.exceptions import DocumentFillingError
from src.domain.models.field import DetectedField, FieldLocation, PlaceholderKind
from src.infrastructure.documents.parser import MC, W

XML_SPACE_ATTRIBUTE = "{http://www.w3.org/XML/1998/namespace}space"
SUPPORTED_KINDS = (
    PlaceholderKind.DOTTED,
    PlaceholderKind.UNDERSCORE,
    PlaceholderKind.CHECKBOX,
    PlaceholderKind.TABLE_CELL,
    PlaceholderKind.RESERVED_SPACE,
)
CHECKED_BOX_TEXT = "|X|"
PADDING_CHARACTER = " "
NARROW_CHARACTERS = "  .,"
NO_SPACE_AFTER = "([{„“\"'/-"
NO_SPACE_BEFORE = ",.;:!?)]}”\"'/-%"


def get_paragraphs(root: etree._Element) -> list[etree._Element]:
    paragraphs = []

    for paragraph in root.iter(W + "p"):
        if next(paragraph.iterancestors(MC + "Fallback"), None) is not None:
            continue
        paragraphs.append(paragraph)

    return paragraphs


def get_text_pieces(paragraph: etree._Element) -> list[tuple[etree._Element, str]]:
    text_pieces = []

    for element in paragraph.iter(W + "t", W + "tab", W + "br", W + "cr"):
        parent = next(element.iterancestors(W + "p"), None)

        if parent is not paragraph:
            continue

        if next(element.iterancestors(MC + "Fallback"), None) is not None:
            continue

        if element.tag == W + "tab" and element.getparent().tag != W + "r":
            continue

        if element.tag == W + "t":
            text_pieces.append((element, element.text or ""))
        elif element.tag == W + "tab":
            text_pieces.append((element, "\t"))
        else:
            text_pieces.append((element, "\n"))

    return text_pieces


def set_text(text_node: etree._Element, text: str) -> None:
    text_node.text = text
    if text != text.strip():
        text_node.set(XML_SPACE_ATTRIBUTE, "preserve")


def get_or_create_text_node(paragraph: etree._Element) -> etree._Element:
    for element, _piece_text in get_text_pieces(paragraph):
        if element.tag == W + "t":
            return element

    new_run = etree.SubElement(paragraph, W + "r")

    paragraph_mark_properties = paragraph.find(f"{W}pPr/{W}rPr")
    if paragraph_mark_properties is not None:
        run_properties = deepcopy(paragraph_mark_properties)
        for tag in ("ins", "del", "moveFrom", "moveTo"):
            for unwanted in run_properties.findall(W + tag):
                run_properties.remove(unwanted)
        new_run.append(run_properties)

    return etree.SubElement(new_run, W + "t")


def check_expected_text(
    text_pieces: list[tuple[etree._Element, str]], location: FieldLocation
) -> str:
    paragraph_text = ""
    for _element, piece_text in text_pieces:
        paragraph_text += piece_text

    current_text = paragraph_text[location.start_offset : location.end_offset]
    if current_text != location.expected_text:
        raise DocumentFillingError(
            f"Expected {location.expected_text!r} in paragraph {location.paragraph_index} "
            f"of {location.xml_part}, found {current_text!r}"
        )
    return paragraph_text


def put_value_in_own_run(
    text_node: etree._Element,
    text_before: str,
    value: str,
    text_after: str,
    value_properties: etree._Element,
) -> etree._Element:

    run = text_node.getparent()
    if run.tag != W + "r":
        raise DocumentFillingError("The placeholder is not inside a text run")

    set_text(text_node, text_before)
    elements_after = list(text_node.itersiblings())

    value_run = etree.Element(W + "r")
    if len(value_properties) > 0:
        value_run.append(deepcopy(value_properties))
    value_node = etree.SubElement(value_run, W + "t")
    set_text(value_node, value)
    run.addnext(value_run)

    if text_after != "" or elements_after:
        after_run = etree.Element(W + "r")
        run_properties = run.find(W + "rPr")
        if run_properties is not None:
            after_run.append(deepcopy(run_properties))
        if text_after != "":
            set_text(etree.SubElement(after_run, W + "t"), text_after)
        for element in elements_after:
            after_run.append(element)
        value_run.addnext(after_run)

    return value_node


def replace_in_paragraph(
    paragraph: etree._Element,
    location: FieldLocation,
    value: str,
    value_properties: etree._Element | None = None,
) -> tuple[etree._Element, int]:

    text_pieces = get_text_pieces(paragraph)
    paragraph_text = check_expected_text(text_pieces, location)

    value_node: etree._Element | None = None
    position_after_value = 0
    piece_start = 0

    for element, piece_text in text_pieces:
        piece_end = piece_start + len(piece_text)

        if piece_end > location.start_offset and piece_start < location.end_offset:
            if element.tag != W + "t":
                raise DocumentFillingError("Placeholder contains tabs or line breaks")

            local_start = max(location.start_offset, piece_start) - piece_start
            local_end = min(location.end_offset, piece_end) - piece_start

            if value_node is None and value_properties is not None:
                value_node = put_value_in_own_run(
                    element,
                    piece_text[:local_start],
                    value,
                    piece_text[local_end:],
                    value_properties,
                )
                position_after_value = len(value)
            elif value_node is None:
                set_text(element, piece_text[:local_start] + value + piece_text[local_end:])
                value_node = element
                position_after_value = local_start + len(value)
            else:
                set_text(element, piece_text[:local_start] + piece_text[local_end:])

        piece_start = piece_end

    if value_node is None and location.start_offset == location.end_offset:
        if paragraph_text != "":
            raise DocumentFillingError(
                f"Paragraph {location.paragraph_index} of {location.xml_part} is not empty"
            )
        value_node = get_or_create_text_node(paragraph)
        set_text(value_node, value)
        position_after_value = len(value)

    if value_node is None:
        raise DocumentFillingError(f"Placeholder not found in {location.xml_part}")
    return value_node, position_after_value


def get_run_formatting(element: etree._Element) -> bytes:
    run_properties = element.getparent().find(W + "rPr")
    if run_properties is None:
        return b""
    return etree.tostring(run_properties)


def read_font_size(properties: etree._Element | None) -> int | None:
    if properties is None:
        return None
    size = properties.find(W + "sz")
    if size is None or not (size.get(W + "val") or "").isdigit():
        return None
    return int(size.get(W + "val"))


def get_style_font_size(styles: etree._Element | None, style_id: str | None) -> int | None:
    visited_ids = set()
    while styles is not None and style_id is not None and style_id not in visited_ids:
        visited_ids.add(style_id)
        style = None
        for candidate in styles.iter(W + "style"):
            if candidate.get(W + "styleId") == style_id:
                style = candidate
                break
        if style is None:
            return None
        size = read_font_size(style.find(W + "rPr"))
        if size is not None:
            return size
        based_on = style.find(W + "basedOn")
        style_id = based_on.get(W + "val") if based_on is not None else None
    return None


def get_font_size(
    run_properties: etree._Element | None, paragraph: etree._Element, styles: etree._Element | None
) -> int:
    size = read_font_size(run_properties)
    if size is not None:
        return size

    if run_properties is not None and run_properties.find(W + "rStyle") is not None:
        size = get_style_font_size(styles, run_properties.find(W + "rStyle").get(W + "val"))
        if size is not None:
            return size

    paragraph_style = paragraph.find(f"{W}pPr/{W}pStyle")
    style_id = None
    if paragraph_style is not None:
        style_id = paragraph_style.get(W + "val")
    elif styles is not None:
        for style in styles.iter(W + "style"):
            if style.get(W + "type") == "paragraph" and style.get(W + "default") in ("1", "true"):
                style_id = style.get(W + "styleId")
                break
    size = get_style_font_size(styles, style_id)
    if size is not None:
        return size

    if styles is not None:
        size = read_font_size(styles.find(f"{W}docDefaults/{W}rPrDefault/{W}rPr"))
        if size is not None:
            return size
    return 20


def find_sentence_run(paragraph: etree._Element, location: FieldLocation) -> etree._Element | None:
    pieces = []
    piece_start = 0
    for element, piece_text in get_text_pieces(paragraph):
        pieces.append((element, piece_start, piece_text))
        piece_start += len(piece_text)

    for element, piece_start, piece_text in reversed(pieces):
        if piece_start >= location.start_offset:
            continue
        if element.tag != W + "t":
            break
        text = piece_text[: location.start_offset - piece_start]
        if text.strip().startswith("("):
            continue
        if any(character.isalnum() for character in text):
            return element.getparent()

    for element, piece_start, piece_text in pieces:
        if piece_start + len(piece_text) <= location.end_offset:
            continue
        if element.tag != W + "t":
            break
        text = piece_text[max(0, location.end_offset - piece_start) :]
        if text.strip().startswith("("):
            continue
        if any(character.isalpha() for character in text):
            return element.getparent()

    return None


def choose_value_formatting(
    paragraph: etree._Element,
    location: FieldLocation,
    kind: PlaceholderKind,
    styles: etree._Element | None,
) -> tuple[etree._Element | None, int, int]:
    placeholder_run = None
    piece_start = 0
    for element, piece_text in get_text_pieces(paragraph):
        piece_end = piece_start + len(piece_text)
        if piece_end > location.start_offset and piece_start < location.end_offset:
            placeholder_run = element.getparent()
            break
        piece_start = piece_end

    placeholder_properties = None
    if placeholder_run is not None and placeholder_run.tag == W + "r":
        placeholder_properties = placeholder_run.find(W + "rPr")
    placeholder_size = get_font_size(placeholder_properties, paragraph, styles)

    if kind not in (PlaceholderKind.UNDERSCORE, PlaceholderKind.DOTTED):
        return None, placeholder_size, placeholder_size
    sentence_run = find_sentence_run(paragraph, location)
    if sentence_run is None or sentence_run is placeholder_run:
        return None, placeholder_size, placeholder_size
    sentence_properties = sentence_run.find(W + "rPr")
    sentence_size = get_font_size(sentence_properties, paragraph, styles)
    if sentence_size == placeholder_size:
        return None, placeholder_size, placeholder_size

    value_properties = etree.Element(W + "rPr")
    if sentence_properties is not None:
        value_properties = deepcopy(sentence_properties)
        for unwanted in value_properties.findall(W + "rPrChange"):
            value_properties.remove(unwanted)
    return value_properties, placeholder_size, sentence_size


def estimate_width(text: str) -> int:
    width = 0
    for character in text:
        if character in NARROW_CHARACTERS:
            width += 250
        elif character == "…":
            width += 1000
        elif character == "_" or character.isdigit():
            width += 500
        elif character in "()[]-/;:'!|":
            width += 333
        elif character == "%":
            width += 830
        elif character.islower():
            if character in "fijlrtîţ":
                width += 300
            elif character in "mw":
                width += 750
            else:
                width += 480
        elif character.isupper():
            if character in "IJÎ":
                width += 360
            elif character in "MW":
                width += 900
            else:
                width += 680
        else:
            width += 550
    return width


def fit_to_placeholder(
    paragraph_text: str,
    location: FieldLocation,
    lines: list[str],
    extra_width: int,
    placeholder_size: int,
    value_size: int,
) -> tuple[list[str], int]:
    text_before = paragraph_text[: location.start_offset]
    text_after = paragraph_text[location.end_offset :]
    has_value = "".join(lines) != ""

    space_before = text_before != "" and not text_before[-1].isspace()
    space_before = space_before and text_before[-1] not in NO_SPACE_AFTER
    space_after = text_after != "" and not text_after[0].isspace()
    space_after = space_after and text_after[0] not in NO_SPACE_BEFORE
    if "\t" in location.expected_text:
        space_after = False

    lines = list(lines)
    if has_value and space_before:
        lines[0] = " " + lines[0]

    if len(lines) > 1 or "\t" in location.expected_text:
        extra_width = 0
    else:
        separator = " " if has_value and space_after else ""
        placeholder_width = estimate_width(location.expected_text) * placeholder_size
        value_width = estimate_width(lines[0] + separator) * value_size
        spare_width = placeholder_width - value_width - extra_width
        extra_width = max(0, -spare_width)
        if spare_width >= 0:
            leading_space = " " if has_value and space_before else ""
            value_text = lines[0][len(leading_space) :].replace(" ", PADDING_CHARACTER)
            padding = ""
            if text_after.strip() != "":
                padding_width = estimate_width(PADDING_CHARACTER) * value_size
                padding = PADDING_CHARACTER * (spare_width // padding_width)
            lines[0] = leading_space + value_text + padding

    if has_value and space_after:
        lines[-1] = lines[-1] + " "

    if lines == [""] and text_before != "" and not text_before[-1].isspace():
        if text_after != "" and not text_after[0].isspace():
            lines = [" "]

    return lines, extra_width


def fit_paragraph_values(
    paragraph: etree._Element,
    part_replacements: list[tuple[DetectedField, str]],
    styles: etree._Element | None,
) -> dict[str, tuple[list[str], etree._Element | None]]:
    paragraph_text = ""
    for _element, piece_text in get_text_pieces(paragraph):
        paragraph_text += piece_text

    fitted_lines = {}
    extra_width = 0
    previous_end = 0
    for field, value in sorted(part_replacements, key=lambda item: item[0].location.start_offset):
        location = field.location
        lines = value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if "\t" in paragraph_text[previous_end : location.start_offset]:
            extra_width = 0
        value_properties = None
        if field.kind in (
            PlaceholderKind.UNDERSCORE,
            PlaceholderKind.DOTTED,
            PlaceholderKind.RESERVED_SPACE,
        ):
            value_properties, placeholder_size, value_size = choose_value_formatting(
                paragraph, location, field.kind, styles
            )
            lines, extra_width = fit_to_placeholder(
                paragraph_text, location, lines, extra_width, placeholder_size, value_size
            )
        fitted_lines[field.field_id] = (lines, value_properties)
        previous_end = location.end_offset
    return fitted_lines


def fill_reserved_space(
    paragraph: etree._Element, location: FieldLocation, lines: list[str]
) -> tuple[etree._Element, int]:
    text_pieces = get_text_pieces(paragraph)
    check_expected_text(text_pieces, location)

    if location.expected_text.strip() != "":
        raise DocumentFillingError("Reserved space must be whitespace or an empty location")

    covered_elements = []
    piece_start = 0
    for element, piece_text in text_pieces:
        piece_end = piece_start + len(piece_text)
        if piece_end > location.start_offset and piece_start < location.end_offset:
            covered_elements.append(element)
        piece_start = piece_end

    tab_count = 0
    for element in covered_elements:
        if element.tag == W + "tab":
            tab_count += 1
        elif element.tag != W + "t":
            raise DocumentFillingError("Reserved space contains a line break")

    for element in covered_elements:
        if get_run_formatting(element) != get_run_formatting(covered_elements[0]):
            raise DocumentFillingError("Reserved space spans runs with different formatting")

    if tab_count == 0:
        return replace_in_paragraph(paragraph, location, lines[0])

    if tab_count != len(covered_elements):
        raise DocumentFillingError("Reserved space mixes tabs with other text")
    if len(lines) > 1:
        raise DocumentFillingError("Multiline values are not supported in tab reserved spaces")

    value_node = etree.Element(W + "t")
    set_text(value_node, lines[0])
    covered_elements[0].addprevious(value_node)
    return value_node, len(lines[0])


def add_paragraphs_for_lines(
    paragraph: etree._Element,
    value_node: etree._Element,
    split_position: int,
    next_lines: list[str],
) -> None:

    run = value_node.getparent()
    if run.tag != W + "r" or run.getparent() is not paragraph:
        raise DocumentFillingError("Multiline values are only supported in plain paragraph runs")

    paragraph_properties = paragraph.find(W + "pPr")
    run_properties = run.find(W + "rPr")

    old_text = value_node.text or ""
    text_after_value = old_text[split_position:]
    set_text(value_node, old_text[:split_position])
    run_elements_after_value = list(value_node.itersiblings())
    paragraph_elements_after_run = list(run.itersiblings())

    previous_paragraph = paragraph
    for line in next_lines:
        new_paragraph = etree.SubElement(paragraph.getparent(), W + "p")
        previous_paragraph.addnext(new_paragraph)

        if paragraph_properties is not None:
            copied_properties = deepcopy(paragraph_properties)
            for unwanted in copied_properties.findall(W + "sectPr"):
                copied_properties.remove(unwanted)
            for unwanted in copied_properties.findall(W + "pageBreakBefore"):
                copied_properties.remove(unwanted)
            new_paragraph.append(copied_properties)

        new_run = etree.SubElement(new_paragraph, W + "r")
        if run_properties is not None:
            new_run.append(deepcopy(run_properties))
        new_text_node = etree.SubElement(new_run, W + "t")
        set_text(new_text_node, line)

        previous_paragraph = new_paragraph

    set_text(new_text_node, next_lines[-1] + text_after_value)
    for element in run_elements_after_value:
        new_run.append(element)
    for element in paragraph_elements_after_run:
        previous_paragraph.append(element)

    if paragraph_properties is not None:
        section_properties = paragraph_properties.find(W + "sectPr")
        if section_properties is not None:
            previous_paragraph.find(W + "pPr").append(section_properties)


def parse_xml(xml_bytes: bytes) -> etree._Element:
    xml_parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    return etree.fromstring(xml_bytes, parser=xml_parser)


def fill_xml_part(
    xml_bytes: bytes,
    part_replacements: list[tuple[DetectedField, str]],
    styles: etree._Element | None = None,
) -> bytes:

    root = parse_xml(xml_bytes)
    paragraphs = get_paragraphs(root)

    part_replacements.sort(
        key=lambda item: (item[0].location.paragraph_index, -item[0].location.start_offset)
    )

    fitted_lines: dict[str, tuple[list[str], etree._Element | None]] = {}
    previous_location: FieldLocation | None = None
    for field, _value in part_replacements:
        location = field.location

        if location.paragraph_index >= len(paragraphs):
            raise DocumentFillingError(f"Paragraph not found for {field.field_id}")

        if previous_location is not None:
            if previous_location.paragraph_index == location.paragraph_index:
                if location.end_offset > previous_location.start_offset:
                    raise DocumentFillingError(f"Overlapping replacement: {field.field_id}")
                if location.start_offset == previous_location.start_offset:
                    raise DocumentFillingError(f"Overlapping replacement: {field.field_id}")

        paragraph = paragraphs[location.paragraph_index]
        if field.kind == PlaceholderKind.TABLE_CELL and paragraph.getparent().tag != W + "tc":
            raise DocumentFillingError(f"{field.field_id} is not inside a table cell")
        if field.field_id not in fitted_lines:
            same_paragraph = []
            for other_field, other_value in part_replacements:
                if other_field.location.paragraph_index == location.paragraph_index:
                    same_paragraph.append((other_field, other_value))
            fitted_lines.update(fit_paragraph_values(paragraph, same_paragraph, styles))
        lines, value_properties = fitted_lines[field.field_id]
        if field.kind == PlaceholderKind.RESERVED_SPACE:
            value_node, position_after_value = fill_reserved_space(paragraph, location, lines)
        else:
            value_node, position_after_value = replace_in_paragraph(
                paragraph, location, lines[0], value_properties
            )
        if len(lines) > 1:
            add_paragraphs_for_lines(paragraph, value_node, position_after_value, lines[1:])

        previous_location = location

    xml_tree = root.getroottree()
    return etree.tostring(
        xml_tree,
        xml_declaration=True,
        encoding="UTF-8",
        standalone=xml_tree.docinfo.standalone,
    )


def fill_document(
    template_path: Path,
    output_path: Path,
    replacements: list[tuple[DetectedField, str | bool]],
) -> Path:

    if output_path.resolve() == template_path.resolve():
        raise DocumentFillingError("The output path must be different from the template path")

    replacements_by_part: dict[str, list[tuple[DetectedField, str]]] = {}
    for field, value in replacements:
        if field.kind not in SUPPORTED_KINDS:
            raise DocumentFillingError(f"Unsupported field kind for {field.field_id}: {field.kind}")

        if field.kind == PlaceholderKind.CHECKBOX:
            if not isinstance(value, bool):
                raise DocumentFillingError(f"Checkbox {field.field_id} needs True or False")
            if value is False:
                continue
            value = CHECKED_BOX_TEXT
        elif not isinstance(value, str):
            raise DocumentFillingError(f"Text field {field.field_id} needs a string value")

        part_name = field.location.xml_part
        if part_name not in replacements_by_part:
            replacements_by_part[part_name] = []
        replacements_by_part[part_name].append((field, value))

    modified_parts: dict[str, bytes] = {}

    try:
        with zipfile.ZipFile(template_path, "r") as template_archive:
            styles = None
            if "word/styles.xml" in template_archive.namelist():
                styles = parse_xml(template_archive.read("word/styles.xml"))

            for part_name, part_replacements in replacements_by_part.items():
                original_xml_bytes = template_archive.read(part_name)
                modified_parts[part_name] = fill_xml_part(
                    original_xml_bytes, part_replacements, styles
                )

            with zipfile.ZipFile(output_path, "w") as output_archive:
                for archive_entry in template_archive.infolist():
                    if archive_entry.filename in modified_parts:
                        entry_bytes = modified_parts[archive_entry.filename]
                    else:
                        entry_bytes = template_archive.read(archive_entry)
                    output_archive.writestr(archive_entry, entry_bytes)

    except (OSError, zipfile.BadZipFile, KeyError, etree.XMLSyntaxError) as error:
        raise DocumentFillingError(f"Could not fill DOCX: {error}") from error

    return output_path
