from pydantic import BaseModel, ConfigDict, Field


class DocumentParagraph(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    xml_part: str = Field(min_length=1)
    paragraph_index: int = Field(ge=0)
    text: str
    underlined_ranges: tuple[tuple[int, int], ...] = ()
    has_tab_leader: bool = False
    has_bottom_border: bool = False


class DocumentCell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    column_index: int = Field(ge=0)
    paragraphs: tuple[DocumentParagraph, ...]
    column_span: int = Field(default=1, ge=1)
    row_span: int = Field(default=1, ge=1)


class DocumentRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    row_index: int = Field(ge=0)
    cells: tuple[DocumentCell, ...]


class DocumentTable(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    table_id: str = Field(min_length=1)
    xml_part: str = Field(min_length=1)
    table_index: int = Field(ge=0)
    rows: tuple[DocumentRow, ...]


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str = Field(min_length=1)
    paragraphs: tuple[DocumentParagraph, ...]
    tables: tuple[DocumentTable, ...] = ()
