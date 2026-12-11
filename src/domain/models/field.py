from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PlaceholderKind(StrEnum):
    DOTTED = "dotted"
    UNDERSCORE = "underscore"
    RESERVED_SPACE = "reserved_space"
    CHECKBOX = "checkbox"
    TABLE_CELL = "table_cell"


class FieldLocation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    xml_part: str = Field(min_length=1)
    paragraph_index: int = Field(ge=0)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    expected_text: str

    @model_validator(mode="after")
    def check_offsets_match_expected_text(self) -> Self:
        if self.end_offset < self.start_offset:
            raise ValueError("end_offset must be greater than or equal to start_offset")

        span_length: int = self.end_offset - self.start_offset
        if span_length != len(self.expected_text):
            raise ValueError(
                f"(span is {span_length}, expected_text has {len(self.expected_text)} characters)"
            )

        return self


class DetectedField(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    field_id: str = Field(min_length=1)
    kind: PlaceholderKind
    location: FieldLocation
    context: str

    @model_validator(mode="after")
    def check_zero_length_location_is_allowed(self) -> Self:
        location_length: int = self.location.end_offset - self.location.start_offset
        if location_length > 0:
            return self

        if self.kind == PlaceholderKind.RESERVED_SPACE:
            return self
        if self.kind == PlaceholderKind.TABLE_CELL:
            return self

        raise ValueError(f"a zero-length location is not allowed for kind '{self.kind}'")


class LogicalFieldKind(StrEnum):
    SINGLE = "single"
    CONTINUED = "continued"
    DATE = "date"


class LogicalField(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    logical_id: str = Field(min_length=1)
    kind: LogicalFieldKind
    field_ids: tuple[str, ...] = Field(min_length=1)
    date_parts: tuple[str, ...] = ()
    label: str = ""
    option_text: str = ""
    option_group: str = ""
    layout_only: bool = False
    reason: str = ""

    @model_validator(mode="after")
    def check_parts(self) -> Self:
        if self.logical_id != self.field_ids[0]:
            raise ValueError("logical_id must be the first field ID")
        if self.kind == LogicalFieldKind.DATE and len(self.date_parts) != len(self.field_ids):
            raise ValueError("a date needs one date part per field")
        if self.kind != LogicalFieldKind.DATE and len(self.date_parts) > 0:
            raise ValueError("only a date has date parts")
        if self.kind == LogicalFieldKind.SINGLE and len(self.field_ids) != 1:
            raise ValueError("a single logical field has exactly one field")
        return self
