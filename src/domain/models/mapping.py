from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TransformationKind(StrEnum):
    IDENTITY = "identity"
    EXTRACT_DAY = "extract_day"
    EXTRACT_MONTH = "extract_month"
    EXTRACT_YEAR = "extract_year"
    SPLIT_TEXT = "split_text"
    CLEAR = "clear"
    MATCH_OPTION = "match_option"
    EXTRACT_BETWEEN = "extract_between"
    LIST_ITEM = "list_item"
    RECORD_VALUE = "record_value"


class FieldMapping(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    field_id: str = Field(min_length=1)
    source_key: str = Field(min_length=1)
    transformation: TransformationKind = TransformationKind.IDENTITY
    separator: str | None = None
    part_index: int | None = None
    expected_option: str | None = None
    start_marker: str | None = None
    end_marker: str | None = None
    record_key: str | None = None


MAPPING_CONTRACT_VERSION = "1"  # change when the meaning of a stored plan changes


class FieldOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str
    reason: str


class MappingRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: str
    engine_version: str
    prompt_version: str
    model: str
    template_fingerprint: str
    fields_fingerprint: str
    schema_fingerprint: str
    data_fingerprint: str
    mappings: list[FieldMapping]
    outcomes: dict[str, FieldOutcome]
