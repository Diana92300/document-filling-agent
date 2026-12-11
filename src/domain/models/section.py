from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocumentSection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    section_id: str = Field(min_length=1)
    title: str
    xml_part: str = Field(min_length=1)
    start_paragraph: int = Field(ge=0)
    end_paragraph: int = Field(ge=0)
    field_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_paragraph_range(self) -> Self:
        if self.end_paragraph < self.start_paragraph:
            raise ValueError("end_paragraph must be greater than or equal to start_paragraph")
        return self
