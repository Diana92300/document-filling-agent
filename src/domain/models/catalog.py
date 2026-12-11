from pydantic import BaseModel, ConfigDict, Field


class DataCatalogEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)
    key_id: str = ""
    value_type: str
    shape: str = ""
    value_preview: str = ""
    item_count: int | None = None
    item_keys: tuple[str, ...] = ()
