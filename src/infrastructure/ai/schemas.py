import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema

from src.domain.models.mapping import FieldMapping, TransformationKind


class FormDecisionStatus(StrEnum):
    FILL = "fill"
    SKIP = "skip"
    MISSING_DATA = "missing_data"
    AMBIGUOUS = "ambiguous"
    MISSING_DECISION = "missing_decision"
    FAILED = "failed"


class FormFieldDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_id: str
    status: FormDecisionStatus
    reason: str
    entity: str | None = None
    role: str | None = None
    attribute: str | None = None
    mapping: FieldMapping | None = None


CATEGORIES = {
    "organization": "name of a company, institution or other legal entity",
    "person": "name of a person",
    "role": "capacity or job title of a person",
    "address": "postal address or location",
    "contact": "phone, fax, email or website",
    "date": "a date or period",
    "amount": "an amount of money",
    "percentage": "a percentage or share",
    "contract": "name, object or reference of a contract or procedure",
    "activity": "services, works, supplies or activities",
    "identifier": "registration, tax, account or reference number",
    "option": "a choice between options, such as a checkbox",
    "other": "anything else",
}
CATEGORY_LABELS = tuple(CATEGORIES)
CategoryLabel = Annotated[str, WithJsonSchema({"type": "string", "enum": list(CATEGORY_LABELS)})]

CATEGORY_ALIASES = {
    "organisation": "organization",
    "company": "organization",
    "company name": "organization",
    "organization name": "organization",
    "institution": "organization",
    "entity": "organization",
    "people": "person",
    "person name": "person",
    "personal name": "person",
    "individual": "person",
    "job title": "role",
    "position": "role",
    "function": "role",
    "addresses": "address",
    "location": "address",
    "phone": "contact",
    "telephone": "contact",
    "fax": "contact",
    "email": "contact",
    "e mail": "contact",
    "website": "contact",
    "deadline": "date",
    "price": "amount",
    "money": "amount",
    "value": "amount",
    "percent": "percentage",
    "contract name": "contract",
    "contract title": "contract",
    "procedure": "contract",
    "contract number": "identifier",
    "registration number": "identifier",
    "id": "identifier",
    "code": "identifier",
    "iban": "identifier",
    "activities": "activity",
    "service": "activity",
    "service name": "activity",
    "checkbox": "option",
    "choice": "option",
}


def find_category(name: str) -> str:
    category = CATEGORY_ALIASES.get(name, name)
    if category not in CATEGORY_LABELS and name.endswith("s"):
        category = CATEGORY_ALIASES.get(name[:-1], name[:-1])
    return category


def normalize_categories(labels: list[str]) -> list[str]:
    normalized = []
    for label in labels:
        name = " ".join(re.split(r"[\s_/-]+", label.strip().casefold())).strip()
        names = [name]
        if find_category(name) not in CATEGORY_LABELS:
            names = name.split()
        for part in names:
            category = find_category(part)
            if category in CATEGORY_LABELS and category not in normalized:
                normalized.append(category)
    if len(normalized) > 1 and "other" in normalized:
        normalized.remove("other")
    return normalized


class CatalogClassification(BaseModel):
    categories: dict[str, list[CategoryLabel]] = Field(
        description="All applicable categories for each key ID. Empty list if uncertain."
    )


class FormContext(BaseModel):
    field_categories: dict[str, list[CategoryLabel]] = Field(
        default_factory=dict,
        description="Requested information categories by field ID. Empty list if uncertain.",
    )
    purpose: str = Field(description="One sentence: what the form is for.")
    field_meanings: dict[str, str] = Field(
        description="For every [[field ID]] in the form: one short sentence saying what the "
        "field asks for, naming the entity (e.g. 'the bidder', 'the bank', 'associate 1') and, "
        "for a person, the role (e.g. 'the legal representative of the bidder'). Layout spaces "
        "and signature spaces may be left out."
    )
    field_entities: dict[str, str] = Field(
        default_factory=dict,
        description="Who or what each field is about, in the form's own words.",
    )
    field_roles: dict[str, str] = Field(
        default_factory=dict,
        description="For a field about a person acting for an entity: the person's role, in "
        "the form's own words. Leave other fields out.",
    )


class LogicalFieldDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_id: str = Field(description="The field ID from the field list, copied exactly.")
    entity: str | None = Field(
        description="Who or what the field is about, e.g. 'bidder', 'contracting authority', "
        "'associate 1' or 'bank'."
    )
    role: str | None = Field(
        default=None,
        description="For a person acting for an entity: the role, e.g. 'legal representative'. "
        "Otherwise null.",
    )
    attribute: str | None = Field(description="What is asked, e.g. 'name', 'address', 'date'.")
    status: Literal["fill", "skip", "missing_data", "ambiguous"] = Field(
        description="fill, skip, missing_data or ambiguous."
    )
    key_id: str | None = Field(description="For fill: the data key ID, e.g. 'k07'. Else null.")
    transformation: TransformationKind | None = Field(
        description="For fill: one of the supported transformations. Otherwise null."
    )
    separator: str | None = Field(default=None, description="split_text only, otherwise null.")
    part_index: int | None = Field(
        default=None, description="split_text, list_item, record_value only."
    )
    expected_option: str | None = Field(
        default=None, description="match_option only, otherwise null."
    )
    start_marker: str | None = Field(
        default=None, description="extract_between only, otherwise null."
    )
    end_marker: str | None = Field(
        default=None, description="extract_between only, otherwise null."
    )
    record_key: str | None = Field(default=None, description="record_value only, otherwise null.")
    reason: str = Field(description="One short sentence.")


class LogicalMappingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[LogicalFieldDecision]


class ReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_ids: list[str] = Field(description="The field IDs concerned, copied exactly.")
    problem: str = Field(description="One short sentence. Do not repeat personal data.")
    suggestion: str = Field(description="What a correct mapping would use, or 'unknown'.")


class ReviewOutput(BaseModel):
    """Only the mappings that look wrong or inconsistent. An empty list is a valid answer."""

    model_config = ConfigDict(extra="forbid")

    findings: list[ReviewFinding]
