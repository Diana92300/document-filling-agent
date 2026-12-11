from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from src.domain.exceptions import DatabaseError, MappingValidationError
from src.domain.models.mapping import MappingRecord
from src.infrastructure.ai.schemas import FormDecisionStatus, ReviewFinding

HEADER_COLUMNS = tuple(
    name for name in MappingRecord.model_fields if name not in ("mappings", "outcomes")
)
REVIEW_STATUSES = ("approved", "needs_review")
INCOMPLETE_STATUSES = (FormDecisionStatus.FAILED, FormDecisionStatus.MISSING_DECISION)

Plan = tuple[MappingRecord, str, list[ReviewFinding]]


def build_identity_filter() -> sql.Composed:
    conditions = [
        sql.SQL("{} = {}").format(sql.Identifier(name), sql.Placeholder(name))
        for name in HEADER_COLUMNS
    ]
    conditions.append(sql.SQL("inference_settings = %(inference_settings)s"))
    conditions.append(sql.SQL("expose_values = %(expose_values)s"))
    conditions.append(sql.SQL("invalidated_at IS NULL"))
    return sql.SQL(" AND ").join(conditions)


def build_identity(
    header: dict[str, str], inference_settings: dict[str, Any], expose_values: bool
) -> dict[str, Any]:
    identity: dict[str, Any] = {name: header[name] for name in HEADER_COLUMNS}
    identity["inference_settings"] = Jsonb(inference_settings)
    identity["expose_values"] = expose_values
    return identity


def check_plan(
    record: MappingRecord,
    field_ids: list[str],
    review_status: str,
    review_findings: list[ReviewFinding],
) -> None:
    if len(set(field_ids)) != len(field_ids):
        raise MappingValidationError("The detected field IDs contain duplicates")
    if set(record.outcomes) != set(field_ids):
        raise MappingValidationError("The plan must have one outcome for every detected field")

    valid_statuses = [status.value for status in FormDecisionStatus]
    filled_ids = set()
    for field_id, outcome in record.outcomes.items():
        if outcome.status not in valid_statuses:
            raise MappingValidationError(f"Field {field_id} has an unknown status")
        if outcome.status in INCOMPLETE_STATUSES:
            raise MappingValidationError(f"Field {field_id} has no valid decision")
        if outcome.status == FormDecisionStatus.FILL:
            filled_ids.add(field_id)

    mapped_ids = [mapping.field_id for mapping in record.mappings]
    if len(set(mapped_ids)) != len(mapped_ids):
        raise MappingValidationError("A field has more than one mapping")
    if set(mapped_ids) != filled_ids:
        raise MappingValidationError("Every filled field needs exactly one mapping")

    if review_status not in REVIEW_STATUSES:
        raise MappingValidationError(f"Unknown review status {review_status!r}")
    if review_status == "needs_review" and not review_findings:
        raise MappingValidationError("A plan that needs review must keep its findings")


def find_plan(
    connection: psycopg.Connection,
    header: dict[str, str],
    inference_settings: dict[str, Any],
    expose_values: bool,
) -> Plan | None:
    query = sql.SQL(
        "SELECT id, {columns}, mappings, outcomes, review_status, review_findings "
        "FROM mapping_plans WHERE {identity}"
    ).format(
        columns=sql.SQL(", ").join(sql.Identifier(name) for name in HEADER_COLUMNS),
        identity=build_identity_filter(),
    )
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(query, build_identity(header, inference_settings, expose_values))
        row = cursor.fetchone()
    if row is None:
        return None

    try:
        record = MappingRecord.model_validate(
            {name: row[name] for name in MappingRecord.model_fields}
        )
        findings = [ReviewFinding.model_validate(item) for item in row["review_findings"]]
    except ValidationError as error:
        raise DatabaseError(f"Stored mapping plan {row['id']} cannot be read") from error
    return record, row["review_status"], findings


def save_plan(
    connection: psycopg.Connection,
    record: MappingRecord,
    field_ids: list[str],
    inference_settings: dict[str, Any],
    expose_values: bool,
    review_status: str,
    review_findings: list[ReviewFinding],
) -> Plan:
    # First writer wins: when an active plan for the same input exists, it is returned
    # unchanged and the new plan is not stored.
    check_plan(record, field_ids, review_status, review_findings)

    values = build_identity(record.model_dump(mode="json"), inference_settings, expose_values)
    values["mappings"] = Jsonb([mapping.model_dump(mode="json") for mapping in record.mappings])
    values["outcomes"] = Jsonb(
        {field_id: outcome.model_dump(mode="json") for field_id, outcome in record.outcomes.items()}
    )
    values["review_status"] = review_status
    values["review_findings"] = Jsonb(
        [finding.model_dump(mode="json") for finding in review_findings]
    )

    columns = list(values)
    query = sql.SQL(
        "INSERT INTO mapping_plans ({columns}) VALUES ({values}) "
        "ON CONFLICT (template_fingerprint, fields_fingerprint, data_fingerprint, "
        "contract_version, engine_version, prompt_version, model, inference_settings, "
        "expose_values) WHERE invalidated_at IS NULL DO NOTHING"
    ).format(
        columns=sql.SQL(", ").join(sql.Identifier(name) for name in columns),
        values=sql.SQL(", ").join(sql.Placeholder(name) for name in columns),
    )
    with connection.transaction():
        connection.execute(query, values)

    header = {name: getattr(record, name) for name in HEADER_COLUMNS}
    plan = find_plan(connection, header, inference_settings, expose_values)
    if plan is None:
        raise DatabaseError("The active mapping plan was invalidated while it was being saved")
    return plan


def invalidate_plan(
    connection: psycopg.Connection,
    header: dict[str, str],
    inference_settings: dict[str, Any],
    expose_values: bool,
    reason: str,
) -> bool:
    if reason.strip() == "":
        raise ValueError("An invalidation needs a reason")
    query = sql.SQL(
        "UPDATE mapping_plans SET invalidated_at = now(), invalidation_reason = %(reason)s "
        "WHERE {identity}"
    ).format(identity=build_identity_filter())
    values = build_identity(header, inference_settings, expose_values)
    values["reason"] = reason.strip()
    with connection.transaction():
        cursor = connection.execute(query, values)
    return cursor.rowcount == 1
