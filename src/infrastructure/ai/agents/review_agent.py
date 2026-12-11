from collections import defaultdict
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.application.services.mapping_service import resolve_value
from src.domain.models.field import LogicalField
from src.domain.models.mapping import TransformationKind
from src.infrastructure.ai.agents.mapping_agent import (
    FIELD_MARKER_PATTERN,
    TRANSFORMATION_ARGUMENTS,
)
from src.infrastructure.ai.catalog import mask_value
from src.infrastructure.ai.prompts import (
    CORRECTION_NOTE,
    REVIEW_SYSTEM_PROMPT,
    build_review_message,
)
from src.infrastructure.ai.schemas import (
    FormDecisionStatus,
    FormFieldDecision,
    ReviewFinding,
    ReviewOutput,
)
from src.infrastructure.ai.tools import simplify_text

MAX_CORRECTED_FIELDS = 30
MAX_LINE_CHARACTERS = 200
REVIEWED_STATUSES = (
    FormDecisionStatus.FILL,
    FormDecisionStatus.MISSING_DATA,
    FormDecisionStatus.MISSING_DECISION,
    FormDecisionStatus.AMBIGUOUS,
)


def is_continuation(decision: FormFieldDecision) -> bool:
    return (
        decision.mapping is not None and decision.mapping.transformation == TransformationKind.CLEAR
    )


def find_consistency_issues(decisions: list[FormFieldDecision]) -> list[ReviewFinding]:
    keys_by_meaning: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    entities_by_key: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for decision in decisions:
        if decision.status != FormDecisionStatus.FILL or is_continuation(decision):
            continue
        entity, role, attribute = (
            simplify_text(text or "").strip()
            for text in (decision.entity, decision.role, decision.attribute)
        )
        if entity == "":
            continue
        key = decision.mapping.source_key
        if attribute != "":
            keys_by_meaning[(entity, role, attribute)][key].append(decision.field_id)
        entities_by_key[key][entity].append(decision.field_id)

    issues = []
    for (entity, role, attribute), field_ids_by_key in keys_by_meaning.items():
        if len(field_ids_by_key) > 1:
            who = entity if role == "" else f"{entity} ({role})"
            issues.append(
                ReviewFinding(
                    field_ids=[field_id for ids in field_ids_by_key.values() for field_id in ids],
                    problem=f"'{who}' {attribute} is mapped to {len(field_ids_by_key)} different "
                    f"keys: {list(field_ids_by_key)}",
                    suggestion="use one key, unless the keys mean different things",
                )
            )
    for key, field_ids_by_entity in entities_by_key.items():
        if len(field_ids_by_entity) > 1:
            issues.append(
                ReviewFinding(
                    field_ids=[
                        field_id for ids in field_ids_by_entity.values() for field_id in ids
                    ],
                    problem=f"key '{key}' is used for different entities: "
                    f"{list(field_ids_by_entity)}",
                    suggestion="check which entity the key describes",
                )
            )
    return issues


def review_decisions(
    chat_model: BaseChatModel,
    decisions: list[FormFieldDecision],
    consistency_issues: list[ReviewFinding],
    section_texts: dict[str, str],
    data: dict[str, Any],
    expose_values: bool,
) -> list[ReviewFinding]:
    line_by_field: dict[str, tuple[str, str]] = {}
    for text in section_texts.values():
        title, *lines = text.splitlines()
        for line in lines:
            for field_id in FIELD_MARKER_PATTERN.findall(line):
                line_by_field.setdefault(field_id, (title, line.strip()[:MAX_LINE_CHARACTERS]))

    reviewed = [d for d in decisions if d.status in REVIEWED_STATUSES and not is_continuation(d)]
    if not reviewed:
        return []
    rows = []
    for decision in reviewed:
        title, line = line_by_field.get(decision.field_id, ("?", ""))
        start = f"{decision.field_id} | {title} | entity {decision.entity} | role {decision.role} "
        start += f"| attribute {decision.attribute}"
        if decision.mapping is None:
            rows.append(
                f"{start} | not filled ({decision.status}): {decision.reason} | line: {line}"
            )
            continue
        mapping = decision.mapping
        arguments = " ".join(
            f"{name}={getattr(mapping, name)!r}"
            for name in TRANSFORMATION_ARGUMENTS
            if getattr(mapping, name) is not None
        )
        value = str(resolve_value(mapping, data))
        if not expose_values:
            value = mask_value(value)
        rows.append(
            f"{start} | key '{mapping.source_key}' | {mapping.transformation} {arguments} "
            f"| writes {value!r} | line: {line}"
        )
    used_keys = {d.mapping.source_key for d in decisions if d.mapping is not None}
    issue_lines = [
        f"- {', '.join(issue.field_ids)}: {issue.problem}" for issue in consistency_issues
    ]
    message = build_review_message(rows, issue_lines, [key for key in data if key not in used_keys])

    raw_output = chat_model.with_structured_output(ReviewOutput).invoke(
        [SystemMessage(content=REVIEW_SYSTEM_PROMPT), HumanMessage(content=message)]
    )
    reviewed_ids = {decision.field_id for decision in reviewed}
    findings = []
    for finding in ReviewOutput.model_validate(raw_output).findings:
        field_ids = [
            field_id for field_id in dict.fromkeys(finding.field_ids) if field_id in reviewed_ids
        ]
        if field_ids:
            findings.append(finding.model_copy(update={"field_ids": field_ids}))
    return findings


def select_flagged_fields(
    findings: list[ReviewFinding], logical_fields: list[LogicalField]
) -> list[str]:
    logical_by_field = {field_id: item for item in logical_fields for field_id in item.field_ids}
    flagged: list[str] = []
    for finding in findings:
        for field_id in finding.field_ids:
            logical_id = logical_by_field[field_id].logical_id
            if logical_id not in flagged and len(flagged) < MAX_CORRECTED_FIELDS:
                flagged.append(logical_id)
    return flagged


def build_feedback(
    findings: list[ReviewFinding],
    decisions: list[FormFieldDecision],
    logical_fields: list[LogicalField],
    logical_ids: list[str],
) -> str:
    logical_by_field = {field_id: item for item in logical_fields for field_id in item.field_ids}
    lines = [CORRECTION_NOTE, "Review findings:"]
    for finding in findings:
        if any(
            logical_by_field[field_id].logical_id in logical_ids for field_id in finding.field_ids
        ):
            lines.append(
                f"- {', '.join(finding.field_ids)}: {finding.problem} "
                f"Suggestion: {finding.suggestion}"
            )
    target_ids = {
        field_id
        for item in logical_fields
        if item.logical_id in logical_ids
        for field_id in item.field_ids
    }
    lines.append("Previous decisions:")
    for decision in decisions:
        if decision.field_id not in target_ids:
            continue
        line = f"- {decision.field_id}: {decision.status}"
        if decision.mapping is not None:
            arguments = " ".join(
                f"{name}={getattr(decision.mapping, name)!r}"
                for name in TRANSFORMATION_ARGUMENTS
                if getattr(decision.mapping, name) is not None
            )
            line += f", key {decision.mapping.source_key!r}, {decision.mapping.transformation}"
            line += f" {arguments}".rstrip()
        lines.append(f"{line}. Reason: {decision.reason}")
    return "\n".join(lines)
