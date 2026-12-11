import re
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from src.application.services.mapping_service import build_replacements
from src.domain.exceptions import MappingValidationError, TransformationError
from src.domain.models.catalog import DataCatalogEntry
from src.domain.models.document import ParsedDocument
from src.domain.models.field import DetectedField, LogicalField, LogicalFieldKind, PlaceholderKind
from src.domain.models.mapping import FieldMapping, TransformationKind
from src.domain.models.section import DocumentSection
from src.infrastructure.ai.llm import api_error, call_with_retry
from src.infrastructure.ai.prompts import (
    FORM_SYSTEM_PROMPT,
    build_group_message,
    format_catalog_line,
)
from src.infrastructure.ai.schemas import (
    FormDecisionStatus,
    FormFieldDecision,
    LogicalFieldDecision,
    LogicalMappingOutput,
)
from src.infrastructure.ai.section_context import build_section_text
from src.infrastructure.ai.tools import get_value_type, simplify_text

MAX_GROUP_FIELDS = 24
FIELD_MARKER_PATTERN = re.compile(r"\[\[([^\]\s]+)[^\]]*\]\]")
TRANSFORMATION_ARGUMENTS = (
    "separator",
    "part_index",
    "expected_option",
    "start_marker",
    "end_marker",
    "record_key",
)


def field_position(field: DetectedField) -> tuple[str, int, int]:
    return (field.location.xml_part, field.location.paragraph_index, field.location.start_offset)


def plan_mapping_groups(
    sections: list[DocumentSection],
    logical_fields: list[LogicalField],
    fields: list[DetectedField],
    max_group_fields: int = MAX_GROUP_FIELDS,
) -> list[dict]:
    fields_by_id = {field.field_id: field for field in fields}
    groups = []
    for section in sections:
        section_fields = sorted(
            (
                item
                for item in logical_fields
                if not item.layout_only and item.logical_id in section.field_ids
            ),
            key=lambda item: field_position(fields_by_id[item.logical_id]),
        )
        units: list[list[str]] = []
        previous_key = None
        for item in section_fields:
            unit_key = item.option_group or str(field_position(fields_by_id[item.logical_id])[:2])
            if unit_key == previous_key:
                units[-1].append(item.logical_id)
            else:
                units.append([item.logical_id])
            previous_key = unit_key

        section_groups: list[list[str]] = []
        for unit in units:
            if not section_groups or len(section_groups[-1]) + len(unit) > max_group_fields:
                section_groups.append([])
            section_groups[-1].extend(unit)
        groups.extend(
            {"section_id": section.section_id, "logical_ids": ids} for ids in section_groups
        )
    return groups


def build_section_texts(
    document: ParsedDocument,
    sections: list[DocumentSection],
    fields: list[DetectedField],
    logical_fields: list[LogicalField],
) -> dict[str, str]:
    fields_by_id = {field.field_id: field for field in fields}
    visible_fields = [
        fields_by_id[i] for item in logical_fields if not item.layout_only for i in item.field_ids
    ]
    labels: dict[str, str] = {}
    for item in logical_fields:
        if item.kind == LogicalFieldKind.DATE:
            for field_id, part in zip(item.field_ids, item.date_parts, strict=True):
                labels[field_id] = f"{item.logical_id} {part}"
        elif item.kind == LogicalFieldKind.CONTINUED:
            for field_id in item.field_ids[1:]:
                labels[field_id] = f"{item.logical_id} continued"
    visible_ids = {field.field_id for field in visible_fields}
    return {
        section.section_id: build_section_text(document, section, visible_fields, labels)
        for section in sections
        if visible_ids & set(section.field_ids)
    }


def describe_logical_field(logical_field: LogicalField, first_field: DetectedField) -> str:
    field_id = logical_field.logical_id
    kind = first_field.kind
    if logical_field.kind == LogicalFieldKind.DATE:
        line = f"- {field_id}: date written in parts ({', '.join(logical_field.date_parts)})"
    elif logical_field.kind == LogicalFieldKind.CONTINUED:
        line = f"- {field_id}: {kind} blank continued as [[{field_id} continued]] (one value)"
    elif kind == PlaceholderKind.CHECKBOX:
        line = f'- {field_id}: checkbox, option "{logical_field.option_text}"'
        if logical_field.option_group != "":
            line += f" (options listed together start at {logical_field.option_group})"
    elif kind == PlaceholderKind.TABLE_CELL:
        line = f"- {field_id}: empty table cell, {first_field.context}"
    elif kind == PlaceholderKind.RESERVED_SPACE:
        reason = first_field.context.split(";")[0].removeprefix("reason=")
        line = f"- {field_id}: reserved space ({reason})"
    else:
        line = f"- {field_id}: {kind} blank"
    if logical_field.label != "":
        line += f" | label: {logical_field.label}"
    return line


def make_layout_decisions(logical_fields: list[LogicalField]) -> list[FormFieldDecision]:
    return [
        FormFieldDecision(
            field_id=field_id, status=FormDecisionStatus.SKIP, reason=f"layout: {item.reason}"
        )
        for item in logical_fields
        if item.layout_only
        for field_id in item.field_ids
    ]


def expand_decision(
    decision: LogicalFieldDecision, logical_field: LogicalField, source_key: str | None
) -> list[FormFieldDecision]:
    common = {"entity": decision.entity, "role": decision.role, "attribute": decision.attribute}
    if decision.status != FormDecisionStatus.FILL:
        return [
            FormFieldDecision(
                field_id=field_id, status=decision.status, reason=decision.reason, **common
            )
            for field_id in logical_field.field_ids
        ]

    arguments = {
        name: getattr(decision, name)
        for name in TRANSFORMATION_ARGUMENTS
        if getattr(decision, name) is not None
    }
    decisions = []
    for position, field_id in enumerate(logical_field.field_ids):
        reason = decision.reason
        if logical_field.kind == LogicalFieldKind.DATE:
            part = logical_field.date_parts[position]
            mapping = FieldMapping(
                field_id=field_id, source_key=source_key, transformation=f"extract_{part}"
            )
        elif position == 0:
            mapping = FieldMapping(
                field_id=field_id,
                source_key=source_key,
                transformation=decision.transformation,
                **arguments,
            )
        else:
            mapping = FieldMapping(
                field_id=field_id, source_key=source_key, transformation=TransformationKind.CLEAR
            )
            reason = f"continuation of {logical_field.logical_id}"
        decisions.append(
            FormFieldDecision(
                field_id=field_id,
                status=FormDecisionStatus.FILL,
                reason=reason,
                mapping=mapping,
                **common,
            )
        )
    return decisions


def get_tokens(text: str) -> list[str]:
    # "S.C." and "SC" are the same token.
    return re.findall(r"\w+|%", simplify_text(text).replace(".", ""))


def find_repetition(value: str, text_before: str, text_after: str) -> str:
    value_tokens = get_tokens(value)
    before_tokens = get_tokens(text_before)
    after_tokens = get_tokens(text_after)

    for size in range(min(len(value_tokens), len(after_tokens)), 0, -1):
        # One short token alone ("a", "si") is not enough, except the percent sign.
        if value_tokens[-size:] == after_tokens[:size] and (
            size > 1 or len(after_tokens[0]) > 1 or after_tokens[0] == "%"
        ):
            repeated = " ".join(after_tokens[:size])
            return f"the value ends with {repeated!r}, already written after the blank"

    for size in range(min(len(value_tokens), len(before_tokens)), 0, -1):
        if before_tokens[-size:] == value_tokens[:size] and (size > 1 or len(value_tokens[0]) > 1):
            repeated = " ".join(value_tokens[:size])
            return f"the value starts with {repeated!r}, already written before the blank"
    return ""


def check_logical_decision(
    decision: LogicalFieldDecision,
    logical_field: LogicalField,
    fields_by_id: dict[str, DetectedField],
    paragraph_texts: dict[tuple[str, int], str],
    data: dict[str, Any],
    key_by_id: dict[str, str],
    check_repetition: bool,
) -> tuple[list[FormFieldDecision], str]:
    if decision.status != FormDecisionStatus.FILL:
        return expand_decision(decision, logical_field, None), ""
    if decision.key_id not in key_by_id:
        return [], f"unknown key ID {decision.key_id!r}"
    if decision.transformation is None:
        return [], "fill without a transformation"
    if decision.transformation == TransformationKind.CLEAR:
        return [], "clear is not a valid choice: choose skip instead"
    if (
        logical_field.kind == LogicalFieldKind.DATE
        and decision.transformation != TransformationKind.IDENTITY
    ):
        return [], "a date field needs the whole date key with transformation identity"

    source_key = key_by_id[decision.key_id]
    value_type = get_value_type(data.get(source_key))
    if decision.transformation == TransformationKind.IDENTITY and value_type not in (
        "string",
        "number",
    ):
        return [], f"identity cannot copy a {value_type}: use list_item or record_value"

    try:
        physical_decisions = expand_decision(decision, logical_field, source_key)
        replacements = build_replacements(
            [fields_by_id[item.field_id] for item in physical_decisions],
            [item.mapping for item in physical_decisions],
            data,
        )
    except ValidationError:
        return [], "invalid transformation arguments"
    except (MappingValidationError, TransformationError) as error:
        return [], str(error)

    value = replacements[0][1]
    if not isinstance(value, str):
        return physical_decisions, ""
    if value.strip() == "":
        return [], "the transformation gives an empty value"
    if check_repetition:
        first = fields_by_id[logical_field.field_ids[0]].location
        last = fields_by_id[logical_field.field_ids[-1]].location
        text_before = paragraph_texts.get((first.xml_part, first.paragraph_index), "")[
            : first.start_offset
        ]
        text_after = paragraph_texts.get((last.xml_part, last.paragraph_index), "")[
            last.end_offset :
        ]
        problem = find_repetition(value, text_before, text_after)
        if problem != "":
            return [], problem + " (keep this key only if no transformation avoids it)"
    return physical_decisions, ""


def find_output(reply) -> dict:
    for call in reply.tool_calls:
        if call["name"] == "LogicalMappingOutput":
            return call["args"]
    return {}


def search_or_decide(chat_model, search_data, messages, pending, key_by_id, max_attempts, title):
    messages.append(
        HumanMessage(
            content=(
                "Call LogicalMappingOutput with your decisions. If a field needs a key that is "
                "not shown, first call search_data once, with one query per such field."
            )
        )
    )
    tools = [search_data, LogicalMappingOutput]
    chooser = chat_model.bind_tools(tools, tool_choice="any")
    reply = call_with_retry(lambda messages=messages: chooser.invoke(messages), max_attempts)
    output = find_output(reply)
    if output or not reply.tool_calls:
        print(f"[mapping] {title}: model answered without search_data", flush=True)
        return output
    messages.append(reply)
    for call in reply.tool_calls:
        result = {}
        if call["name"] == "search_data":
            print(
                f"[mapping] {title}: model invoked search_data with "
                f"{len(call['args'].get('queries', []))} queries",
                flush=True,
            )
            try:
                result = search_data.invoke(call["args"])
            except ValidationError:
                print(f"[mapping] {title}: invalid search_data arguments", flush=True)
        lines = []
        new_entries = {}
        for field_id, entries in result.items():
            if field_id not in pending:
                continue
            lines.append(f"{field_id}: " + ", ".join(entry.key_id for entry in entries))
            for entry in entries:
                if entry.key_id not in key_by_id:
                    new_entries[entry.key_id] = entry
        for entry in new_entries.values():
            key_by_id[entry.key_id] = entry.key
            lines.append(format_catalog_line(entry))
        messages.append(
            ToolMessage(content="\n".join(lines) or "No candidates.", tool_call_id=call["id"])
        )
    finisher = chat_model.bind_tools(tools, tool_choice="LogicalMappingOutput")
    reply = call_with_retry(lambda messages=messages: finisher.invoke(messages), max_attempts)
    return find_output(reply)


def map_logical_group(
    chat_model: BaseChatModel,
    document: ParsedDocument,
    section_text: str,
    fields: list[DetectedField],
    logical_fields: list[LogicalField],
    target_ids: list[str],
    data: dict[str, Any],
    catalog: list[DataCatalogEntry],
    max_attempts: int,
    notes: str = "",
    save_decision=None,
    search_data=None,
    context=None,
) -> list[FormFieldDecision]:
    # The first call shows each field's candidate keys; unresolved fields get the full catalog.
    fields_by_id = {field.field_id: field for field in fields}
    logical_by_id = {item.logical_id: item for item in logical_fields}
    paragraph_texts = {(p.xml_part, p.paragraph_index): p.text for p in document.paragraphs}
    title = section_text.splitlines()[0].removeprefix("Section ")
    candidates = {}
    if search_data is not None and len(catalog) > 1:
        queries = []
        for key in target_ids:
            label = logical_by_id[key].label
            query = {"field_id": key, "attribute": label}
            if context:
                query["categories"] = context.field_categories.get(key, [])
                query["entity"] = context.field_entities.get(key, "")
                query["role"] = context.field_roles.get(key, "")
                query["attribute"] = (context.field_meanings.get(key, "") + " " + label).strip()
            queries.append(query)
        print(
            f"[mapping] {title}: data helper prefetch for {len(queries)} fields, "
            f"context={'present' if context else 'absent'}",
            flush=True,
        )
        candidates = search_data.invoke({"queries": queries})
    shown_ids = set()
    for entries in candidates.values():
        for entry in entries:
            shown_ids.add(entry.key_id)
    restricted = 0 < len(shown_ids) < len(catalog)
    if candidates and not restricted:
        print(
            f"[mapping] {title}: {len(shown_ids)}/{len(catalog)} keys selected, full catalog used",
            flush=True,
        )
    catalog_entries = catalog
    if restricted:
        catalog_entries = [entry for entry in catalog if entry.key_id in shown_ids]
    structured_model = chat_model.with_structured_output(LogicalMappingOutput)

    accepted: dict[str, list[FormFieldDecision]] = {}
    problems: dict[str, str] = {}
    repetition_shown: set[str] = set()
    last_error = ""
    pending = list(target_ids)
    for attempt in range(max(max_attempts, 2 if restricted else 1)):
        if attempt:
            catalog_entries = catalog
        mode = "retry_full" if attempt else ("filtered" if restricted else "initial_full")
        key_by_id = {entry.key_id: entry.key for entry in catalog_entries}
        print(
            f"[mapping] {title}: {len(catalog_entries)}/{len(catalog)} catalog keys "
            f"for {len(pending)} fields; attempt={attempt + 1} "
            f"mode={mode} "
            f"model_search_available={restricted and not attempt}",
            flush=True,
        )
        retry_lines = [
            f"- {field_id}: {problems[field_id]}" for field_id in pending if field_id in problems
        ]
        call_notes = notes
        if retry_lines:
            call_notes += (
                "\nYour previous answer for these fields could not be used:\n"
                + "\n".join(retry_lines)
            )
        field_lines = []
        for field_id in pending:
            line = describe_logical_field(logical_by_id[field_id], fields_by_id[field_id])
            if restricted and attempt == 0:
                key_ids = [entry.key_id for entry in candidates.get(field_id, [])]
                line += " | candidates: " + (", ".join(key_ids) or "none")
            field_lines.append(line)
        message = build_group_message(
            section_text,
            field_lines,
            catalog_entries,
            call_notes.strip(),
        )
        messages = [SystemMessage(content=FORM_SYSTEM_PROMPT), HumanMessage(content=message)]
        started = time.perf_counter()
        try:
            if restricted and attempt == 0:
                raw_output = search_or_decide(
                    chat_model, search_data, messages, pending, key_by_id, max_attempts, title
                )
            else:
                raw_output = call_with_retry(
                    lambda messages=messages: structured_model.invoke(messages), max_attempts
                )
        except Exception as error:
            last_error, _ = api_error(error)
            break
        last_error = ""

        answers: dict[str, LogicalFieldDecision] = {}
        try:
            for decision in LogicalMappingOutput.model_validate(raw_output).decisions:
                answers.setdefault(decision.field_id, decision)
        except ValidationError:
            pass

        for field_id in pending:
            if field_id not in answers:
                problems[field_id] = "no decision was returned for this field"
                continue
            if len(key_by_id) < len(catalog) and answers[field_id].status in (
                FormDecisionStatus.MISSING_DATA,
                FormDecisionStatus.AMBIGUOUS,
            ):
                problems[field_id] = "Reconsider this field with the full catalog."
                continue
            physical, problem = check_logical_decision(
                answers[field_id],
                logical_by_id[field_id],
                fields_by_id,
                paragraph_texts,
                data,
                key_by_id,
                check_repetition=field_id not in repetition_shown,
            )
            if problem == "":
                if save_decision is not None:
                    save_decision(field_id, physical)
                accepted[field_id] = physical
            else:
                problems[field_id] = problem
                if "already written" in problem:
                    repetition_shown.add(field_id)
        pending = [field_id for field_id in target_ids if field_id not in accepted]
        print(
            f"[mapping] {title}: call {attempt + 1} took {time.perf_counter() - started:.1f}s, "
            f"{len(target_ids) - len(pending)}/{len(target_ids)} fields decided",
            flush=True,
        )
        if not pending:
            break

    result: list[FormFieldDecision] = []
    for field_id in target_ids:
        if field_id in accepted:
            result.extend(accepted[field_id])
            continue
        if last_error:
            status, reason = FormDecisionStatus.FAILED, f"technical: {last_error}"
        else:
            status, reason = (
                FormDecisionStatus.MISSING_DECISION,
                f"no valid decision: {problems[field_id]}",
            )
        result.extend(
            FormFieldDecision(field_id=physical_id, status=status, reason=reason)
            for physical_id in logical_by_id[field_id].field_ids
        )
    return result
