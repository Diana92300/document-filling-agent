import json
import operator
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from src.domain.exceptions import MappingValidationError
from src.domain.models.catalog import DataCatalogEntry
from src.domain.models.document import ParsedDocument
from src.domain.models.field import DetectedField, LogicalField
from src.domain.models.section import DocumentSection
from src.infrastructure.ai.agents.context_agent import understand_sections
from src.infrastructure.ai.agents.data_helper import make_search_tool
from src.infrastructure.ai.agents.mapping_agent import (
    build_section_texts,
    make_layout_decisions,
    map_logical_group,
    plan_mapping_groups,
)
from src.infrastructure.ai.agents.review_agent import (
    build_feedback,
    find_consistency_issues,
    review_decisions,
    select_flagged_fields,
)
from src.infrastructure.ai.catalog import build_catalog
from src.infrastructure.ai.llm import api_error, call_with_retry
from src.infrastructure.ai.schemas import (
    FormContext,
    FormDecisionStatus,
    FormFieldDecision,
    ReviewFinding,
)
from src.infrastructure.documents.field_groups import prepare_logical_fields
from src.infrastructure.documents.segmenter import segment_document
from src.infrastructure.persistence.checkpoints import save_progress
from src.infrastructure.persistence.fingerprints import sha256_text


@dataclass
class MappingContext:
    chat_model: BaseChatModel
    max_attempts: int
    max_concurrency: int
    expose_values: bool
    progress_dir: Path | None = None
    search_data: BaseTool | None = None
    stage_started: float = field(default_factory=time.perf_counter)
    stage_seconds: dict[str, float] = field(default_factory=dict)
    completed_groups: list[str] = field(default_factory=list)


def finish_stage(context: MappingContext, stage: str) -> None:
    now = time.perf_counter()
    context.stage_seconds[stage] = round(now - context.stage_started, 1)
    context.stage_started = now
    print(f"[{stage}] done in {context.stage_seconds[stage]}s", flush=True)


class MappingState(TypedDict, total=False):
    document: ParsedDocument
    fields: list[DetectedField]
    data: dict[str, Any]
    sections: list[DocumentSection]
    logical_fields: list[LogicalField]
    catalog: list[DataCatalogEntry]
    section_texts: dict[str, str]
    groups: list[dict]
    group: dict
    contexts: dict[str, FormContext]
    mapped: Annotated[list[FormFieldDecision], operator.add]
    corrections: Annotated[list[FormFieldDecision], operator.add]
    correction_groups: list[dict]
    review_round: int
    problems: Annotated[list[str], operator.add]
    decisions: list[FormFieldDecision]
    review: dict
    report: dict


def load_saved_decisions(
    directory: Path | None, logical_ids: list[str]
) -> tuple[list[FormFieldDecision], list[str]]:
    saved = []
    pending = []
    for logical_id in logical_ids:
        path = directory / f"{logical_id}.json" if directory else None
        if path and path.exists():
            for item in json.loads(path.read_text()):
                saved.append(FormFieldDecision.model_validate(item))
        else:
            pending.append(logical_id)
    return saved, pending


def prepare(state: MappingState, runtime: Runtime[MappingContext]) -> dict:
    sections = segment_document(state["document"], state["fields"])
    logical_fields = prepare_logical_fields(state["document"], state["fields"])
    groups = plan_mapping_groups(sections, logical_fields, state["fields"])
    mapped = make_layout_decisions(logical_fields)
    for group in groups:
        saved, group["logical_ids"] = load_saved_decisions(
            runtime.context.progress_dir, group["logical_ids"]
        )
        mapped.extend(saved)
    groups = [group for group in groups if group["logical_ids"]]
    finish_stage(runtime.context, "prepare")
    print(
        f"[context] reading {len(sections)} sections, then {len(groups)} mapping groups", flush=True
    )
    return {
        "sections": sections,
        "logical_fields": logical_fields,
        "section_texts": build_section_texts(
            state["document"], sections, state["fields"], logical_fields
        ),
        "groups": groups,
        "mapped": mapped,
    }


def understand_forms(state: MappingState, runtime: Runtime[MappingContext]) -> dict:
    section_field_ids = {
        section.section_id: set(section.field_ids) for section in state["sections"]
    }
    directory = runtime.context.progress_dir
    cached = {}
    if directory is not None:
        for section_id in state["section_texts"]:
            path = directory / f"categorized-context-{section_id}.json"
            if path.exists():
                cached[section_id] = FormContext.model_validate_json(path.read_bytes())
    needed = {group["section_id"] for group in state["groups"]}
    pending = {
        key: text
        for key, text in state["section_texts"].items()
        if key in needed and key not in cached
    }
    if not pending:
        finish_stage(runtime.context, "context")
        return {"contexts": cached, "problems": []}
    contexts, _ = understand_sections(
        runtime.context.chat_model,
        pending,
        section_field_ids,
        runtime.context.max_concurrency,
        runtime.context.max_attempts,
        (lambda key, ctx: save_progress(directory, f"categorized-context-{key}", ctx.model_dump()))
        if directory
        else None,
    )
    finish_stage(runtime.context, "context")
    return {"contexts": cached | contexts}


def send_groups(state: MappingState) -> list[Send] | str:
    if not state["groups"]:
        return "review"
    return [Send("map_group", {**state, "group": group}) for group in state["groups"]]


def map_group(state: MappingState, runtime: Runtime[MappingContext]) -> dict:
    group = state["group"]
    target_fields = {
        field_id
        for item in state["logical_fields"]
        if item.logical_id in group["logical_ids"]
        for field_id in item.field_ids
    }
    notes = ""
    context = state["contexts"].get(group["section_id"])
    if context:
        meaning_lines = [
            f"- {key}: {value}"
            for key, value in context.field_meanings.items()
            if key in target_fields
        ]
        notes = "\n".join([f"Form purpose: {context.purpose}", *meaning_lines])
    feedback = group.get("feedback", "")
    if feedback:
        notes = f"{notes}\n{feedback}".strip()
    directory = runtime.context.progress_dir
    if directory and feedback:
        directory = directory / group["checkpoints"]
    decisions = map_logical_group(
        runtime.context.chat_model,
        state["document"],
        state["section_texts"][group["section_id"]],
        state["fields"],
        state["logical_fields"],
        group["logical_ids"],
        state["data"],
        state["catalog"],
        runtime.context.max_attempts,
        notes,
        (
            lambda key, items: save_progress(
                directory, key, [d.model_dump(mode="json") for d in items]
            )
        )
        if directory
        else None,
        runtime.context.search_data,
        context,
    )
    kind = "correction" if feedback else "group"
    total = len(state["correction_groups"] if feedback else state["groups"])
    runtime.context.completed_groups.append(kind)
    print(
        f"[mapping] {kind} {runtime.context.completed_groups.count(kind)}/{total} done "
        f"({group['section_id']}, {len(group['logical_ids'])} fields)",
        flush=True,
    )
    if feedback:
        return {"corrections": decisions}
    return {"mapped": decisions}


def apply_corrections(
    decisions: list[FormFieldDecision], corrections: list[FormFieldDecision]
) -> tuple[list[FormFieldDecision], list[str]]:
    # A correction without a valid decision keeps the earlier decision.
    valid = {}
    for decision in corrections:
        if decision.status not in (FormDecisionStatus.MISSING_DECISION, FormDecisionStatus.FAILED):
            valid[decision.field_id] = decision
    corrected = [valid.get(decision.field_id, decision) for decision in decisions]
    changed_ids = [
        new.field_id for old, new in zip(decisions, corrected, strict=True) if new != old
    ]
    return corrected, changed_ids


def review(state: MappingState, runtime: Runtime[MappingContext]) -> dict:
    # Round 1 reviews the first decisions and sends flagged fields back to the Mapping Agent.
    # Round 2 reviews the corrected decisions; what it still finds stays open.
    review_round = state.get("review_round", 0) + 1
    finish_stage(runtime.context, "mapping" if review_round == 1 else "correction")
    if review_round == 1:
        decisions = sorted(state["mapped"], key=lambda decision: decision.field_id)
        first_findings = []
        corrected_ids = []
    else:
        decisions, corrected_ids = apply_corrections(
            state["decisions"], state.get("corrections", [])
        )
        first_findings = state["review"]["first_findings"]
    result = {
        "decisions": decisions,
        "review_round": review_round,
        "correction_groups": [],
        "review": {
            "first_findings": first_findings,
            "findings": [],
            "corrected_field_ids": corrected_ids,
        },
    }
    if state.get("problems") or any(item.status == FormDecisionStatus.FAILED for item in decisions):
        return result

    directory = runtime.context.progress_dir
    review_key = sha256_text(json.dumps([item.model_dump() for item in decisions], sort_keys=True))
    path = directory / f"review-{review_key}.json" if directory else None
    try:
        if path and path.exists():
            findings = [ReviewFinding.model_validate(item) for item in json.loads(path.read_text())]
        else:
            findings = call_with_retry(
                lambda: review_decisions(
                    runtime.context.chat_model,
                    decisions,
                    find_consistency_issues(decisions),
                    state["section_texts"],
                    state["data"],
                    runtime.context.expose_values,
                ),
                runtime.context.max_attempts,
            )
            if directory:
                save_progress(
                    directory, f"review-{review_key}", [item.model_dump() for item in findings]
                )
    except Exception as error:
        print(f"[review] failed: {api_error(error)[0]}", flush=True)
        finish_stage(runtime.context, "review")
        return {**result, "problems": [f"review: {api_error(error)[0]}"]}

    result["review"]["findings"] = findings
    if review_round == 1:
        result["review"]["first_findings"] = findings
        flagged = select_flagged_fields(findings, state["logical_fields"])
        flagged_fields = [item for item in state["logical_fields"] if item.logical_id in flagged]
        groups = plan_mapping_groups(state["sections"], flagged_fields, state["fields"])
        checkpoints = f"corrections-{review_key}"
        saved = []
        for group in groups:
            group["feedback"] = build_feedback(
                findings, decisions, state["logical_fields"], group["logical_ids"]
            )
            group["checkpoints"] = checkpoints
            group_saved, group["logical_ids"] = load_saved_decisions(
                directory / checkpoints if directory else None, group["logical_ids"]
            )
            saved.extend(group_saved)
        result["correction_groups"] = [group for group in groups if group["logical_ids"]]
        result["corrections"] = saved
    print(
        f"[review] round {review_round}: {len(findings)} findings, "
        f"{len(corrected_ids)} fields corrected",
        flush=True,
    )
    finish_stage(runtime.context, "review")
    return result


def route_review(state: MappingState) -> list[Send] | str:
    if state["review_round"] == 1 and state["review"]["findings"]:
        if state["correction_groups"]:
            return [
                Send("map_group", {**state, "group": group}) for group in state["correction_groups"]
            ]
        return "review"
    return "finalize"


def finalize(state: MappingState, runtime: Runtime[MappingContext]) -> dict:
    decisions_by_id = {decision.field_id: decision for decision in state["decisions"]}
    if len(decisions_by_id) != len(state["decisions"]) or set(decisions_by_id) != {
        field.field_id for field in state["fields"]
    }:
        raise MappingValidationError("Every detected field needs exactly one decision")
    decisions = [decisions_by_id[field.field_id] for field in state["fields"]]

    open_findings = state["review"]["findings"] + find_consistency_issues(decisions)
    undecided_ids = [
        decision.field_id
        for decision in decisions
        if decision.status in (FormDecisionStatus.MISSING_DECISION, FormDecisionStatus.FAILED)
    ]
    problems = state.get("problems", [])
    complete = not undecided_ids and not problems
    report = {
        "complete": complete,
        "approved": complete and not open_findings,
        "review_findings": [finding.model_dump() for finding in state["review"]["first_findings"]],
        "corrected_field_ids": sorted(state["review"]["corrected_field_ids"]),
        "open_findings": [finding.model_dump() for finding in open_findings],
        "undecided_field_ids": undecided_ids,
        "problems": problems,
        "stage_seconds": runtime.context.stage_seconds,
    }
    return {"decisions": decisions, "report": report}


def build_mapping_graph():
    builder = StateGraph(MappingState, context_schema=MappingContext)
    builder.add_node("prepare", prepare)
    builder.add_node("understand_forms", understand_forms)
    builder.add_node("map_group", map_group)
    builder.add_node("review", review)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "understand_forms")
    builder.add_conditional_edges("understand_forms", send_groups, ["map_group", "review"])
    builder.add_edge("map_group", "review")
    builder.add_conditional_edges("review", route_review, ["map_group", "review", "finalize"])
    builder.add_edge("finalize", END)
    return builder.compile()


def map_document(
    chat_model: BaseChatModel,
    document: ParsedDocument,
    fields: list[DetectedField],
    data: dict[str, Any],
    max_concurrency: int,
    max_attempts: int,
    expose_values: bool,
    progress_dir: Path | None = None,
) -> MappingState:
    context = MappingContext(chat_model, max_attempts, max_concurrency, expose_values, progress_dir)
    catalog = build_catalog(data, expose_values)
    context.search_data = make_search_tool(chat_model, catalog, max_attempts, progress_dir)
    return build_mapping_graph().invoke(
        {"document": document, "fields": fields, "data": data, "catalog": catalog},
        context=context,
        config={"max_concurrency": max_concurrency},
    )
