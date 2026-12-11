import json
import time
from pathlib import Path
from typing import Any

from src.application.services.mapping_service import build_replacements
from src.config import OPENAI_REASONING_EFFORT, Settings
from src.domain.exceptions import DocumentFillingError
from src.domain.models.field import DetectedField
from src.domain.models.mapping import (
    MAPPING_CONTRACT_VERSION,
    FieldMapping,
    FieldOutcome,
    MappingRecord,
)
from src.infrastructure.ai.prompts import PROMPT_VERSION
from src.infrastructure.ai.schemas import ReviewFinding
from src.infrastructure.documents.detector import detect_fields
from src.infrastructure.documents.filler import fill_document
from src.infrastructure.documents.parser import parse_document
from src.infrastructure.documents.validator import validate_document
from src.infrastructure.persistence.checkpoints import (
    get_checkpoint_dir,
    lock_checkpoints,
    remove_checkpoints,
)
from src.infrastructure.persistence.database import connect
from src.infrastructure.persistence.fingerprints import (
    fingerprint_data,
    fingerprint_fields,
    fingerprint_schema,
    fingerprint_template,
    sha256_text,
)
from src.infrastructure.persistence.repositories.mapping_plans import (
    Plan,
    check_plan,
    find_plan,
    save_plan,
)
from src.infrastructure.storage.json_loader import load_json

ENGINE_VERSION = "2"
EXACT_REPLAY = "exact_replay"
AI_DISCOVERY = "ai_discovery"
EXPERIMENTAL = "experimental_no_replay"


def build_record_header(
    template_path: Path, fields: list[DetectedField], data: dict[str, Any], model_name: str
) -> dict[str, str]:
    return {
        "contract_version": MAPPING_CONTRACT_VERSION,
        "engine_version": ENGINE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "model": model_name,
        "template_fingerprint": fingerprint_template(template_path),
        "fields_fingerprint": fingerprint_fields(fields),
        "schema_fingerprint": fingerprint_schema(data),
        "data_fingerprint": fingerprint_data(data),
    }


def build_inference_settings(settings: Settings) -> dict[str, Any]:
    return {
        "provider": "openai",
        "reasoning_effort": OPENAI_REASONING_EFFORT,
        "max_retries": settings.llm_max_retries,
    }


def get_review_status(discovery: dict) -> str | None:
    if not discovery["complete"]:
        return None
    return "approved" if discovery["approved"] else "needs_review"


def summarize_review(review_status: str | None, findings: list[dict]) -> dict:
    return {
        "complete": review_status is not None,
        "approved": review_status == "approved",
        "review_status": review_status,
        "open_findings": findings,
    }


def use_plan(plan: Plan, field_ids: list[str]) -> tuple[list[FieldMapping], dict, dict]:
    record, review_status, findings = plan
    check_plan(record, field_ids, review_status, findings)
    review = summarize_review(review_status, [item.model_dump() for item in findings])
    return record.mappings, dict(record.outcomes), review


def build_output_path(template_path: Path, output_dir: Path) -> Path:
    # contract.docx -> <output_dir>/contract.filled.docx
    output_name = template_path.stem + ".filled" + template_path.suffix
    return output_dir / output_name


def write_output(
    template_path: Path,
    output_dir: Path,
    fields: list[DetectedField],
    mappings: list[FieldMapping],
    data: dict[str, Any],
    review: dict,
) -> str | None:
    if not review["complete"]:
        return None
    output_path = build_output_path(template_path, output_dir)
    fill_document(template_path, output_path, build_replacements(fields, mappings, data))
    validate_document(template_path, output_path)
    return str(output_path)


def discover_mappings(
    settings: Settings,
    document,
    fields: list[DetectedField],
    data: dict[str, Any],
    expose_values: bool,
    chat_model=None,
    progress_dir=None,
) -> tuple[list[FieldMapping], dict[str, FieldOutcome], dict]:
    # Imported here so that a replay needs no AI libraries and no API key.
    from src.infrastructure.ai.llm import create_chat_model
    from src.infrastructure.ai.mapping_graph import map_document

    state = map_document(
        chat_model or create_chat_model(settings),
        document,
        fields,
        data,
        max_concurrency=settings.llm_max_concurrency,
        max_attempts=settings.llm_max_retries + 1,
        expose_values=expose_values,
        progress_dir=progress_dir,
    )
    decisions = state["decisions"]
    mappings = [decision.mapping for decision in decisions if decision.mapping is not None]
    outcomes = {
        decision.field_id: FieldOutcome(status=decision.status.value, reason=decision.reason)
        for decision in decisions
    }
    return mappings, outcomes, state["report"]


def process_document(
    template_path: Path,
    data_path: Path,
    output_dir: Path,
    settings: Settings,
    use_replay: bool = True,
    expose_values: bool = False,
    chat_model=None,
) -> dict:
    start = time.perf_counter()
    if build_output_path(template_path, output_dir).resolve() == template_path.resolve():
        raise DocumentFillingError("The output would overwrite the template: use another folder")
    data = load_json(data_path)
    document = parse_document(template_path)
    fields = detect_fields(document)
    header = build_record_header(template_path, fields, data, f"openai/{settings.openai_model}")
    inference_settings = build_inference_settings(settings)
    field_ids = [field.field_id for field in fields]
    output_dir.mkdir(parents=True, exist_ok=True)
    discovery = None

    if not use_replay:
        mode = EXPERIMENTAL
        note = "replay disabled: fresh AI run, not stored, outside the reproducibility guarantee"
        mappings, outcomes, discovery = discover_mappings(
            settings, document, fields, data, expose_values, chat_model
        )
        review = summarize_review(get_review_status(discovery), discovery["open_findings"])
        saved = "not saved: --no-replay"
        output = write_output(template_path, output_dir, fields, mappings, data, review)
    else:
        with connect(settings) as connection:
            plan = find_plan(connection, header, inference_settings, expose_values)
        if plan is not None:
            mode, note, saved = EXACT_REPLAY, "stored plan for these exact inputs", "already saved"
            mappings, outcomes, review = use_plan(plan, field_ids)
            output = write_output(template_path, output_dir, fields, mappings, data, review)
        else:
            mode, note = AI_DISCOVERY, "no stored plan for these exact inputs"
            progress_key = sha256_text(
                json.dumps([header, inference_settings, expose_values], sort_keys=True)
            )
            with lock_checkpoints(progress_key) as lock_file:
                mappings, outcomes, discovery = discover_mappings(
                    settings,
                    document,
                    fields,
                    data,
                    expose_values,
                    chat_model,
                    get_checkpoint_dir(progress_key),
                )
                review_status = get_review_status(discovery)
                if review_status is None:
                    review = summarize_review(None, discovery["open_findings"])
                    saved = "not saved: technically incomplete, run again to resume"
                    output = None
                else:
                    record = MappingRecord(mappings=mappings, outcomes=outcomes, **header)
                    findings = [
                        ReviewFinding.model_validate(item) for item in discovery["open_findings"]
                    ]
                    with connect(settings) as connection:
                        plan = save_plan(
                            connection,
                            record,
                            field_ids,
                            inference_settings,
                            expose_values,
                            review_status,
                            findings,
                        )
                    saved = "saved to PostgreSQL"
                    if plan[0] != record:
                        saved = "not saved: another run stored its plan first, that plan is used"
                    mappings, outcomes, review = use_plan(plan, field_ids)
                    output = write_output(template_path, output_dir, fields, mappings, data, review)
                    if not remove_checkpoints(lock_file, progress_key):
                        print("[checkpoints] kept: another run is still using them", flush=True)
    mapping_seconds = time.perf_counter() - start

    counts: dict[str, int] = {}
    for outcome in outcomes.values():
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    return {
        "mode": mode,
        "replay_note": note,
        "output": output,
        "fields": len(fields),
        "outcome_counts": dict(sorted(counts.items())),
        "saved_mappings": saved,
        "seconds": {
            "mapping": round(mapping_seconds, 3),
            "total": round(time.perf_counter() - start, 3),
        },
        "review": review,
        "discovery": discovery,
        "outcomes": {key: value.model_dump(mode="json") for key, value in outcomes.items()},
        "mappings": [mapping.model_dump(mode="json") for mapping in mappings],
    }
