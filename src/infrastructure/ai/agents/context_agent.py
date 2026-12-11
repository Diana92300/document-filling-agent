import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.infrastructure.ai.llm import api_error, call_with_retry
from src.infrastructure.ai.prompts import CONTEXT_SYSTEM_PROMPT, build_context_message
from src.infrastructure.ai.schemas import FormContext, normalize_categories


def keep_section_texts(values: dict[str, str], field_ids: set[str]) -> dict[str, str]:
    kept = {}
    for field_id, text in values.items():
        if field_id.strip() in field_ids and text.strip() != "":
            kept[field_id.strip()] = text.strip()
    return kept


def understand_sections(
    chat_model: BaseChatModel,
    section_texts: dict[str, str],
    section_field_ids: dict[str, set[str]],
    max_concurrency: int,
    max_attempts: int = 1,
    save_context=None,
) -> tuple[dict[str, FormContext], list[str]]:
    section_ids = list(section_texts)
    requests = [
        [
            SystemMessage(content=CONTEXT_SYSTEM_PROMPT),
            HumanMessage(content=build_context_message(text)),
        ]
        for text in section_texts.values()
    ]
    started = time.perf_counter()
    model = chat_model.with_structured_output(FormContext)

    def read_section(item):
        section_id, messages = item
        try:
            output = call_with_retry(lambda: model.invoke(messages), max_attempts)
            context = FormContext.model_validate(output)
        except ValidationError as error:
            issue = error.errors(include_input=False, include_context=False)[0]
            attribute = next(iter(issue["loc"]), "response")
            if attribute not in FormContext.model_fields:
                attribute = "response"
            return section_id, None, f"context {section_id}: invalid {attribute} ({issue['type']})"
        except Exception as error:
            return section_id, None, f"context {section_id}: {api_error(error)[0]}"
        field_ids = section_field_ids[section_id]
        context.field_meanings = keep_section_texts(context.field_meanings, field_ids)
        context.field_entities = keep_section_texts(context.field_entities, field_ids)
        context.field_roles = keep_section_texts(context.field_roles, field_ids)
        categories = {}
        unknown_labels = set()
        for field_id, labels in context.field_categories.items():
            if field_id.strip() not in field_ids:
                continue
            for label in labels:
                if not normalize_categories([label]):
                    unknown_labels.add(label.strip()[:40])
            normalized = normalize_categories(labels)
            if normalized:
                categories[field_id.strip()] = normalized
        context.field_categories = categories
        print(
            f"[context] {section_id}: meanings={len(context.field_meanings)} "
            f"categories={len(categories)} entities={len(context.field_entities)} "
            f"roles={len(context.field_roles)} unknown_labels={sorted(unknown_labels)[:10]}",
            flush=True,
        )
        if save_context is not None:
            save_context(section_id, context)
        return section_id, context, ""

    contexts = {}
    problems = []
    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        for section_id, context, problem in pool.map(
            read_section, zip(section_ids, requests, strict=True)
        ):
            if problem:
                problems.append(problem)
            else:
                contexts[section_id] = context
    print(
        f"[context] {len(contexts)}/{len(section_ids)} sections understood in "
        f"{time.perf_counter() - started:.1f}s" + (f"; errors: {problems}" if problems else ""),
        flush=True,
    )
    return contexts, problems
