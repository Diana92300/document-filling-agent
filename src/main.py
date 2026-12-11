import argparse
import json
import sys
from pathlib import Path

from src.application.services.document_service import AI_DISCOVERY, process_document
from src.config import get_settings
from src.domain.exceptions import DocumentFillerError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fill a DOCX template from a JSON file.")
    parser.add_argument("template", type=Path, help="the DOCX template (never modified)")
    parser.add_argument("data", type=Path, help="the JSON file with the values")
    parser.add_argument("--output-dir", type=Path, help="where the filled <name>.docx is written")
    parser.add_argument(
        "--no-replay",
        action="store_true",
        help="experimental: map with the AI, without reading or storing a plan",
    )
    parser.add_argument(
        "--expose-values",
        action="store_true",
        help="show JSON values to the model (only for data you may send to the provider)",
    )
    parser.add_argument(
        "--report", action="store_true", help="also write <name>.report.json with the details"
    )
    arguments = parser.parse_args(argv)

    settings = get_settings()
    output_dir = arguments.output_dir or Path(settings.output_dir)
    try:
        report = process_document(
            arguments.template,
            arguments.data,
            output_dir,
            settings,
            use_replay=not arguments.no_replay,
            expose_values=arguments.expose_values or settings.expose_data_values,
        )
    except DocumentFillerError as error:
        print(f"Failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(f"Mode: {report['mode']} ({report['replay_note']})")
    print(f"Output: {report['output'] or 'none: the execution is technically incomplete'}")
    print(f"Outcomes: {report['outcome_counts']}")
    print(f"Mappings: {report['saved_mappings']}")
    print(f"Time: {report['seconds']['total']} s")
    if arguments.report:
        report_path = output_dir / f"{arguments.template.stem}.report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Report: {report_path}")
    if not report["review"]["complete"]:
        print("The execution is technically incomplete: no DOCX was written and no plan was saved.")
        if report["mode"] == AI_DISCOVERY:
            print("Run the same command again to resume from the saved progress.")
        return 2
    if not report["review"]["approved"]:
        issues = len(report["review"]["open_findings"])
        print(f"The review found {issues} open issues: use --report to see them.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
