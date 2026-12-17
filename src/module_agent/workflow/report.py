"""Render persisted per-paper verification results as portable Markdown."""

import re
from html import escape
from urllib.parse import quote, urlsplit

from module_agent.code.domain.artifact import (
    CodeArtifact,
    CodeArtifactOrigin,
    CodeArtifactStatus,
    RepositoryAbstentionReason,
)
from module_agent.code.domain.request import CodePaperInput
from module_agent.shared.redaction import redact_sensitive_text
from module_agent.validation.domain.report import ValidationCheckStatus, ValidationReport


def _text(value: str) -> str:
    """Keep external text within a single Markdown line."""
    plain = " ".join(redact_sensitive_text(value).split())
    return escape(re.sub(r"([\\_*`\[\]#!])", r"\\\1", plain), quote=False)


def _url(value: str) -> str:
    redacted = redact_sensitive_text(value)
    try:
        parts = urlsplit(redacted)
    except ValueError:
        return _text(redacted)
    if parts.scheme in {"https", "http"} and parts.hostname:
        return "<" + quote(redacted, safe=":/?#[]@!$&'()*+,;=%-._~") + ">"
    return _text(redacted)


def render_verification_report_markdown(
    paper: CodePaperInput,
    artifact: CodeArtifact,
    report: ValidationReport,
) -> str:
    """Describe the evidence, pinned checkout and recorded checks for one paper."""
    if paper.paper_id != artifact.paper_id or paper.paper_id != report.paper_id:
        raise ValueError("Paper, artifact and validation report must refer to the same paper")

    lines = [
        "# Paper verification report",
        "",
        "## Paper",
        "",
        f"- **Title** · {_text(paper.title)}",
        f"- **Authors** · {_text(', '.join(paper.authors)) or 'Unavailable'}",
        f"- **DOI** · {_text(paper.doi) if paper.doi else 'Unavailable'}",
        f"- **Paper ID** · {paper.paper_id}",
        f"- **Workflow run** · {report.literature_run_id}",
    ]
    if paper.landing_page_url:
        lines.append(f"- **Landing page** · {_url(paper.landing_page_url)}")
    if paper.pdf_url:
        lines.append(f"- **PDF** · {_url(paper.pdf_url)}")
    lines.extend(
        f"- **Supplementary material** · {_url(url)}" for url in paper.supplementary_urls
    )

    lines.extend(
        ["", "## Repository", "", f"- **Artifact status** · {artifact.status.value}"]
    )
    unverified: list[str] = []
    if artifact.status is CodeArtifactStatus.REPRODUCTION_BLOCKED:
        if artifact.repository_url:
            lines.append(
                f"- **Recommended repository** · {_url(str(artifact.repository_url))}"
            )
        elif artifact.best_candidate_url:
            lines.append(
                f"- **Reference only** · {_url(str(artifact.best_candidate_url))}"
            )
        lines.append(
            f"- **Reproduction blocked** · {_text(artifact.reproduction_blocker or '')}"
        )
        unverified.append("Repository checkout and pinned commit SHA.")
    elif artifact.status is CodeArtifactStatus.REPOSITORY_READY:
        lines.extend(
            [
                f"- **Repository URL** · {_url(str(artifact.repository_url))}",
                f"- **Pinned commit SHA** · {artifact.commit_sha}",
                f"- **Origin** · {artifact.origin.value}",
            ]
        )
        if artifact.origin in {
            CodeArtifactOrigin.THIRD_PARTY,
            CodeArtifactOrigin.UNKNOWN,
        }:
            unverified.append("Official or author ownership of the repository.")
    else:
        reason = artifact.abstention_reason
        if reason is RepositoryAbstentionReason.INSUFFICIENT_EVIDENCE:
            explanation = (
                "Repository ownership or task suitability needs manual review."
                if artifact.discovery_audit
                else "No candidate met the confidence threshold."
            )
        elif reason is RepositoryAbstentionReason.TASK_UNSUPPORTED:
            explanation = "The identified repository does not establish support for the requested task."
        elif reason is RepositoryAbstentionReason.FETCH_FAILED:
            explanation = "Git could not fetch any trusted candidate."
        else:
            explanation = artifact.error or "No reason was recorded for this artifact."
        label = reason.value if reason is not None else "unavailable"
        lines.append(f"- **Abstention reason** · {label}. {_text(explanation)}")
        if artifact.best_candidate_url:
            lines.append(
                f"- **Best candidate URL** · {_url(str(artifact.best_candidate_url))}"
            )
        unverified.append("Repository checkout and pinned commit SHA.")
    if not artifact.discovery_audit and (
        artifact.repository_url or artifact.best_candidate_url or artifact.evidence
    ):
        lines.append(f"- **Repository confidence** · {artifact.confidence:g}")

    lines.extend(["", "## Evidence", ""])
    for evidence in artifact.evidence:
        source = f" {_url(str(evidence.source_url))}" if evidence.source_url else ""
        weight = "" if artifact.discovery_audit else f" (weight {evidence.weight:g})"
        lines.append(
            f"- **{evidence.evidence_type.value}**{weight} · "
            f"{_text(evidence.description)}{source}"
        )
    if not artifact.evidence:
        lines.append("- No repository evidence recorded.")

    if audit := artifact.discovery_audit:
        lines.extend(
            ["", "## Repository discovery", "", f"- Decision · {audit.decision}"]
        )
        if assessment := audit.assessment:
            lines.extend(
                [
                    f"- Assessed repository · {_text(audit.assessed_repository or '')}",
                    f"- Ownership · {assessment.ownership.value}",
                    f"- Contents · {assessment.implementation_type}",
                    f"- Supports requested task (model assessment) · {assessment.supports_requested_reproduction}",
                ]
            )
        if audit.reason:
            lines.append(f"- Rationale · {_text(audit.reason)}")
        lines.extend(f"- Source · {_url(source)}" for source in audit.sources)
        lines.extend(f"- Step · {_text(event)}" for event in audit.events)
        lines.extend(f"- Issue · {_text(issue)}" for issue in audit.issues)
    if artifact.evidence_harness_trace:
        lines.extend(["", "## Evidence-gap search", ""])
        for record in artifact.evidence_harness_trace:
            lines.extend(
                [
                    f"- **Step {record.step}** · {_text(record.action)}",
                    f"  - Query · {_text(record.query)}",
                    f"  - New candidates · {record.new_candidates}",
                    f"  - Best confidence · {record.best_confidence:g}",
                ]
            )
            if record.stopped_reason:
                lines.append(f"  - Stop reason · {_text(record.stopped_reason)}")

    lines.extend(
        [
            "",
            "## Validation checks",
            "",
            f"- **Result** · {report.status.value}",
            f"- **Mode** · {report.mode.value}",
            f"- **Artifact code executed** · {'yes' if report.code_executed else 'no'}",
            "",
        ]
    )
    for check in report.checks:
        summary = _text(check.summary)
        check_label = f"**{check.kind.value} — {check.status.value}**"
        lines.append(f"- {check_label} · {summary}")
        if check.command:
            lines.append(f"  - Command · {_text(check.command)}")
        if check.exit_code is not None:
            lines.append(f"  - Exit code · {check.exit_code}")
        if check.status is not ValidationCheckStatus.PASSED:
            unverified.append(f"{check_label} · {summary}")
    if not report.code_executed:
        unverified.append("Runtime behavior of the artifact.")
    if artifact.reproduction_plan is not None:
        unverified.extend(_text(question) for question in artifact.reproduction_plan.open_questions)
    unverified.append("Full reproduction of the paper's reported experimental results.")
    lines.extend(["", "## Unverified items", "", *(f"- {item}" for item in unverified)])

    diagnostics = list(
        dict.fromkeys(
            item
            for item in (artifact.error, report.error, *artifact.warnings, *report.warnings)
            if item
        )
    )
    if diagnostics:
        lines.extend(["", "## Warnings and errors", "", *(f"- {_text(item)}" for item in diagnostics)])

    if artifact.repair_history:
        lines.extend(["", "## Repair history", ""])
        for attempt in artifact.repair_history:
            outcome = "passed" if attempt.succeeded else "did not pass"
            lines.append(
                f"- **Round {attempt.round} — {outcome}** "
                f"(failure signature {_text(attempt.failure_signature)})"
            )
            if attempt.failed_checks:
                failed = _text(", ".join(attempt.failed_checks))
                lines.append(f"  - Checks prompting repair · {failed}")
            if attempt.stopped_reason:
                lines.append(f"  - Stop reason · {_text(attempt.stopped_reason)}")
            if attempt.error:
                lines.append(f"  - Error · {_text(attempt.error)}")

    return "\n".join(lines) + "\n"
