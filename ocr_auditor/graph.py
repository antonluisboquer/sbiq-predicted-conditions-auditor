"""
LangGraph wiring for the OCR Auditor:

    Fetch -> Judge -> Report

Kept as a straightforward linear graph rather than a ReAct/tool-calling
loop: this pipeline's control flow is fully deterministic end to end --
fetching OCR text is plain IO, and the only genuinely model-driven step is
the per-document judge call. A StateGraph still buys clean separation
between stages and a natural place to later add retries, parallel fan-out
per document, or a chunking fallback for oversized OCR text (spec
#audit-logic "Long-context handling") without restructuring callers.

NOTE: there is deliberately no "resolve" stage here. `AuditRequest` already
carries the exact `bucket`/`key` of the OCR artifact to fetch -- the caller
(predicted-conditions) is responsible for knowing where that is (it has its
own manifest access). See `contracts.py`'s module docstring, and
`scripts/manifest_to_audit_requests.py` for a dev/test-only helper that
derives `bucket`/`key` from an existing manifest.json + final_output.json
pair when you don't already have them handy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, TypedDict

from langgraph.graph import END, StateGraph

from .contracts import (
    AuditKey,
    AuditReport,
    AuditRequest,
    DocumentAuditResult,
    ReferenceDocument,
    SpecVerdict,
)
from .judge import DEFAULT_MODEL, judge_document
from .ocr_fetcher import OCRTextFetchError, OCRTextFetcher, OCRTextResult

logger = logging.getLogger(__name__)


@dataclass
class PendingAudit:
    """Working state for one `AuditRequest` as it flows through fetch ->
    judge. Kept as a plain dataclass (rather than threading everything
    through `DocumentAuditResult` directly) so intermediate fields
    (ocr_text/fetch_error/etc.) don't leak into the pydantic output
    contract.
    """

    bucket: str
    key: AuditKey  # original shape (str or list[str]) -- echoed back as-is
    document_type: str
    specifications: list[str]
    borrower: Optional[str] = None
    loan_facts: Optional[dict] = None
    reference_documents: Optional[list[ReferenceDocument]] = None
    # Opt-in, context for `reasoning` only -- see
    # docs/ocr-auditor-document-reasoning-spec.md and
    # contracts.py's AuditRequest.reasons_needed/.specifications_satisfied.
    reasons_needed: Optional[list[str]] = None
    specifications_satisfied: Optional[list[str]] = None
    ocr_text: Optional[str] = None
    ocr_is_partial: bool = False
    ocr_whisper_metadata: dict = field(default_factory=dict)
    reference_texts: dict = field(default_factory=dict)
    fetch_error: Optional[str] = None
    verdicts: list[SpecVerdict] = field(default_factory=list)
    # Populated by `_judge_node` from `judge_document()`'s
    # `JudgeDocumentResult.reasoning` -- stays None for the
    # fetch-failed/dry_run paths (`_unresolved_verdicts()`), same as a
    # document that was never actually judged having nothing to explain.
    reasoning: Optional[str] = None

    def to_result(self) -> DocumentAuditResult:
        return DocumentAuditResult(
            bucket=self.bucket,
            key=self.key,
            document_type=self.document_type,
            borrower=self.borrower,
            fetched=self.fetch_error is None,
            error=self.fetch_error,
            verdicts=self.verdicts,
            reasoning=self.reasoning,
        )


class AuditorState(TypedDict, total=False):
    audit_requests: list[AuditRequest]
    pending: list[PendingAudit]
    report: AuditReport


def _unresolved_verdicts(pending: PendingAudit) -> list[SpecVerdict]:
    """Used when a document couldn't be judged at all (fetch failed, or
    dry_run) -- every requested specification still gets a row, flagged
    unsatisfied at zero confidence (fail-safe: never claim "satisfied" for
    something that was never actually checked), so nothing silently
    disappears from the output. The *why* lives on the parent
    `DocumentAuditResult.error`, not repeated per-row."""
    return [
        SpecVerdict(
            specification=spec,
            verdict="unsatisfied",
            evidence_quote=None,
            confidence=0.0,
        )
        for spec in pending.specifications
    ]


def _prepare_node(state: AuditorState) -> AuditorState:
    pending = [
        PendingAudit(
            bucket=req.bucket,
            key=req.key,
            document_type=req.document_type,
            specifications=list(req.specifications_unsatisfied),
            borrower=req.borrower,
            loan_facts=req.loan_facts,
            reference_documents=req.reference_documents,
            reasons_needed=req.reasons_needed,
            specifications_satisfied=req.specifications_satisfied,
        )
        for req in state["audit_requests"]
    ]
    return {**state, "pending": pending}


def _combine_ocr_results(
    keys: list[str], results: list[OCRTextResult]
) -> tuple[str, bool, dict]:
    """Merge one or more fetched OCR artifacts into the single text blob
    `judge_document()` expects.

    Single-key documents (the overwhelmingly common case) are passed
    through completely unchanged -- no wrapper, identical behavior/prompt
    to before this multi-key support existed. Multi-key documents (e.g. a
    Bank Statement OCR'd into several separate files) get a clear
    `=== DOCUMENT i/N (key: ...) ===` header per artifact, so the judge
    model can still ground evidence quotes/reasoning in *which* underlying
    file they came from when that matters.

    `is_partial` is True if ANY of the combined artifacts is partial (the
    combined document can only be as complete as its least-complete part);
    `whisper_metadata` is the first partial one's metadata, kept only as a
    representative signal -- see `PARTIAL_COVERAGE_NOTE_TEMPLATE`, which
    doesn't need per-key precision, just a heads-up that something might be
    missing.
    """
    if len(results) == 1:
        result = results[0]
        return result.text, result.is_partial, result.whisper_metadata

    parts = [
        f"=== DOCUMENT {i + 1}/{len(results)} (key: {key}) ===\n{result.text}"
        for i, (key, result) in enumerate(zip(keys, results))
    ]
    combined_text = "\n\n".join(parts)
    is_partial = any(r.is_partial for r in results)
    whisper_metadata = next((r.whisper_metadata for r in results if r.is_partial), {})
    return combined_text, is_partial, whisper_metadata


def _fetch_reference_documents(
    fetcher: OCRTextFetcher, reference_documents: list[ReferenceDocument]
) -> dict[str, str]:
    """Best-effort fetch of each reference document's OCR text, keyed by
    its `label`. Unlike the main document fetch, a single reference
    document failing to fetch does NOT fail the whole `AuditRequest` --
    it's supplementary cross-reference context, not the subject being
    judged (see `ReferenceDocument`'s docstring in contracts.py); it's
    simply omitted from the prompt and logged, exactly as if the caller
    had never attached it."""
    texts: dict[str, str] = {}
    for ref in reference_documents:
        keys = ref.key if isinstance(ref.key, list) else [ref.key]
        try:
            results = [fetcher.fetch(ref.bucket, key) for key in keys]
        except OCRTextFetchError as exc:
            logger.warning(
                "failed to fetch reference document label=%r bucket=%r key=%r: %s",
                ref.label,
                ref.bucket,
                ref.key,
                exc,
            )
            continue
        text, _is_partial, _whisper_metadata = _combine_ocr_results(keys, results)
        texts[ref.label] = text
    return texts


def _make_fetch_node(fetcher: OCRTextFetcher):
    def _fetch_node(state: AuditorState) -> AuditorState:
        for item in state["pending"]:
            keys = item.key if isinstance(item.key, list) else [item.key]
            results: list[OCRTextResult] = []
            try:
                for key in keys:
                    results.append(fetcher.fetch(item.bucket, key))
            except OCRTextFetchError as exc:
                # All-or-nothing: if any one of this document's artifacts
                # fails to fetch, the whole document fails safe rather than
                # judging against a silently incomplete combined text.
                item.fetch_error = str(exc)
                continue
            text, is_partial, whisper_metadata = _combine_ocr_results(keys, results)
            item.ocr_text = text
            item.ocr_is_partial = is_partial
            item.ocr_whisper_metadata = whisper_metadata
            if item.reference_documents:
                item.reference_texts = _fetch_reference_documents(
                    fetcher, item.reference_documents
                )
        return state

    return _fetch_node


def _make_judge_node(model: str, llm, dry_run: bool):
    def _judge_node(state: AuditorState) -> AuditorState:
        for item in state["pending"]:
            if item.fetch_error is not None:
                item.verdicts = _unresolved_verdicts(item)
                continue

            if dry_run:
                # Fetch succeeded; just skip the (costly) LLM judge call.
                item.verdicts = _unresolved_verdicts(item)
                continue

            result = judge_document(
                document_type=item.document_type,
                ocr_text=item.ocr_text or "",
                specifications=item.specifications,
                model=model,
                llm=llm,
                is_partial=item.ocr_is_partial,
                whisper_metadata=item.ocr_whisper_metadata,
                loan_facts=item.loan_facts,
                reference_documents=item.reference_texts or None,
                reasons_needed=item.reasons_needed,
                specifications_satisfied=item.specifications_satisfied,
            )
            item.verdicts = result
            item.reasoning = result.reasoning
        return state

    return _judge_node


def _summarize(pending: list[PendingAudit]) -> dict:
    counts = {"satisfied": 0, "unsatisfied": 0, "needs_review": 0}
    for item in pending:
        for v in item.verdicts:
            counts[v.verdict] = counts.get(v.verdict, 0) + 1
    return {
        "total_documents_audited": len(pending),
        "documents_fetched": sum(1 for p in pending if p.fetch_error is None),
        "documents_fetch_failed": sum(1 for p in pending if p.fetch_error is not None),
        "verdict_counts": counts,
    }


def _report_node(state: AuditorState) -> AuditorState:
    pending = state["pending"]
    report = AuditReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        document_results=[p.to_result() for p in pending],
        summary=_summarize(pending),
    )
    return {**state, "report": report}


def build_graph(
    *,
    fetcher: OCRTextFetcher,
    model: str = DEFAULT_MODEL,
    llm=None,
    dry_run: bool = False,
):
    """Build and compile the fetch -> judge -> report StateGraph.

    `fetcher` is required explicitly (no default) so callers always make an
    intentional choice between `S3OCRTextFetcher` (real) and
    `LocalDirOCRTextFetcher` (local fixtures, see scripts/run_local.py).
    """
    graph = StateGraph(AuditorState)
    graph.add_node("prepare", _prepare_node)
    graph.add_node("fetch", _make_fetch_node(fetcher))
    graph.add_node("judge", _make_judge_node(model, llm, dry_run))
    graph.add_node("report", _report_node)

    graph.set_entry_point("prepare")
    graph.add_edge("prepare", "fetch")
    graph.add_edge("fetch", "judge")
    graph.add_edge("judge", "report")
    graph.add_edge("report", END)

    return graph.compile()


def run_audit(
    *,
    audit_requests: list[AuditRequest],
    fetcher: OCRTextFetcher,
    model: str = DEFAULT_MODEL,
    llm=None,
    dry_run: bool = False,
) -> AuditReport:
    """Convenience wrapper: build the graph, run it once, return the report.

    Used by both `api/main.py` (Lambda handler) and `scripts/run_local.py`
    (local CLI) so the two entry points share identical pipeline behavior.
    """
    app = build_graph(fetcher=fetcher, model=model, llm=llm, dry_run=dry_run)
    final_state = app.invoke({"audit_requests": audit_requests})
    return final_state["report"]
