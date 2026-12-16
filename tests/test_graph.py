import json
from pathlib import Path

import pytest

from ocr_auditor.contracts import AuditRequest
from ocr_auditor.graph import _combine_ocr_results, run_audit
from ocr_auditor.judge import JudgeResponse, RawVerdict
from ocr_auditor.ocr_fetcher import LocalDirOCRTextFetcher, OCRTextResult


class _FakeLLM:
    """Same duck-typed stand-in as tests/test_judge.py's -- just needs
    `.invoke(messages) -> JudgeResponse`."""

    def __init__(self, response: JudgeResponse):
        self._response = response

    def invoke(self, messages):
        return self._response

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def audit_requests() -> list[AuditRequest]:
    data = json.loads((FIXTURES / "sample_audit_requests.json").read_text())
    return [AuditRequest.model_validate(raw) for raw in data["audit_requests"]]


def test_dry_run_end_to_end_fetches_and_skips_llm(audit_requests):
    """dry_run=True exercises fetch -> report without calling any LLM, so
    this test needs no API key and no network access."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")

    report = run_audit(audit_requests=audit_requests, fetcher=fetcher, dry_run=True)

    # Purchase Contract (fetchable) + EMD Docs (fetchable) + Appraisal
    # Report (key has no matching local fixture -> fetch fails).
    assert len(report.document_results) == 3

    by_type = {r.document_type: r for r in report.document_results}

    purchase = by_type["Purchase Contract"]
    assert purchase.fetched is True
    assert purchase.error is None
    assert len(purchase.verdicts) == 4
    # dry_run never calls the LLM, so every spec fails safe to unsatisfied
    # at zero confidence (never claims "satisfied" for something unchecked).
    assert all(v.verdict == "unsatisfied" for v in purchase.verdicts)
    assert all(v.confidence == 0.0 for v in purchase.verdicts)

    appraisal = by_type["Appraisal Report"]
    assert appraisal.fetched is False
    assert "no local OCR fixture" in appraisal.error
    assert len(appraisal.verdicts) == 2
    assert all(v.verdict == "unsatisfied" for v in appraisal.verdicts)

    assert report.summary["total_documents_audited"] == 3
    assert report.summary["documents_fetched"] == 2
    assert report.summary["documents_fetch_failed"] == 1
    assert report.summary["verdict_counts"] == {
        "satisfied": 0,
        "unsatisfied": 8,
        "needs_review": 0,
    }


def test_every_specification_is_persisted_in_output_regardless_of_verdict(audit_requests):
    """Nothing gets filtered out of the output -- every requested spec gets
    exactly one verdict row, whatever that verdict turns out to be."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    report = run_audit(audit_requests=audit_requests, fetcher=fetcher, dry_run=True)

    by_type = {r.document_type: r for r in report.document_results}
    emd = by_type["EMD Docs"]
    assert [v.specification for v in emd.verdicts] == [
        "Earnest money deposit must be documented with a copy of the cancelled check or wire transfer confirmation.",
        "Earnest money deposit amount must match the amount stated in the purchase contract.",
    ]


def test_borrower_tag_is_passed_through_unchanged():
    """`borrower` is a pure pass-through -- the auditor never reads or
    branches on it, just echoes it back onto the matching
    DocumentAuditResult so the caller can tell which borrower's copy of a
    document a given result row belongs to."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    requests = [
        AuditRequest(
            bucket="tasktile-staging",
            key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
            document_type="Purchase Contract",
            specifications_unsatisfied=["spec A"],
            borrower="primary",
        ),
        AuditRequest(
            bucket="tasktile-staging",
            key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
            document_type="Purchase Contract",
            specifications_unsatisfied=["spec A"],
            borrower="coborrower",
        ),
        AuditRequest(
            bucket="tasktile-staging",
            key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
            document_type="Purchase Contract",
            specifications_unsatisfied=["spec A"],
            # no borrower set at all -- must stay None, not error/default to something else.
        ),
    ]

    report = run_audit(audit_requests=requests, fetcher=fetcher, dry_run=True)

    assert [r.borrower for r in report.document_results] == ["primary", "coborrower", None]


# --- `key` as a list (multi-artifact documents) -----------------------------


def test_combine_ocr_results_passes_single_result_through_unchanged():
    """Single-key documents must behave EXACTLY as before this multi-key
    support existed -- no wrapper headers, text/is_partial/whisper_metadata
    passed straight through."""
    result = OCRTextResult(text="plain OCR text", whisper_metadata={})
    text, is_partial, whisper_metadata = _combine_ocr_results(["k1"], [result])
    assert text == "plain OCR text"
    assert is_partial is False
    assert whisper_metadata == {}


def test_combine_ocr_results_wraps_and_joins_multiple_results():
    r1 = OCRTextResult(text="first blob text")
    r2 = OCRTextResult(text="second blob text")
    text, is_partial, whisper_metadata = _combine_ocr_results(["key-1", "key-2"], [r1, r2])

    assert "=== DOCUMENT 1/2 (key: key-1) ===" in text
    assert "first blob text" in text
    assert "=== DOCUMENT 2/2 (key: key-2) ===" in text
    assert "second blob text" in text
    assert is_partial is False
    assert whisper_metadata == {}


def test_combine_ocr_results_is_partial_if_any_part_is_partial():
    r1 = OCRTextResult(text="complete", whisper_metadata={})
    r2 = OCRTextResult(
        text="partial",
        whisper_metadata={"processed_page_count": 1, "total_page_count": 5},
    )
    text, is_partial, whisper_metadata = _combine_ocr_results(["k1", "k2"], [r1, r2])

    assert is_partial is True
    assert whisper_metadata == {"processed_page_count": 1, "total_page_count": 5}


def test_run_audit_single_key_array_behaves_identically_to_plain_string():
    """A caller that always wraps `key` in a 1-element array (instead of
    ever sending a plain string) must get byte-identical behavior -- same
    fetch success, same combined text (no wrapper headers), only the
    echoed-back `key` shape itself differs."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    shared_key = "clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt"

    req_string = AuditRequest(
        bucket="tasktile-staging",
        key=shared_key,
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )
    req_array = AuditRequest(
        bucket="tasktile-staging",
        key=[shared_key],
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )

    report_string = run_audit(audit_requests=[req_string], fetcher=fetcher, dry_run=True)
    report_array = run_audit(audit_requests=[req_array], fetcher=fetcher, dry_run=True)

    r1, r2 = report_string.document_results[0], report_array.document_results[0]
    assert r1.fetched == r2.fetched is True
    assert r1.error == r2.error is None
    assert r1.verdicts == r2.verdicts
    # Only the echoed `key` shape itself is allowed to differ.
    assert r1.key == shared_key
    assert r2.key == [shared_key]


def test_run_audit_fetches_and_combines_multiple_keys_into_one_document():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    requests = [
        AuditRequest(
            bucket="tasktile-staging",
            key=[
                "clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
                "clients/x/jobs/y/blobs/z/ocr/53134a24-92f3-45b5-8468-58d593c99da3.txt",
            ],
            document_type="Bank Statement",
            specifications_unsatisfied=["spec A"],
        ),
    ]

    report = run_audit(audit_requests=requests, fetcher=fetcher, dry_run=True)

    assert len(report.document_results) == 1
    result = report.document_results[0]
    assert result.fetched is True
    assert result.error is None
    # Output echoes the request's `key` shape back as-is (a list here).
    assert result.key == requests[0].key


def test_run_audit_fails_whole_document_if_any_key_in_list_fails_to_fetch():
    """All-or-nothing: one missing artifact in a multi-key document must
    fail the WHOLE document safely, not silently judge against an
    incomplete combined text."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    requests = [
        AuditRequest(
            bucket="tasktile-staging",
            key=[
                "clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
                "clients/x/jobs/y/blobs/z/ocr/does-not-exist.txt",
            ],
            document_type="Bank Statement",
            specifications_unsatisfied=["spec A"],
        ),
    ]

    report = run_audit(audit_requests=requests, fetcher=fetcher, dry_run=True)

    result = report.document_results[0]
    assert result.fetched is False
    assert "no local OCR fixture" in result.error
    assert len(result.verdicts) == 1
    assert result.verdicts[0].verdict == "unsatisfied"
    assert result.verdicts[0].confidence == 0.0


# --- `loan_facts` (loan-level context for cross-document specs) ------------


class _RecordingLLM:
    """Captures every prompt it's invoked with, and always returns a
    trivial "unsatisfied" verdict for spec #1 -- just enough to exercise
    the fetch -> judge pipeline without a real model."""

    def __init__(self):
        self.prompts: list[str] = []

    def invoke(self, messages):
        self.prompts.append(messages[-1][1])  # ("human", user_prompt)
        return JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.1,
                    reasoning="n/a",
                )
            ]
        )


def test_run_audit_passes_loan_facts_through_to_the_judge_prompt():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _RecordingLLM()
    request = AuditRequest(
        bucket="tasktile-staging",
        key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
        loan_facts={"borrower_names": ["Rosa Maria Mora Perez"], "loan_amount": 670000},
    )

    run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert len(llm.prompts) == 1
    assert "LOAN FACTS" in llm.prompts[0]
    assert "Rosa Maria Mora Perez" in llm.prompts[0]
    assert "670000" in llm.prompts[0]


def test_run_audit_omits_loan_facts_block_when_not_supplied():
    """Unset `loan_facts` (the default) preserves the exact prior prompt --
    no empty/placeholder LOAN FACTS block ever shows up."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _RecordingLLM()
    request = AuditRequest(
        bucket="tasktile-staging",
        key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )

    run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert "LOAN FACTS" not in llm.prompts[0]


# --- `reference_documents` (cross-document context for the judge) ---------


def test_run_audit_fetches_and_passes_reference_documents_through_to_the_judge_prompt():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _RecordingLLM()
    request = AuditRequest(
        bucket="tasktile-staging",
        key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
        document_type="Title Company E&O Insurance",
        specifications_unsatisfied=["spec A"],
        reference_documents=[
            {
                "label": "Title Commitment",
                "bucket": "tasktile-staging",
                "key": "clients/x/jobs/y/blobs/z/ocr/53134a24-92f3-45b5-8468-58d593c99da3.txt",
            }
        ],
    )

    report = run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert len(llm.prompts) == 1
    assert "REFERENCE DOCUMENT" in llm.prompts[0]
    assert "Title Commitment" in llm.prompts[0]
    # The reference document's own fetched text actually made it into the
    # prompt, not just its label.
    with open(FIXTURES / "ocr_texts" / "53134a24-92f3-45b5-8468-58d593c99da3.txt") as f:
        reference_text = f.read()
    assert reference_text.strip()[:50] in llm.prompts[0]
    # The main document's fetch/judge outcome is unaffected by the
    # reference document being attached.
    assert report.document_results[0].fetched is True


def test_run_audit_omits_reference_documents_block_when_not_supplied():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _RecordingLLM()
    request = AuditRequest(
        bucket="tasktile-staging",
        key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )

    run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert "REFERENCE DOCUMENT" not in llm.prompts[0]


def test_run_audit_main_document_unaffected_when_reference_document_fetch_fails():
    """A reference document that fails to fetch (e.g. a stale/wrong key)
    must NOT fail the whole AuditRequest -- it's supplementary context,
    not the subject being judged. The main document still gets judged
    normally, just without that reference's text in the prompt."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _RecordingLLM()
    request = AuditRequest(
        bucket="tasktile-staging",
        key="clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt",
        document_type="Title Company E&O Insurance",
        specifications_unsatisfied=["spec A"],
        reference_documents=[
            {
                "label": "Title Commitment",
                "bucket": "tasktile-staging",
                "key": "clients/x/jobs/y/blobs/z/ocr/does-not-exist.txt",
            }
        ],
    )

    report = run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    result = report.document_results[0]
    assert result.fetched is True
    assert result.error is None
    assert len(result.verdicts) == 1
    assert "REFERENCE DOCUMENT" not in llm.prompts[0]


# --- `reasoning` (docs/ocr-auditor-document-reasoning-spec.md) ---

PURCHASE_CONTRACT_KEY = "clients/x/jobs/y/blobs/z/ocr/c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt"


def test_run_audit_attaches_reasoning_to_the_matching_result():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.1,
                    reasoning="n/a",
                )
            ],
            reasoning="The key gap is X.",
        )
    )
    request = AuditRequest(
        bucket="tasktile-staging",
        key=PURCHASE_CONTRACT_KEY,
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )

    report = run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert report.document_results[0].reasoning == "The key gap is X."


def test_run_audit_reasoning_is_none_when_fully_satisfied():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="quote",
                    confidence=0.95,
                    reasoning="clear",
                )
            ],
            reasoning="Should be dropped -- nothing is open.",
        )
    )
    request = AuditRequest(
        bucket="tasktile-staging",
        key=PURCHASE_CONTRACT_KEY,
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )

    report = run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert report.document_results[0].reasoning is None


def test_run_audit_reasoning_is_none_on_fetch_failure():
    """A document that was never actually judged (fetch failed) has
    nothing to explain -- same `_unresolved_verdicts()` path as dry_run."""
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    request = AuditRequest(
        bucket="tasktile-staging",
        key="clients/x/jobs/y/blobs/z/ocr/does-not-exist.txt",
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
    )

    report = run_audit(audit_requests=[request], fetcher=fetcher, dry_run=False)

    result = report.document_results[0]
    assert result.fetched is False
    assert result.reasoning is None


def test_run_audit_passes_reasons_needed_and_specifications_satisfied_through_to_the_judge_prompt():
    fetcher = LocalDirOCRTextFetcher(FIXTURES / "ocr_texts")
    llm = _RecordingLLM()
    request = AuditRequest(
        bucket="tasktile-staging",
        key=PURCHASE_CONTRACT_KEY,
        document_type="Purchase Contract",
        specifications_unsatisfied=["spec A"],
        reasons_needed=["Required for every loan, regardless of scenario"],
        specifications_satisfied=["Already-confirmed spec text"],
    )

    run_audit(audit_requests=[request], fetcher=fetcher, llm=llm, dry_run=False)

    assert len(llm.prompts) == 1
    assert "Required for every loan, regardless of scenario" in llm.prompts[0]
    assert "Already-confirmed spec text" in llm.prompts[0]
