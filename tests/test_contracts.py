import pytest
from pydantic import ValidationError

from ocr_auditor.contracts import AuditRequest, DocumentAuditResult


def test_audit_request_defaults():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt")
    assert req.document_type == ""
    assert req.specifications_unsatisfied == []
    assert req.borrower is None


def test_audit_request_accepts_borrower_primary():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt", borrower="primary")
    assert req.borrower == "primary"


def test_audit_request_accepts_borrower_coborrower():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt", borrower="coborrower")
    assert req.borrower == "coborrower"


def test_audit_request_rejects_invalid_borrower_value():
    with pytest.raises(ValidationError):
        AuditRequest(bucket="tasktile-staging", key="a/b/c.txt", borrower="primary_borrower")


def test_audit_request_accepts_specifications_unsatisfied_shape():
    """Real production document_requests use 'specifications_unsatisfied'."""
    raw = {
        "bucket": "tasktile-staging",
        "key": "clients/.../ocr/1893b393-b59b-4195-a181-05c01c4efac9.txt",
        "document_type": "Appraisal Report",
        "specifications_unsatisfied": ["spec C", "spec D"],
    }
    req = AuditRequest.model_validate(raw)
    assert req.specifications_unsatisfied == ["spec C", "spec D"]
    assert req.document_type == "Appraisal Report"


def test_audit_request_accepts_plain_specifications_alias():
    """'specifications' (plain list) is accepted as an alias for
    'specifications_unsatisfied', for convenience/older samples."""
    raw = {
        "bucket": "tasktile-staging",
        "key": "a/b/c.txt",
        "document_type": "Purchase Contract",
        "specifications": ["spec A"],
    }
    req = AuditRequest.model_validate(raw)
    assert req.specifications_unsatisfied == ["spec A"]


def test_audit_request_specifications_unsatisfied_takes_precedence():
    raw = {
        "bucket": "tasktile-staging",
        "key": "a/b/c.txt",
        "specifications": ["should be ignored"],
        "specifications_unsatisfied": ["spec A"],
    }
    req = AuditRequest.model_validate(raw)
    assert req.specifications_unsatisfied == ["spec A"]


# --- `key` as a list (multi-artifact documents) -----------------------------


def test_audit_request_accepts_single_string_key():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt")
    assert req.key == "a/b/c.txt"
    assert req.keys == ["a/b/c.txt"]


def test_audit_request_accepts_list_of_keys():
    req = AuditRequest(bucket="tasktile-staging", key=["a/b/c.txt", "a/b/d.txt"])
    assert req.key == ["a/b/c.txt", "a/b/d.txt"]
    assert req.keys == ["a/b/c.txt", "a/b/d.txt"]


def test_audit_request_rejects_empty_key_list():
    with pytest.raises(ValidationError):
        AuditRequest(bucket="tasktile-staging", key=[])


# --- `loan_facts` (loan-level context for cross-document specs) -----------


def test_audit_request_loan_facts_defaults_to_none():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt")
    assert req.loan_facts is None


def test_audit_request_accepts_loan_facts():
    req = AuditRequest(
        bucket="tasktile-staging",
        key="a/b/c.txt",
        loan_facts={
            "borrower_names": ["Rosa Maria Mora Perez"],
            "property_address": "15785 Mandan Rd, Apple Valley, CA 92307",
            "loan_amount": 480000,
        },
    )
    assert req.loan_facts["loan_amount"] == 480000
    assert req.loan_facts["borrower_names"] == ["Rosa Maria Mora Perez"]


# --- `reference_documents` (cross-document context for the judge) ---------


def test_audit_request_reference_documents_defaults_to_none():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt")
    assert req.reference_documents is None


def test_audit_request_accepts_reference_documents():
    req = AuditRequest(
        bucket="tasktile-staging",
        key="a/b/c.txt",
        reference_documents=[
            {
                "label": "Title Commitment",
                "bucket": "tasktile-staging",
                "key": "a/b/title-commitment.txt",
            }
        ],
    )
    assert len(req.reference_documents) == 1
    ref = req.reference_documents[0]
    assert ref.label == "Title Commitment"
    assert ref.bucket == "tasktile-staging"
    assert ref.key == "a/b/title-commitment.txt"


def test_audit_request_reference_documents_accepts_list_shaped_key():
    req = AuditRequest(
        bucket="tasktile-staging",
        key="a/b/c.txt",
        reference_documents=[
            {
                "label": "Title Commitment",
                "bucket": "tasktile-staging",
                "key": ["a/b/part1.txt", "a/b/part2.txt"],
            }
        ],
    )
    assert req.reference_documents[0].key == ["a/b/part1.txt", "a/b/part2.txt"]


# --- `reasons_needed` / `specifications_satisfied` / `reasoning`
# (see docs/ocr-auditor-document-reasoning-spec.md) -------------------------


def test_audit_request_reasons_needed_and_specifications_satisfied_default_to_none():
    req = AuditRequest(bucket="tasktile-staging", key="a/b/c.txt")
    assert req.reasons_needed is None
    assert req.specifications_satisfied is None


def test_audit_request_accepts_reasons_needed_and_specifications_satisfied():
    req = AuditRequest(
        bucket="tasktile-staging",
        key="a/b/c.txt",
        reasons_needed=["Wholesale transactions require this letter"],
        specifications_satisfied=["Names the lender as the party protected"],
    )
    assert req.reasons_needed == ["Wholesale transactions require this letter"]
    assert req.specifications_satisfied == ["Names the lender as the party protected"]


def test_document_audit_result_reasoning_defaults_to_none():
    result = DocumentAuditResult(bucket="tasktile-staging", key="a/b/c.txt", fetched=True)
    assert result.reasoning is None


def test_document_audit_result_accepts_reasoning():
    result = DocumentAuditResult(
        bucket="tasktile-staging",
        key="a/b/c.txt",
        fetched=True,
        reasoning="The key gap is X.",
    )
    assert result.reasoning == "The key gap is X."
