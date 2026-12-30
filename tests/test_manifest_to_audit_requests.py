import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from manifest_to_audit_requests import (  # noqa: E402
    _blob_id_probe_candidates,
    _extract_loan_facts,
    _known_client_job_ids,
    convert,
    load_canonical_cross_reference_rules,
    resolve_bucket_key,
    resolve_bucket_key_with_s3_probe,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def manifest() -> dict:
    return json.loads((FIXTURES / "sample_manifest.json").read_text())


@pytest.fixture
def final_output() -> dict:
    return json.loads((FIXTURES / "sample_final_output.json").read_text())


def test_resolve_bucket_key_uses_confirmed_artifact(manifest):
    bucket, key = resolve_bucket_key("c5f7e0a2-b8ba-4533-8404-db9ba33e0b36", manifest)
    assert bucket == "tasktile-staging"
    assert key.endswith("c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt")


def test_resolve_bucket_key_raises_for_unknown_document_id(manifest):
    with pytest.raises(ValueError, match="not found in manifest.documents"):
        resolve_bucket_key("99999999-9999-9999-9999-999999999999", manifest)


def test_resolve_bucket_key_raises_when_source_key_not_derivable(manifest):
    """The synthetic Appraisal Report entry has no artifacts[] entry AND a
    source.key that doesn't match the derivable '.../documents/<id>.pdf'
    pattern -- genuinely can't resolve an OCR location."""
    with pytest.raises(ValueError, match="did not match the expected"):
        resolve_bucket_key("00000000-0000-0000-0000-000000000099", manifest)


def test_resolve_bucket_key_derives_from_source_when_no_artifact_entry():
    """UPDATE (resolves most of spec open question #2): a manifest with no
    top-level 'artifacts' key at all is NOT a dead end -- the OCR key can
    be derived from documents[].source.key. Verified against a real S3
    fetch of the exact Sahay appraisal document this scenario is modeled
    on."""
    manifest_without_artifacts = {
        "documents": [
            {
                "id": "doc-1",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c1/jobs/j1/blobs/b1/documents/doc-1.pdf",
                },
            }
        ]
    }
    bucket, key = resolve_bucket_key("doc-1", manifest_without_artifacts)
    assert bucket == "tasktile-staging"
    assert key == "clients/c1/jobs/j1/blobs/b1/ocr/doc-1.txt"


def test_convert_filters_by_document_type_and_skips_unresolvable(final_output, manifest):
    audit_requests = convert(final_output, manifest, document_type="Purchase Contract")
    assert len(audit_requests) == 1
    assert audit_requests[0]["bucket"] == "tasktile-staging"
    assert audit_requests[0]["key"].endswith("c5f7e0a2-b8ba-4533-8404-db9ba33e0b36.txt")
    assert audit_requests[0]["document_type"] == "Purchase Contract"
    assert audit_requests[0]["specifications_unsatisfied"] == [
        "A copy of the fully executed purchase contract is required.",
        "All attachments to the purchase contract are required.",
    ]


def test_convert_without_document_type_filter_skips_unresolvable_and_empty_ids(
    final_output, manifest
):
    """Appraisal Report (unresolvable), Credit Report (unknown document_id),
    and Rental Agreement (no document_ids at all) should all be silently
    skipped -- only resolvable requests make it into the output."""
    audit_requests = convert(final_output, manifest, document_type=None)
    types = {req["document_type"] for req in audit_requests}
    assert types == {"Purchase Contract", "EMD Docs"}


def test_convert_falls_back_to_appraisal_report_for_fnma_form_1007():
    """Round-8 UAT (loan 92300220661): "FNMA Form 1007" can have zero
    document_ids of its own -- the Single Family Comparable Rent Schedule
    is produced inside the Appraisal Report's own PDF, never submitted as
    its own separate document. Without the _PRIMARY_DOCUMENT_FALLBACK
    carve-out, this request would be silently skipped (no document_ids to
    resolve) and never judged at all; with it, convert() falls back to
    whatever Appraisal Report document_ids exist in the manifest."""
    manifest = {
        "documents": [
            {
                "id": "appraisal-doc-1",
                "category": {"category_name": "Appraisal Report"},
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b1/documents/appraisal-doc-1.pdf",
                },
            },
        ]
    }
    final_output = {
        "document_requests": [
            {
                "document_type": "FNMA Form 1007",
                "document_ids": [],
                "specifications_unsatisfied": [
                    "Single Family Comparable Rent Schedule completed by the appraiser",
                ],
            }
        ]
    }

    audit_requests = convert(final_output, manifest, document_type=None)

    assert len(audit_requests) == 1
    req = audit_requests[0]
    assert req["document_type"] == "FNMA Form 1007"
    assert req["bucket"] == "tasktile-staging"
    assert req["key"] == "clients/c/jobs/j/blobs/b1/ocr/appraisal-doc-1.txt"


def test_convert_fnma_form_1007_still_skipped_when_no_appraisal_report_either():
    """The fallback only helps when an Appraisal Report IS resolvable in
    this same manifest -- if there's genuinely no appraisal at all, FNMA
    Form 1007 is still correctly skipped (same as before this fix)."""
    manifest = {"documents": []}
    final_output = {
        "document_requests": [
            {
                "document_type": "FNMA Form 1007",
                "document_ids": [],
                "specifications_unsatisfied": ["spec"],
            }
        ]
    }

    audit_requests = convert(final_output, manifest, document_type=None)
    assert audit_requests == []


def test_convert_combines_multiple_document_ids_into_single_list_key():
    """A document_request with >1 resolvable document_ids used to become
    one independent AuditRequest per document_id, each re-judged against
    only one of the linked documents. Real-data analysis found pairs of
    such documents where each satisfied a *different* subset of the same
    specs (e.g. an appraisal + a separate field-review product) -- now
    they're combined into a single list-shaped `key` instead, so the judge
    sees every linked document together (see AuditKey/`_combine_ocr_results`
    in ocr_auditor/contracts.py and ocr_auditor/graph.py)."""
    manifest = {
        "documents": [
            {
                "id": "doc-a",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b1/documents/doc-a.pdf",
                },
            },
            {
                "id": "doc-b",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b2/documents/doc-b.pdf",
                },
            },
        ]
    }
    final_output = {
        "document_requests": [
            {
                "document_type": "Appraisal Report",
                "document_ids": ["doc-a", "doc-b"],
                "specifications_unsatisfied": ["spec 1", "spec 2"],
            }
        ]
    }

    audit_requests = convert(final_output, manifest, document_type=None)

    assert len(audit_requests) == 1
    req = audit_requests[0]
    assert req["document_type"] == "Appraisal Report"
    assert req["key"] == [
        "clients/c/jobs/j/blobs/b1/ocr/doc-a.txt",
        "clients/c/jobs/j/blobs/b2/ocr/doc-b.txt",
    ]
    assert req["specifications_unsatisfied"] == ["spec 1", "spec 2"]


def test_convert_extracts_text_from_dict_shaped_specifications(manifest):
    """Real production document_requests shape specifications as
    `{"text": ..., "guideline_reference": ...}` dicts, not plain strings
    (confirmed against real final_output.json samples) -- convert() must
    extract `.text`, not pass the raw dicts through (which would fail
    AuditRequest's `list[str]` validation the moment a caller loaded the
    output)."""
    final_output = {
        "document_requests": [
            {
                "document_type": "Purchase Contract",
                "document_ids": ["c5f7e0a2-b8ba-4533-8404-db9ba33e0b36"],
                "specifications": [
                    {"text": "A copy of the fully executed purchase contract is required.", "guideline_reference": ""},
                    {"text": "All attachments to the purchase contract are required.", "guideline_reference": "G-1"},
                ],
            }
        ]
    }

    audit_requests = convert(final_output, manifest, document_type=None)

    assert len(audit_requests) == 1
    assert audit_requests[0]["specifications_unsatisfied"] == [
        "A copy of the fully executed purchase contract is required.",
        "All attachments to the purchase contract are required.",
    ]
    assert all(isinstance(s, str) for s in audit_requests[0]["specifications_unsatisfied"])


def test_convert_single_document_id_still_yields_plain_string_key(final_output, manifest):
    """Unchanged from before this multi-key support existed: a single
    resolvable document_id still produces a plain string `key`, not a
    one-element list."""
    audit_requests = convert(final_output, manifest, document_type="Purchase Contract")
    assert isinstance(audit_requests[0]["key"], str)


# -- uploads/... fallback (S3-probe) ----------------------------------------
#
# Real documents[].source.key sometimes look like
# `uploads/<client>/<batch>/<date>/<filename>.pdf` instead of the derivable
# `clients/<c>/jobs/<j>/blobs/<b>/documents/<id>.pdf` shape -- see module
# docstring. `resolve_bucket_key()` genuinely can't resolve these offline;
# `resolve_bucket_key_with_s3_probe()` additionally tries the document's
# own `blob_id` against every job id visible elsewhere in the manifest.


@pytest.fixture
def manifest_with_uploads_document() -> dict:
    return {
        "documents": [
            # A normal, derivable document -- the only source of candidate
            # (client_id, job_id) pairs for the uploads/... document below.
            {
                "id": "doc-derivable",
                "blob_id": "blob-derivable",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/client-1/jobs/job-1/blobs/blob-derivable/documents/doc-derivable.pdf",
                },
            },
            # The non-derivable shape: no /documents/ segment, no job id
            # encoded anywhere in its own source.key.
            {
                "id": "doc-uploads",
                "blob_id": "blob-uploads",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "uploads/client-1/batch-1/2026-11-29/Some_Document.pdf",
                },
            },
        ]
    }


class _FakeHeadObjectError(Exception):
    """Minimal stand-in for botocore's ClientError -- just needs a
    `.response` dict shaped like a real 404 AccessDenied/NoSuchKey error."""

    def __init__(self, code: str = "404"):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _FakeS3Client:
    """Duck-typed stand-in for a boto3 S3 client -- only `head_object()` is
    used by the probe fallback. `existing` is the set of (bucket, key)
    pairs that "really exist"; anything else 404s."""

    def __init__(self, existing: set[tuple[str, str]]):
        self._existing = existing
        self.calls: list[tuple[str, str]] = []

    def head_object(self, Bucket, Key):  # noqa: N803 -- matches boto3's own casing
        self.calls.append((Bucket, Key))
        if (Bucket, Key) not in self._existing:
            raise _FakeHeadObjectError("404")
        return {}


def test_known_client_job_ids_extracts_pairs_from_derivable_keys(manifest_with_uploads_document):
    pairs = _known_client_job_ids(manifest_with_uploads_document)
    assert ("client-1", "job-1") in pairs


def test_blob_id_probe_candidates_uses_own_blob_id_and_known_job_ids(
    manifest_with_uploads_document,
):
    candidates = _blob_id_probe_candidates("doc-uploads", manifest_with_uploads_document)
    assert candidates == [
        (
            "tasktile-staging",
            "clients/client-1/jobs/job-1/blobs/blob-uploads/ocr/doc-uploads.txt",
        )
    ]


def test_resolve_bucket_key_with_s3_probe_finds_uploads_document(
    manifest_with_uploads_document,
):
    """The exact real-world scenario this fallback was built for: a
    document with no derivable OCR key at all, resolved by probing its own
    blob_id against a job id seen elsewhere in the same manifest."""
    real_key = "clients/client-1/jobs/job-1/blobs/blob-uploads/ocr/doc-uploads.txt"
    fake_s3 = _FakeS3Client(existing={("tasktile-staging", real_key)})

    bucket, key = resolve_bucket_key_with_s3_probe(
        "doc-uploads", manifest_with_uploads_document, fake_s3
    )

    assert bucket == "tasktile-staging"
    assert key == real_key


def test_resolve_bucket_key_with_s3_probe_still_prefers_offline_resolution(
    manifest_with_uploads_document,
):
    """A derivable document resolves without ever touching the fake S3
    client at all -- the probe is strictly a fallback."""
    fake_s3 = _FakeS3Client(existing=set())

    bucket, key = resolve_bucket_key_with_s3_probe(
        "doc-derivable", manifest_with_uploads_document, fake_s3
    )

    assert key == "clients/client-1/jobs/job-1/blobs/blob-derivable/ocr/doc-derivable.txt"
    assert fake_s3.calls == []


def test_resolve_bucket_key_with_s3_probe_raises_original_error_when_no_candidate_exists(
    manifest_with_uploads_document,
):
    fake_s3 = _FakeS3Client(existing=set())  # nothing exists

    with pytest.raises(ValueError, match="did not match the expected"):
        resolve_bucket_key_with_s3_probe(
            "doc-uploads", manifest_with_uploads_document, fake_s3
        )


def test_convert_resolves_uploads_document_when_s3_client_given(manifest_with_uploads_document):
    real_key = "clients/client-1/jobs/job-1/blobs/blob-uploads/ocr/doc-uploads.txt"
    fake_s3 = _FakeS3Client(existing={("tasktile-staging", real_key)})
    final_output = {
        "document_requests": [
            {
                "document_type": "Federal EIN",
                "document_ids": ["doc-uploads"],
                "specifications_unsatisfied": ["spec 1"],
            }
        ]
    }

    without_probe = convert(final_output, manifest_with_uploads_document, document_type=None)
    assert without_probe == []  # same as before this fallback existed

    with_probe = convert(
        final_output, manifest_with_uploads_document, document_type=None, s3_client=fake_s3
    )
    assert len(with_probe) == 1
    assert with_probe[0]["key"] == real_key
    assert with_probe[0]["document_type"] == "Federal EIN"


# -- cross-document reference (_CROSS_REFERENCE_RULES) ---------------------
#
# "Title company name matches the title company handling this transaction"
# on a Title Company E&O Insurance document_request can't be resolved from
# that document alone -- the title company's name actually lives in the
# loan's Title Commitment (or Title Invoice). See _CROSS_REFERENCE_RULES
# and ocr_auditor/contracts.py's ReferenceDocument.


@pytest.fixture
def manifest_with_title_docs() -> dict:
    return {
        "documents": [
            {
                "id": "eo-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-eo/documents/eo-doc.pdf",
                },
            },
            {
                "id": "commitment-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-commitment/documents/commitment-doc.pdf",
                },
            },
            {
                "id": "invoice-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-invoice/documents/invoice-doc.pdf",
                },
            },
        ]
    }


def test_convert_attaches_title_commitment_as_reference_for_eo_insurance(
    manifest_with_title_docs,
):
    final_output = {
        "document_requests": [
            {
                "document_type": "Title Company E&O Insurance",
                "document_ids": ["eo-doc"],
                "specifications_unsatisfied": [
                    "Title company name matches the title company handling this transaction"
                ],
            },
            {
                "document_type": "Title Commitment",
                "document_ids": ["commitment-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_title_docs, document_type=None)

    eo_req = next(r for r in audit_requests if r["document_type"] == "Title Company E&O Insurance")
    assert eo_req["reference_documents"] == [
        {
            "label": "Title Commitment",
            "bucket": "tasktile-staging",
            "key": "clients/c/jobs/j/blobs/b-commitment/ocr/commitment-doc.txt",
        }
    ]
    # The Title Commitment's own AuditRequest is unaffected -- it doesn't
    # get a reference_documents key itself (it's not in the rules as a
    # thing that NEEDS a reference).
    commitment_req = next(r for r in audit_requests if r["document_type"] == "Title Commitment")
    assert "reference_documents" not in commitment_req


def test_convert_falls_back_to_title_invoice_when_no_title_commitment(
    manifest_with_title_docs,
):
    """Title Commitment isn't always submitted -- Title Invoice is the
    second candidate in the rule's ordered list."""
    final_output = {
        "document_requests": [
            {
                "document_type": "Title Company E&O Insurance",
                "document_ids": ["eo-doc"],
                "specifications_unsatisfied": ["spec A"],
            },
            {
                "document_type": "Title Invoice",
                "document_ids": ["invoice-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_title_docs, document_type=None)

    eo_req = next(r for r in audit_requests if r["document_type"] == "Title Company E&O Insurance")
    assert eo_req["reference_documents"] == [
        {
            "label": "Title Invoice",
            "bucket": "tasktile-staging",
            "key": "clients/c/jobs/j/blobs/b-invoice/ocr/invoice-doc.txt",
        }
    ]


def test_convert_omits_reference_documents_when_no_candidate_resolvable(
    manifest_with_title_docs,
):
    """No Title Commitment or Title Invoice request at all in this loan --
    the E&O Insurance AuditRequest is still produced, just without a
    reference_documents key (same shape as before this feature existed)."""
    final_output = {
        "document_requests": [
            {
                "document_type": "Title Company E&O Insurance",
                "document_ids": ["eo-doc"],
                "specifications_unsatisfied": ["spec A"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_title_docs, document_type=None)

    assert len(audit_requests) == 1
    assert "reference_documents" not in audit_requests[0]


def test_convert_reference_index_built_even_when_document_type_filter_excludes_source(
    manifest_with_title_docs,
):
    """The Title Commitment reference source is still found and attached
    even when `--document-type` filters the OUTPUT down to only Title
    Company E&O Insurance requests -- the reference index is built from
    every request in final_output, not just the ones that pass the
    filter."""
    final_output = {
        "document_requests": [
            {
                "document_type": "Title Company E&O Insurance",
                "document_ids": ["eo-doc"],
                "specifications_unsatisfied": ["spec A"],
            },
            {
                "document_type": "Title Commitment",
                "document_ids": ["commitment-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(
        final_output, manifest_with_title_docs, document_type="Title Company E&O Insurance"
    )

    assert len(audit_requests) == 1
    assert audit_requests[0]["reference_documents"][0]["label"] == "Title Commitment"


def test_convert_attaches_closing_protection_letter_reference(manifest_with_title_docs):
    final_output = {
        "document_requests": [
            {
                "document_type": "Closing Protection Letter",
                "document_ids": ["eo-doc"],  # reusing a resolvable id, content irrelevant here
                "specifications_unsatisfied": ["Issued by the title insurance underwriter"],
            },
            {
                "document_type": "Title Commitment",
                "document_ids": ["commitment-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_title_docs, document_type=None)

    cpl_req = next(r for r in audit_requests if r["document_type"] == "Closing Protection Letter")
    assert cpl_req["reference_documents"][0]["label"] == "Title Commitment"


def test_convert_attaches_federal_ein_reference_preferring_first_available_candidate(
    manifest_with_title_docs,
):
    """Federal EIN's candidate list is ["Articles of Organization",
    "Operating Or Partnership Agreement", "Initial Loan Application (1003)"]
    -- when only the second candidate is actually present/resolvable in
    this loan, that one is used."""
    final_output = {
        "document_requests": [
            {
                "document_type": "Federal EIN",
                "document_ids": ["eo-doc"],
                "specifications_unsatisfied": [
                    "Entity name on the EIN documentation must match the entity "
                    "name on the loan application and vesting"
                ],
            },
            {
                "document_type": "Operating Or Partnership Agreement",
                "document_ids": ["commitment-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_title_docs, document_type=None)

    ein_req = next(r for r in audit_requests if r["document_type"] == "Federal EIN")
    assert ein_req["reference_documents"][0]["label"] == (
        "Operating Or Partnership Agreement (this IS a vesting document)"
    )


# -- Closing Disclosure/Mortgage Note as manifest-only reference sources --
# (Appraisal Report/Appraisal Delivery Confirmation/Government-Issued Photo
# ID need a Note/Closing date that isn't in loan_facts -- see
# _extract_loan_facts' docstring -- and unlike every other
# _CROSS_REFERENCE_RULES candidate so far, neither "Closing Disclosure" nor
# "Mortgage Note" is ever its own graded document_requests entry, so there
# is no document_ids list on any raw_requests entry to resolve them from;
# _build_reference_index must fall back to a direct manifest
# category.category_name lookup instead -- see
# _find_manifest_document_ids_by_category.)


@pytest.fixture
def manifest_with_closing_docs() -> dict:
    return {
        "documents": [
            {
                "id": "cd-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-cd/documents/cd-doc.pdf",
                },
                "category": {"category_name": "Closing Disclosure"},
            },
            {
                "id": "note-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-note/documents/note-doc.pdf",
                },
                "category": {"category_name": "Mortgage Note"},
            },
            {
                "id": "appraisal-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-appraisal/documents/appraisal-doc.pdf",
                },
                "category": {"category_name": "Appraisal Report"},
            },
        ]
    }


def test_convert_attaches_closing_disclosure_reference_for_appraisal_report(
    manifest_with_closing_docs,
):
    final_output = {
        "document_requests": [
            {
                "document_type": "Appraisal Report",
                "document_ids": ["appraisal-doc"],
                "specifications_unsatisfied": [
                    "The appraisal must be dated within 365 days of the Note date"
                ],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_closing_docs, document_type=None)

    req = next(r for r in audit_requests if r["document_type"] == "Appraisal Report")
    assert req["reference_documents"] == [
        {
            "label": "Closing Disclosure",
            "bucket": "tasktile-staging",
            "key": "clients/c/jobs/j/blobs/b-cd/ocr/cd-doc.txt",
        }
    ]


def test_convert_falls_back_to_mortgage_note_when_no_closing_disclosure():
    manifest = {
        "documents": [
            {
                "id": "note-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-note/documents/note-doc.pdf",
                },
                "category": {"category_name": "Mortgage Note"},
            },
            {
                "id": "appraisal-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-appraisal/documents/appraisal-doc.pdf",
                },
                "category": {"category_name": "Appraisal Report"},
            },
        ]
    }
    final_output = {
        "document_requests": [
            {
                "document_type": "Appraisal Delivery Confirmation",
                "document_ids": ["appraisal-doc"],
                "specifications_unsatisfied": ["Delivery date on or before closing"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest, document_type=None)

    req = next(r for r in audit_requests if r["document_type"] == "Appraisal Delivery Confirmation")
    assert req["reference_documents"][0]["label"] == "Mortgage Note"


def test_convert_never_uses_promissory_note_as_a_date_reference_source():
    """Deliberate exclusion (see _CROSS_REFERENCE_RULES' comment): a real
    loan's only "Promissory Note" manifest entry was confirmed to be a
    mismatched document for a completely different property/borrower, so
    that category_name must never be treated as a Note-date source even
    though it's semantically similar to "Mortgage Note"."""
    manifest = {
        "documents": [
            {
                "id": "wrong-note-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-wrong/documents/wrong-note-doc.pdf",
                },
                "category": {"category_name": "Promissory Note"},
            },
            {
                "id": "appraisal-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-appraisal/documents/appraisal-doc.pdf",
                },
                "category": {"category_name": "Appraisal Report"},
            },
        ]
    }
    final_output = {
        "document_requests": [
            {
                "document_type": "Appraisal Report",
                "document_ids": ["appraisal-doc"],
                "specifications_unsatisfied": [
                    "The appraisal must be dated within 365 days of the Note date"
                ],
            },
        ]
    }

    audit_requests = convert(final_output, manifest, document_type=None)

    req = next(r for r in audit_requests if r["document_type"] == "Appraisal Report")
    assert "reference_documents" not in req


# -- canonical_doc_specs.json cross_references (load_canonical_cross_reference_rules) --
#
# predicted-conditions' own data/canonical_doc_specs.json may flag a spec
# with a `cross_references` list naming other canonical doc_types it needs
# to be checked against (e.g. "EMD Check" -> "Purchase Contract"/"Bank
# Statement"). convert() can fold this in (read-only, by path, opt-in via
# canonical_specs_path) alongside the hand-curated _CROSS_REFERENCE_RULES.


@pytest.fixture
def canonical_specs_file(tmp_path) -> Path:
    data = {
        "emd check": {
            "items": [
                {
                    "text": "Amount must match the earnest money deposit disclosed on the purchase contract",
                    "condition": None,
                    "cross_references": ["purchase contract"],
                },
                {
                    "text": "If the earnest money check has cleared the bank, bank statements must cover the period",
                    "condition": None,
                    "cross_references": ["bank statement"],
                },
                {
                    "text": "a spec with no cross_references at all",
                    "condition": None,
                },
            ]
        },
        "appraisal report": {
            "items": [
                {
                    # Deliberately includes "promissory note" to prove it's
                    # never mapped to anything real (see
                    # _CANONICAL_CANDIDATE_TYPE_MAP's deliberate exclusion).
                    "text": "The appraisal must be dated within 365 days of the Note date",
                    "condition": None,
                    "cross_references": ["mortgage note", "promissory note"],
                },
            ]
        },
    }
    path = tmp_path / "canonical_doc_specs.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def manifest_with_emd_docs() -> dict:
    return {
        "documents": [
            {
                "id": "emd-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-emd/documents/emd-doc.pdf",
                },
            },
            {
                "id": "purchase-contract-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-pc/documents/purchase-contract-doc.pdf",
                },
            },
            {
                "id": "bank-statement-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-bs/documents/bank-statement-doc.pdf",
                },
            },
        ]
    }


def test_load_canonical_cross_reference_rules_maps_known_candidates(canonical_specs_file):
    rules = load_canonical_cross_reference_rules(canonical_specs_file)
    assert rules[
        "Amount must match the earnest money deposit disclosed on the purchase contract"
    ] == ["Purchase Contract"]
    assert rules[
        "If the earnest money check has cleared the bank, bank statements must cover the period"
    ] == ["Bank Statement"]
    # "promissory note" is deliberately excluded (maps to None) -- only
    # "mortgage note" survives.
    assert rules["The appraisal must be dated within 365 days of the Note date"] == [
        "Mortgage Note"
    ]
    # Specs with no cross_references at all simply aren't in the map.
    assert "a spec with no cross_references at all" not in rules


def test_load_canonical_cross_reference_rules_returns_empty_for_none_path():
    assert load_canonical_cross_reference_rules(None) == {}


def test_load_canonical_cross_reference_rules_returns_empty_for_missing_file(tmp_path):
    assert load_canonical_cross_reference_rules(tmp_path / "does-not-exist.json") == {}


def test_convert_attaches_multiple_canonical_references_for_different_specs(
    manifest_with_emd_docs, canonical_specs_file
):
    """EMD Check has two different open specs that each need a DIFFERENT
    reference document (Purchase Contract for the amount, Bank Statement
    for cleared funds) -- both should be attached, unlike the hand-curated
    _CROSS_REFERENCE_RULES' first-candidate-wins semantics."""
    final_output = {
        "document_requests": [
            {
                "document_type": "EMD Check",
                "document_ids": ["emd-doc"],
                "specifications_unsatisfied": [
                    "Amount must match the earnest money deposit disclosed on the purchase contract",
                    "If the earnest money check has cleared the bank, bank statements must cover the period",
                ],
            },
            {
                "document_type": "Purchase Contract",
                "document_ids": ["purchase-contract-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
            {
                "document_type": "Bank Statement",
                "document_ids": ["bank-statement-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(
        final_output,
        manifest_with_emd_docs,
        document_type=None,
        canonical_specs_path=canonical_specs_file,
    )

    emd_req = next(r for r in audit_requests if r["document_type"] == "EMD Check")
    labels = {ref["label"] for ref in emd_req["reference_documents"]}
    assert labels == {"Purchase Contract", "Bank Statement"}


def test_convert_omits_canonical_references_when_path_not_given(manifest_with_emd_docs):
    """Exact prior behavior preserved when canonical_specs_path is omitted
    (default None) -- no reference_documents at all, since "EMD Check" has
    no entry in the hand-curated _CROSS_REFERENCE_RULES either."""
    final_output = {
        "document_requests": [
            {
                "document_type": "EMD Check",
                "document_ids": ["emd-doc"],
                "specifications_unsatisfied": [
                    "Amount must match the earnest money deposit disclosed on the purchase contract",
                ],
            },
            {
                "document_type": "Purchase Contract",
                "document_ids": ["purchase-contract-doc"],
                "specifications_unsatisfied": ["some other spec"],
            },
        ]
    }

    audit_requests = convert(final_output, manifest_with_emd_docs, document_type=None)

    emd_req = next(r for r in audit_requests if r["document_type"] == "EMD Check")
    assert "reference_documents" not in emd_req


def test_convert_merges_hand_curated_and_canonical_references_without_duplicates(
    canonical_specs_file,
):
    """A document_type covered by BOTH _CROSS_REFERENCE_RULES and the
    canonical map (Appraisal Report -> Mortgage Note via both sources)
    ends up with exactly one reference, not two copies."""
    manifest = {
        "documents": [
            {
                "id": "appraisal-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-appraisal/documents/appraisal-doc.pdf",
                },
            },
            {
                "id": "note-doc",
                "source": {
                    "bucket": "tasktile-staging",
                    "key": "clients/c/jobs/j/blobs/b-note/documents/note-doc.pdf",
                },
                "category": {"category_name": "Mortgage Note"},
            },
        ]
    }
    final_output = {
        "document_requests": [
            {
                "document_type": "Appraisal Report",
                "document_ids": ["appraisal-doc"],
                "specifications_unsatisfied": [
                    "The appraisal must be dated within 365 days of the Note date"
                ],
            },
        ]
    }

    audit_requests = convert(
        final_output, manifest, document_type=None, canonical_specs_path=canonical_specs_file
    )

    req = audit_requests[0]
    assert len(req["reference_documents"]) == 1
    assert req["reference_documents"][0]["label"] == "Mortgage Note"


# -- `loan_facts` extraction (_extract_loan_facts / convert()'s wiring) ----


def test_extract_loan_facts_pulls_subject_property_address_from_scenario_summary():
    final_output = {
        "scenario_summary": {"property": {"address": "1142 SPYGLASS HILL WAY"}},
        "document_requests": [],
    }
    facts = _extract_loan_facts(final_output, eligibility=None)
    assert facts["subject_property_address"] == "1142 SPYGLASS HILL WAY"
    assert "borrower_names" not in facts


def test_extract_loan_facts_pulls_loan_amount_and_purchase_price():
    final_output = {
        "scenario_summary": {
            "property": {},
            "numbers": {"loan_amount": 877216, "purchase_price": 1150000},
        },
    }
    facts = _extract_loan_facts(final_output, eligibility=None)
    assert facts["loan_amount"] == 877216
    assert facts["purchase_price"] == 1150000


def test_extract_loan_facts_pulls_borrower_name_from_eligibility():
    final_output = {"scenario_summary": {"property": {}}}
    eligibility = {
        "application_data": {
            "borrower_first_name": "Darius",
            "borrower_last_name": "Cubbage",
        }
    }
    facts = _extract_loan_facts(final_output, eligibility)
    assert facts["borrower_names"] == ["Darius Cubbage"]


def test_extract_loan_facts_includes_co_borrower_when_present():
    final_output = {"scenario_summary": {"property": {}}}
    eligibility = {
        "application_data": {
            "borrower_first_name": "Darius",
            "borrower_last_name": "Cubbage",
            "co_borrower": {"borrower_first_name": "Jane", "borrower_last_name": "Cubbage"},
        }
    }
    facts = _extract_loan_facts(final_output, eligibility)
    assert facts["borrower_names"] == ["Darius Cubbage", "Jane Cubbage"]


def test_extract_loan_facts_omits_closing_date_even_if_present():
    """Real-data check found scenario_summary.closing_date is None for
    every real loan tried -- but even if a caller's final_output somehow
    had one, this function deliberately doesn't surface it (not derived
    from the same trustworthy path `tools/merger_tools.py` uses in the
    main pipeline) -- only subject_property_address/loan_amount/
    purchase_price/borrower_names are extracted here."""
    final_output = {
        "scenario_summary": {"property": {}, "closing_date": "2026-12-15"},
    }
    facts = _extract_loan_facts(final_output, eligibility=None)
    assert "closing_date" not in facts
    assert "closing_date_estimated" not in facts


def test_extract_loan_facts_returns_empty_dict_when_nothing_available():
    assert _extract_loan_facts({}, eligibility=None) == {}


def test_convert_attaches_loan_facts_to_every_audit_request(manifest, final_output):
    final_output_with_summary = dict(final_output)
    final_output_with_summary["scenario_summary"] = {
        "property": {"address": "15785 MANDAN RD"}
    }
    eligibility = {
        "application_data": {"borrower_first_name": "Rosa", "borrower_last_name": "Mora Perez"}
    }

    audit_requests = convert(
        final_output_with_summary, manifest, document_type=None, eligibility=eligibility
    )

    assert len(audit_requests) >= 1
    for req in audit_requests:
        assert req["loan_facts"]["subject_property_address"] == "15785 MANDAN RD"
        assert req["loan_facts"]["borrower_names"] == ["Rosa Mora Perez"]


def test_convert_omits_loan_facts_key_when_nothing_extracted(final_output, manifest):
    """No scenario_summary at all on final_output, no --eligibility passed
    -- AuditRequests come out exactly as before this feature existed, no
    empty loan_facts key added."""
    audit_requests = convert(final_output, manifest, document_type="Purchase Contract")
    assert "loan_facts" not in audit_requests[0]


def test_convert_sends_all_worksheets_with_the_1003_as_an_extra_reference():
    def doc(doc_id, category=""):
        key = f"clients/c/jobs/j/blobs/b-{doc_id}/documents/{doc_id}.pdf"
        return {"id": doc_id, "category": {"category_name": category},
                "source": {"bucket": "tasktile-prod", "key": key}}

    worksheet = "Non QM Bank Statement Analysis Worksheet"
    final_output = {"document_requests": [
        {"document_type": worksheet, "document_ids": ["w1", "w2", "w3"],
         "specifications": [{"text": "Foreign Nationals are ineligible."}]},
        {"document_type": "Initial Loan Application (1003)", "document_ids": ["app"],
         "specifications": []},
    ]}
    manifest = {"documents": [doc(i) for i in ("w1", "w2", "w3", "app")]
                + [doc("cd", "Closing Disclosure")]}

    [req] = convert(final_output, manifest, document_type=worksheet)

    assert [k.rsplit("/", 1)[1] for k in req["key"]] == ["w1.txt", "w2.txt", "w3.txt"]
    assert [r["label"] for r in req["reference_documents"]] == [
        "Closing Disclosure", "Initial Loan Application (1003)",
    ]
