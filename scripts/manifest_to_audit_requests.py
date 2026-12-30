#!/usr/bin/env python3
"""
Dev/test-only helper: convert an existing `final_output.json` +
`manifest.json` pair (predicted-conditions' own data shapes) into the
auditor's simplified `AuditRequest` JSON shape (`bucket` + `key` +
`document_type` + `specifications_unsatisfied`).

This exists purely for local testing convenience -- so cached/real
fixtures that still use the old manifest-based shape don't have to be
hand-converted every time. The core engine (`ocr_auditor/`) does NOT use
or import this module; in production, the caller (predicted-conditions)
already knows the exact `bucket`/`key` of each document's OCR artifact and
passes it directly (see `ocr_auditor/contracts.py`'s module docstring).

OCR key derivation (resolves most of spec open question #2): manifests
with no top-level `artifacts[]` array at all (confirmed on the exact Sahay
case that originally motivated this project -- 34 documents, 0 artifacts)
are NOT a dead end. Every `documents[].source.key` observed follows
Tasktile's fixed blob layout:

    clients/<client>/jobs/<job>/blobs/<blob>/documents/<document_id>.pdf

and every real `artifacts[]` OCR entry observed points at the exact same
client/job/blob path, just swapping the last two segments:

    clients/<client>/jobs/<job>/blobs/<blob>/ocr/<document_id>.txt

So the OCR key can be *derived* directly from a document's own
`source.key`, with no dependency on `artifacts[]` being present at all.
Verified against a real S3 fetch of Sahay's own Appraisal Report (document
`1893b393-b59b-4195-a181-05c01c4efac9`) using a derived key -- it resolved
and returned the full 40/40-page OCR text, with no `artifacts[]` entry
existing anywhere in that manifest. A confirmed `artifacts[]` entry is
always preferred over a derived key when both exist.

UPDATE (2026-12-10, round-6 accuracy follow-up): that `.../documents/...`
layout is NOT the only `documents[].source.key` shape Tasktile actually
uses. A second shape, `uploads/<client>/<upload_batch>/<date>/<filename>.pdf`
(no `/documents/` segment, no reliable `jobs/<job>/` segment at all), shows
up for ~30% of documents across 4 real loan manifests checked -- for those,
`_derive_ocr_key()` returns None and the document was previously silently
dropped (`resolve_bucket_key()` raising `ValueError`, `convert()` just
printing to stderr and skipping it entirely -- ~64 open specifications
across 19 document_requests lost this way in that check, explaining several
document types that got zero benefit from the OCR Auditor).

Confirmed via two real, independent S3 lookups (ITIN and Federal EIN
documents from a real `uploads/...`-sourced loan) that these documents'
OCR text DOES exist in the normal layout above -- it just can't be
*derived* from the `uploads/...` source key the way it can from a
`.../documents/...` one. What DOES resolve it: every `documents[]` entry
(regardless of which `source.key` shape it has) carries its own `blob_id`
field, which is exactly the `<blob>` segment of its OCR artifact's path --
confirmed by cross-checking it against several `.../documents/...`-keyed
entries in the same manifests, where `blob_id` matched the key's own blob
segment exactly. The only remaining unknown is `<job>` (nothing in the
manifest states a document's own job id when its `source.key` doesn't
encode one) -- but every real manifest checked has only a handful of
distinct `<job>` ids total (visible via the OTHER, derivable documents in
the same manifest), so `<job>` can be recovered by probing
`clients/<client>/jobs/<job>/blobs/<blob_id>/ocr/<document_id>.txt` against
each of those candidate job ids via a real (read-only) S3 HeadObject call
-- confirmed to find the right one on the first real document tried in
each of two different loans. See `resolve_bucket_key_with_s3_probe()`.

This fallback needs live S3 access, so it's opt-in (`--probe-s3` / passing
an `s3_client` to `convert()`) -- `resolve_bucket_key()` itself stays a
pure, offline function with its exact prior behavior/signature so existing
callers and tests are unaffected.

Multiple `document_ids` per document_request (2026-12-10 update): when a
document_request lists more than one `document_id` (e.g. a full appraisal
plus a separate field-review product, or several Loan Estimate revisions),
this used to emit one *independent* `AuditRequest` per document_id, each
re-sent the same specification list but judged against only one of the
linked documents in isolation -- real-data analysis found pairs of such
documents where each one satisfied a *different* subset of the same specs
(e.g. one appraisal document had the appraiser's license and photos, the
other -- a field-review report -- didn't). `AuditRequest.key` already
supports a list of keys combined into one judge call (see
`ocr_auditor/contracts.py`'s `AuditKey` / `ocr_auditor/graph.py`'s
`_combine_ocr_results()`) -- `convert()` now uses that instead of emitting
duplicates, so the judge actually sees every linked document together.

Usage:
    python scripts/manifest_to_audit_requests.py \\
        --final-output path/to/final_output.json \\
        --manifest path/to/manifest.json \\
        --document-type "Appraisal Report" \\
        --output audit_requests.json

Add `--probe-s3` to also resolve `uploads/...`-sourced documents via the
live S3 fallback above (requires TASK_TILE_S3_ACCESS_KEY/
TASK_TILE_S3_SECRET_KEY, same as `ocr_fetcher.S3OCRTextFetcher.from_env()`).

Then feed the result straight into scripts/run_local.py:
    python scripts/run_local.py --audit-requests audit_requests.json ...
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# `clients/<client>/jobs/<job>/blobs/<blob>/documents/<document_id>.pdf` --
# same layout `_derive_ocr_key()` matches, but capturing the client/job
# segments too so `_known_job_ids()` can recover candidate job ids for the
# S3-probe fallback below.
_DERIVABLE_KEY_RE = re.compile(r"^clients/([^/]+)/jobs/([^/]+)/blobs/([^/]+)/documents/")

# `uploads/<client>/<upload_batch>/<date>/<filename>.pdf` -- the second,
# non-derivable source.key shape (see module docstring). Only the client
# id is recoverable from this shape; everything else needs the S3 probe.
_UPLOADS_KEY_RE = re.compile(r"^uploads/([^/]+)/")


def _spec_text(spec) -> str:
    """Real production `document_request.specifications` entries are
    `{"text": ..., "guideline_reference": ...}` dicts, not plain strings
    (confirmed against real round5 final_output.json fixtures) -- but
    `AuditRequest.specifications_unsatisfied` (contracts.py) is
    `list[str]`. Passing the raw dicts through used to silently produce
    JSON that would fail pydantic validation the moment a caller actually
    loaded it. Plain strings (the shape this script's own test fixtures
    and older samples use) pass through unchanged."""
    if isinstance(spec, dict):
        return spec.get("text", "")
    return spec


def _derive_ocr_key(pdf_source_key: str, document_id: str) -> str | None:
    """`.../blobs/<blob_id>/documents/<document_id>.pdf` ->
    `.../blobs/<blob_id>/ocr/<document_id>.txt`. Returns None if
    `pdf_source_key` doesn't contain the expected `/documents/` segment."""
    marker = "/documents/"
    if marker not in pdf_source_key:
        return None
    base = pdf_source_key.rsplit(marker, 1)[0]
    return f"{base}/ocr/{document_id}.txt"


def _index_manifest(manifest: dict) -> tuple[dict, dict]:
    docs_by_id = {}
    for raw in manifest.get("documents", []) or []:
        doc_id = raw.get("id")
        if doc_id:
            docs_by_id[doc_id] = raw

    artifacts_by_doc_id = {}
    for raw in manifest.get("artifacts", []) or []:
        if raw.get("type") != "ocr":
            continue
        doc_id = raw.get("document_id")
        source = raw.get("source") or {}
        if doc_id and source.get("bucket") and source.get("key"):
            artifacts_by_doc_id[doc_id] = source

    return docs_by_id, artifacts_by_doc_id


def _known_client_job_ids(manifest: dict) -> list[tuple[str, str]]:
    """Every distinct `(client_id, job_id)` pair visible anywhere in this
    manifest via a derivable `.../documents/...` source.key -- the
    candidate pool `resolve_bucket_key_with_s3_probe()` probes against for
    documents whose own source.key doesn't encode a job id at all (the
    `uploads/...` shape, see module docstring). Order-preserving, dedup'd.
    """
    seen: list[tuple[str, str]] = []
    seen_set: set[tuple[str, str]] = set()
    for raw in manifest.get("documents", []) or []:
        key = ((raw.get("source") or {}).get("key")) or ""
        match = _DERIVABLE_KEY_RE.match(key)
        if not match:
            continue
        pair = (match.group(1), match.group(2))
        if pair not in seen_set:
            seen_set.add(pair)
            seen.append(pair)
    return seen


def resolve_bucket_key(document_id: str, manifest: dict) -> tuple[str, str]:
    """Returns (bucket, key) for `document_id`, preferring a confirmed
    `manifest.artifacts[]` entry and falling back to a derived key from
    `manifest.documents[].source.key`. Raises ValueError if neither works.

    Deliberately pure/offline -- no network calls, exact prior behavior/
    signature preserved. See `resolve_bucket_key_with_s3_probe()` for the
    live-S3 fallback that additionally covers `uploads/...`-sourced
    documents (opt-in, since it needs real AWS access)."""
    docs_by_id, artifacts_by_doc_id = _index_manifest(manifest)

    artifact_source = artifacts_by_doc_id.get(document_id)
    if artifact_source:
        return artifact_source["bucket"], artifact_source["key"]

    doc = docs_by_id.get(document_id)
    if doc is None:
        raise ValueError(f"document_id {document_id!r} not found in manifest.documents[]")

    source = doc.get("source") or {}
    pdf_key = source.get("key")
    bucket = source.get("bucket")
    derived_key = _derive_ocr_key(pdf_key, document_id) if pdf_key else None
    if derived_key and bucket:
        return bucket, derived_key

    raise ValueError(
        f"no confirmed OCR artifact for document_id {document_id!r}, and its "
        f"source.key did not match the expected '.../documents/<id>.pdf' "
        f"pattern needed to derive an OCR key"
    )


def _blob_id_probe_candidates(document_id: str, manifest: dict) -> list[tuple[str, str]]:
    """Candidate `(bucket, key)` guesses for a document whose source.key
    doesn't encode a job id (the `uploads/...` shape) -- built from the
    document's own `blob_id` field plus every candidate job id visible
    elsewhere in the same manifest (see `_known_client_job_ids()`). Pairs
    matching the document's own client id (recovered from its
    `uploads/<client>/...` source.key, when present) are tried first since
    they're the likeliest match, but every known job id is included as a
    fallback -- real manifests checked so far only ever have one client.
    Returns [] if `document_id` has no `blob_id`/`bucket` to probe with at
    all. Caller is responsible for actually probing these against S3 --
    this function makes no network calls itself.
    """
    docs_by_id, _ = _index_manifest(manifest)
    doc = docs_by_id.get(document_id)
    if doc is None:
        return []

    blob_id = doc.get("blob_id")
    source = doc.get("source") or {}
    bucket = source.get("bucket")
    if not blob_id or not bucket:
        return []

    own_client_match = _UPLOADS_KEY_RE.match(source.get("key") or "")
    own_client_id = own_client_match.group(1) if own_client_match else None

    pairs = _known_client_job_ids(manifest)
    # Try same-client candidates first, but keep every known pair as a
    # fallback (cheap: each is just one more HeadObject probe).
    pairs.sort(key=lambda pair: pair[0] != own_client_id)

    return [
        (bucket, f"clients/{client_id}/jobs/{job_id}/blobs/{blob_id}/ocr/{document_id}.txt")
        for client_id, job_id in pairs
    ]


def _s3_object_exists(s3_client, bucket: str, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except Exception as exc:  # noqa: BLE001 -- 404s are expected/normal here
        status = getattr(getattr(exc, "response", None), "get", lambda *_: None)("Error", {})
        code = status.get("Code") if isinstance(status, dict) else None
        if code not in (None, "404", "NoSuchKey"):
            print(f"warning: HeadObject s3://{bucket}/{key} failed: {exc}", file=sys.stderr)
        return False


def resolve_bucket_key_with_s3_probe(
    document_id: str, manifest: dict, s3_client
) -> tuple[str, str]:
    """Like `resolve_bucket_key()`, but additionally covers `uploads/...`-
    sourced documents (see module docstring) by probing candidate OCR keys
    against real S3 via `s3_client.head_object()` -- the one place in this
    module that makes a network call, and only when the pure/offline path
    doesn't already resolve the document. Raises the same ValueError
    `resolve_bucket_key()` would if no candidate actually exists either."""
    try:
        return resolve_bucket_key(document_id, manifest)
    except ValueError as exc:
        original_exc = exc

    for bucket, key in _blob_id_probe_candidates(document_id, manifest):
        if _s3_object_exists(s3_client, bucket, key):
            return bucket, key

    raise original_exc


# Canonical-spec-driven cross-references (2026-12-10, round-2 follow-up):
# predicted-conditions' OWN engine already has a richer, data-driven
# version of this same idea -- every item in ITS
# data/canonical_doc_specs.json may carry a `cross_references` list
# (consumed by tools/doc_rules.py's `guideline_cross_reference_map()` /
# tools/merger_tools.py's `run_satisfaction_pass`) naming the OTHER
# canonical doc_type(s) a given spec needs to be checked against -- e.g.
# "EMD Check" -> "Amount must match the earnest money deposit disclosed on
# the purchase contract" is flagged with `cross_references: ["purchase
# contract"]` there. The hand-curated `_CROSS_REFERENCE_RULES` dict below
# was built independently (one real pattern found by reading live audit
# results) and only covers ~9 document_types; predicted-conditions'
# existing, already-production-validated list covers 15+ document_types
# and ~30 distinct specs, including "EMD Check" -> "Purchase Contract" /
# "Bank Statement" -- directly relevant to the EMD false-pass problem
# described in the round-6 accuracy report (SBIQ-4276).
#
# Rather than hand-copying each one (error-prone, and would drift out of
# sync the moment predicted-conditions' own file changes), this loads
# that file directly (by path, read-only, never imported as code --
# predicted-conditions is a different repo/package, see this module's own
# docstring) and folds its per-spec candidate lists in alongside
# `_CROSS_REFERENCE_RULES` in `convert()`. Opt-in via `--canonical-specs`
# (mirrors `--probe-s3`'s pattern) so this script has zero dependency on
# predicted-conditions' checkout existing at all unless the caller asks
# for it.
#
# Candidate names in that file are lowercase, informal strings (e.g.
# "purchase contract", "mortgage note") -- `_CANONICAL_CANDIDATE_TYPE_MAP`
# below maps each one actually seen in the 4 real loans' `cross_references`
# values to the real Title-Case `document_type` string predicted-
# conditions' own `document_requests`/manifest categories use. Candidates
# with no confirmed safe mapping are deliberately left OUT (mapped to
# None, see the dict below) rather than guessed:
#   - "promissory note": deliberately NEVER mapped to anything (matches
#     `_CROSS_REFERENCE_RULES`' own existing exclusion two sections below)
#     -- real-data analysis already confirmed loan3's only "Promissory
#     Note" entry is a mismatched document (a different borrower's note),
#     so blindly wiring this up would feed wrong dates into every loan
#     with the same mix-up.
#   - "trust documents", "deed of trust", "form 1040", "credit supplement":
#     none of these appear as a resolvable `document_type` in any of the 4
#     real loans' `document_requests` or manifest categories checked --
#     left unmapped (None) rather than guessed; a caller whose loan DOES
#     have one of these can extend the map once that's confirmed for real
#     data, same standard as every other entry in this file.
_CANONICAL_CANDIDATE_TYPE_MAP: dict[str, str | None] = {
    "mortgage note": "Mortgage Note",  # already a _MANIFEST_ONLY_REFERENCE_TYPES entry
    "promissory note": None,  # deliberate exclusion, see comment above
    "appraisal report": "Appraisal Report",
    "loan application (1003)": "Initial Loan Application (1003)",
    "hazard insurance": "Hazard Insurance",
    "credit report": "Credit Report",
    "title commitment": "Title Commitment",
    "bank statement": "Bank Statement",
    "payoff statement": "Payoff Statement",
    "purchase contract": "Purchase Contract",
    "emd check": "EMD Check",
    "profit and loss": "Profit and Loss",
    "operating or partnership agreement": "Operating Or Partnership Agreement",
    "certificate of good standing": "Certificate Of Good Standing",
    "federal tax id number": "Federal EIN",
    "trust documents": None,
    "deed of trust": None,
    "form 1040": None,
    "credit supplement": None,
}


def load_canonical_cross_reference_rules(canonical_specs_path) -> dict[str, list[str]]:
    """Read predicted-conditions' own `data/canonical_doc_specs.json` (by
    path -- read-only, no import, see module docstring) and return
    `{spec_text: [real document_type candidates]}` flattened across every
    canonical doc_type entry that has at least one item with a
    `cross_references` list.

    Matched against an `AuditRequest`'s specs by EXACT text (same method
    `convert()` already uses to match auditor verdicts back to specs
    elsewhere in this pipeline) since engine-generated `specifications`
    text is copied verbatim from this same file's `text` field -- see
    `tools/doc_rules.py::guideline_canonical_specs()` in predicted-
    conditions.

    Returns {} if `canonical_specs_path` is None or the file can't be
    read/parsed -- always safe to call unconditionally; this is
    supplementary, opt-in enrichment, not a hard dependency."""
    if not canonical_specs_path:
        return {}
    try:
        data = json.loads(Path(canonical_specs_path).read_text())
    except (OSError, ValueError):
        return {}

    out: dict[str, list[str]] = {}
    for entry in data.values():
        if not isinstance(entry, dict):
            continue
        for item in entry.get("items", []) or []:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            refs = item.get("cross_references")
            if not text or not refs:
                continue
            mapped = [
                _CANONICAL_CANDIDATE_TYPE_MAP.get(str(ref).strip().lower())
                for ref in refs
            ]
            mapped = [m for m in mapped if m]
            if mapped:
                out[text] = mapped
    return out


# Cross-document comparison (2026-12-10, "closes more of the 50% gap"
# follow-up): some specifications ask one document to be checked against a
# fact that lives in another document's prose, not any structured
# loan-level field (`loan_facts` can't help there -- there's nothing to put
# in it). Real-data analysis of all 4 loans' live audit results found this
# EXACT pattern recurring identically in every one of them: "Title company
# name matches the title company handling this transaction" on the "Title
# Company E&O Insurance" document_request is unresolvable from the E&O
# cert alone, but the loan's own Title Commitment (or Title Invoice, when
# no Title Commitment was submitted) states that name directly. 4/4 loans
# checked would flip this exact condition from unsatisfied to satisfied/
# needs_review once the judge can actually see it -- see
# `ocr_auditor/contracts.py`'s `ReferenceDocument` for the mechanism this
# feeds.
#
# Keyed by the document_type that NEEDS a reference, value is the ordered
# list of candidate document_types to pull it from (first one that's
# actually present AND resolvable in this loan wins) -- a plain dict
# rather than a bigger rules engine since there's exactly one real case
# confirmed by data so far; extend this as more cross-document patterns
# get found the same way (real evidence first, not speculative coverage).
_CROSS_REFERENCE_RULES: dict[str, list[str]] = {
    # "Title company name matches the title company handling this
    # transaction" -- confirmed in all 4 real loans checked, see comment
    # above.
    "Title Company E&O Insurance": ["Title Commitment", "Title Invoice"],
    # "Issued by the title insurance underwriter" -- the Title Commitment
    # names the underwriter directly (same document already used as a
    # reference source above).
    "Closing Protection Letter": ["Title Commitment"],
    # "Matches fees disclosed on the Closing Disclosure/Loan Estimate" --
    # no "Closing Disclosure" document_type exists as its own tracked
    # document_request in any of the 4 real loans checked (round-6 UAT
    # accuracy follow-up, 2026-12-10); "Loan Estimate" is the one real,
    # resolvable candidate actually present.
    "Title Invoice": ["Loan Estimate"],
    # "Must reconcile with the liens reflected on the title commitment" --
    # same Title Commitment document again, this time for lien amounts
    # rather than the underwriter's name.
    "Payoff Statement": ["Title Commitment"],
    # "Entity name on the EIN documentation must match the entity name on
    # the loan application and vesting" -- unlike a borrower's personal
    # name (which IS a structured fact, see `_extract_loan_facts()`
    # below), the entity/vesting name used on a business-purpose loan
    # isn't captured as its own structured field anywhere in this
    # pipeline's inputs (confirmed against real eligibility.json/
    # scenario_summary samples) -- it only ever appears in the prose of
    # these other documents. Order matters here: Articles of
    # Organization/Operating Agreement are verified (real loan3/loan4 OCR
    # text checked directly) to state the vesting entity name verbatim
    # ("Company Name   LAS CABRAS LLC", "The name of the Company shall be
    # Ana ML Holdings LLC..."), since that's their entire purpose. The
    # "Initial Loan Application (1003)" bundle, by contrast, is often just
    # a pile of lender disclosure forms (Affiliated Business Arrangement
    # Disclosure, CA addenda, counseling acknowledgements, etc.) that may
    # never mention the entity name at all -- confirmed empty for loan4's
    # bundle specifically. List the documents that actually carry the fact
    # first so `_build_reference_index`'s "first resolvable candidate"
    # picks a useful one instead of a technically-present-but-empty one.
    "Federal EIN": [
        "Articles of Organization",
        "Operating Or Partnership Agreement",
        "Initial Loan Application (1003)",
    ],
    # "Appraisal report must accurately reflect the flood zone" -- the
    # Flood Hazard Determination form states the FEMA flood zone itself,
    # but the spec is checking that a DIFFERENT document (the appraisal)
    # agrees with it, so the appraisal's own flood-zone statement needs to
    # be visible alongside this document for the judge to compare.
    "Flood Hazard Determination": ["Appraisal Report"],
    # "Appraisal must be dated within 365/120 days of the Note date",
    # "Appraisal Delivery date on or before closing", "Government ID must
    # remain valid through the anticipated closing date" -- all 3 need a
    # Note Date or Closing Date that is NOT in `_extract_loan_facts()`'s
    # structured sources (confirmed None there), but round-7 UAT follow-up
    # (2026-12-10) found it IS directly stated on raw source documents for
    # 2 of 4 real loans checked: loan1's signed Closing Disclosure states
    # "Closing Date 11/25/2026" (a second, lower-confidence/unsigned CD
    # revision in the same manifest shows a conflicting 12/4/2026 --
    # SYSTEM_PROMPT has guidance for picking the right one when a
    # reference block contains more than one), and loan4's Mortgage Note
    # states "Date: 09-29-2026" (borrower/property/amount all verified to
    # match that loan). Deliberately does NOT include "Promissory Note"
    # as a candidate even though that document_type exists in some
    # manifests: loan3's only "Promissory Note" entry was confirmed (same
    # follow-up) to be a mismatched document entirely -- a different
    # borrower's note for a different property/lender, pulled in via
    # credit/REO verification, not the real note for that loan. Listing it
    # here would silently feed wrong dates into every loan whose Note
    # entry has the same mix-up, which is worse than leaving the spec
    # unconfirmed. "Closing Disclosure"/"Mortgage Note" aren't tracked as
    # their own `document_requests` (they're not one of the ~138 graded
    # conditions), so `_build_reference_index` below falls back to a
    # direct manifest category_name lookup for these two specifically.
    "Appraisal Report": ["Closing Disclosure", "Mortgage Note"],
    "Appraisal Delivery Confirmation": ["Closing Disclosure", "Mortgage Note"],
    "Government-Issued Photo ID": ["Closing Disclosure", "Mortgage Note"],
    # "Policy must be effective for at least 60 days after the date of
    # funding", "policy must not be expired -- effective dates must cover
    # the anticipated closing date" -- same missing-date problem as the
    # three rules above (no funding/closing date in `_extract_loan_facts()`'s
    # structured sources), confirmed the single biggest real driver of
    # Hazard Insurance's low satisfaction rate in the round-7/Dec-guidelines
    # re-baseline (2026-12-14): the judge was correctly marking these specs
    # "unsatisfied" at LOW confidence (0.2-0.35) because it had a policy
    # period (e.g. "08/26/2026 to 08/27/2027") but nothing to compare it
    # against -- not a judge reasoning bug, a missing-reference-document
    # gap exactly like the ones above. Same Closing Disclosure/Mortgage
    # Note candidates, same _MANIFEST_ONLY_REFERENCE_TYPES lookup path.
    "Hazard Insurance": ["Closing Disclosure", "Mortgage Note"],
    # "The most recent bank statement used for the Bank Statement Analysis
    # must be within 90 days of the Note Date" -- same missing-date
    # problem as Hazard Insurance above (confirmed real loan3 case,
    # 2026-12-14 Bank Statement Analysis Worksheet follow-up): the judge
    # had a "Months Reviewed" count but nothing to anchor the 90-day
    # window against. Same Closing Disclosure/Mortgage Note candidates.
    "Non QM Bank Statement Analysis Worksheet": ["Closing Disclosure", "Mortgage Note"],
}

# Attached IN ADDITION to the first-match rule above, not as a fallback.
# A worksheet's self-employment length, 2-year employment history and
# citizenship specs are answered by the 1003, never by the worksheet itself.
_ADDITIONAL_REFERENCES: dict[str, list[str]] = {
    "Non QM Bank Statement Analysis Worksheet": ["Initial Loan Application (1003)"],
}

# Candidate types above that are source documents only -- never their own
# graded `document_requests` condition -- so `_build_reference_index` must
# look them up directly by manifest `category.category_name` instead of
# via `raw_requests`' `document_ids`.
_MANIFEST_ONLY_REFERENCE_TYPES: frozenset[str] = frozenset(
    {"Closing Disclosure", "Mortgage Note"}
)

# Round-8 UAT (16 Dec 2026, loan 92300220661, "FNMA Form 1007" -- "Already
# in file, still open"): unlike every other document_type above, this one
# can have ZERO `document_ids` of its own even when fully satisfied, by
# design -- the Single Family Comparable Rent Schedule (FNMA Form 1007)
# is produced BY the appraiser as a set of pages inside the Appraisal
# Report's own PDF, never submitted as its own separate physical
# document. predicted-conditions' document_requests tracks "FNMA Form
# 1007" as its own condition anyway (so it can be graded/ranked on its
# own terms), which means it never gets matched to any submitted document
# and `convert()`'s normal `if not resolved: continue` (see below) would
# silently skip it forever -- no AuditRequest is ever even created for
# it, so the judge never gets a chance to look. When that happens, fall
# back to judging it against whatever Appraisal Report IS resolvable for
# this loan (manifest category lookup, same mechanism as
# _MANIFEST_ONLY_REFERENCE_TYPES) -- see convert()'s use of this below.
_PRIMARY_DOCUMENT_FALLBACK: dict[str, str] = {
    "FNMA Form 1007": "Appraisal Report",
}


def _find_manifest_document_ids_by_category(manifest: dict, category_name: str) -> list[str]:
    """All document ids in `manifest['documents']` whose
    `category.category_name` exactly matches `category_name` -- for
    reference-only document_types (see `_MANIFEST_ONLY_REFERENCE_TYPES`)
    that never appear as their own `document_requests` entry, so there's
    no `document_ids` list to read from `final_output` the way the normal
    path does. Deliberately returns ALL matches (not just one) when a
    manifest has multiple revisions of the same category -- e.g. loan1's
    2 real, differently-dated Closing Disclosure revisions plus an
    unrelated 1-page cover letter sharing the same category_name -- rather
    than silently guessing which is authoritative; the judge sees all of
    them together and SYSTEM_PROMPT has guidance for picking the right one
    when they conflict."""
    return [
        doc["id"]
        for doc in manifest.get("documents", [])
        if doc.get("category", {}).get("category_name") == category_name
    ]

# Clarifying label overrides for specific candidate document_types, used
# instead of the bare document_type string when a spec's own wording
# doesn't obviously match the candidate's name. Confirmed necessary by a
# real live judge call (round-7 UAT follow-up, 2026-12-10): with the plain
# label "Articles of Organization", the model found the EIN doc's entity
# name AND the exact same name in the Articles of Organization text, but
# still returned "unsatisfied" (low confidence) because the spec's wording
# -- "must match the entity name on the loan application AND VESTING
# DOCUMENTS" -- made it treat "vesting documents" as a literal, separate,
# missing document rather than recognizing the Articles of
# Organization/Operating Agreement it already had as exactly that. Naming
# the role explicitly in the label fixes this without touching the system
# prompt (which would otherwise need an increasingly long list of
# per-document-type synonym mappings).
_REFERENCE_LABEL_OVERRIDES: dict[str, str] = {
    "Articles of Organization": "Articles of Organization (this IS a vesting document)",
    "Operating Or Partnership Agreement": (
        "Operating Or Partnership Agreement (this IS a vesting document)"
    ),
}


def _resolve_document_ids(
    document_ids: list[str], manifest: dict, s3_client=None
) -> list[tuple[str, str]]:
    """Resolve (bucket, key) for every resolvable id in `document_ids`,
    silently skipping (with a stderr note) any that can't be resolved --
    shared by both the main document and the cross-reference lookup
    below."""
    resolved: list[tuple[str, str]] = []
    for doc_id in document_ids:
        try:
            if s3_client is not None:
                bucket, key = resolve_bucket_key_with_s3_probe(doc_id, manifest, s3_client)
            else:
                bucket, key = resolve_bucket_key(doc_id, manifest)
        except ValueError as exc:
            print(f"skipping document_id={doc_id!r}: {exc}", file=sys.stderr)
            continue
        resolved.append((bucket, key))
    return resolved


def _as_audit_key(resolved: list[tuple[str, str]]) -> tuple[str, str | list[str]] | None:
    """Collapse a list of (bucket, key) pairs into the single
    `(bucket, key_or_key_list)` shape `AuditRequest`/`ReferenceDocument`
    expect -- same bucket-grouping logic `convert()` already used for the
    main document, reused here for reference documents too. Returns None
    if nothing resolved. Only the first bucket's keys are kept if more
    than one bucket is somehow present (practically always a single
    bucket; see `convert()`'s own note on this)."""
    if not resolved:
        return None
    first_bucket = resolved[0][0]
    keys = [key for bucket, key in resolved if bucket == first_bucket]
    return first_bucket, (keys[0] if len(keys) == 1 else keys)


def _build_reference_index(
    raw_requests: list[dict],
    manifest: dict,
    s3_client=None,
    canonical_rules: dict[str, list[str]] | None = None,
) -> dict[str, tuple[str, str | list[str]]]:
    """document_type -> resolved (bucket, key) for every document_type
    that appears as a value anywhere in `_CROSS_REFERENCE_RULES`, or (when
    `canonical_rules` is given -- see `load_canonical_cross_reference_rules()`)
    as a mapped candidate for any spec actually present in `raw_requests`.
    Built from ALL requests (not filtered by `--document-type`), so a
    reference source document is available even when the caller only
    asked to convert a different, unrelated document_type.

    Candidate types in `_MANIFEST_ONLY_REFERENCE_TYPES` are resolved
    directly from the manifest's own `category.category_name` instead,
    since they're never their own graded `document_requests` entry (see
    that constant's docstring) -- there is no `document_ids` list on any
    `raw_requests` entry to read for them."""
    needed_types = {
        dt
        for rules in (_CROSS_REFERENCE_RULES, _ADDITIONAL_REFERENCES)
        for candidates in rules.values()
        for dt in candidates
    }
    if canonical_rules:
        for req in raw_requests:
            for spec in req.get("specifications_unsatisfied", req.get("specifications", [])):
                for candidate in canonical_rules.get(_spec_text(spec), []):
                    needed_types.add(candidate)
    index: dict[str, tuple[str, str | list[str]]] = {}
    for dt in needed_types & _MANIFEST_ONLY_REFERENCE_TYPES:
        doc_ids = _find_manifest_document_ids_by_category(manifest, dt)
        resolved = _resolve_document_ids(doc_ids, manifest, s3_client)
        audit_key = _as_audit_key(resolved)
        if audit_key is not None:
            index[dt] = audit_key
    for req in raw_requests:
        dt = req.get("document_type", "")
        if dt not in needed_types or dt in index:
            continue
        resolved = _resolve_document_ids(req.get("document_ids", []), manifest, s3_client)
        audit_key = _as_audit_key(resolved)
        if audit_key is not None:
            index[dt] = audit_key
    return index


def _extract_loan_facts(final_output: dict, eligibility: dict | None) -> dict:
    """Pull the small set of real, structured loan-level facts available
    from this pipeline's own inputs -- for `AuditRequest.loan_facts` (see
    `ocr_auditor/contracts.py`), NOT a reimplementation of
    predicted-conditions' own `tools/merger_tools.py::_build_reference_context()`
    (that function lives in a different repo/package and isn't importable
    here; this is deliberately a small, independent subset built straight
    from the same two fixture files `main()` already loads).

    Real-data check (round-6 UAT accuracy follow-up, 2026-12-10) against
    all 4 real loans found `scenario_summary.closing_date` is `None` for
    every one of them in the STRUCTURED inputs this function reads
    (`final_output`/`eligibility.json`) -- genuinely absent from those two
    files, so still deliberately NOT included here (don't fabricate a
    fact these particular inputs don't have). UPDATE (round-7 follow-up,
    same day): the closing/note date is NOT universally unrecoverable
    overall, just not in these two structured files -- it's directly
    stated on raw source documents (Closing Disclosure/Mortgage Note) for
    2 of the 4 loans checked. See `_CROSS_REFERENCE_RULES`'s "Appraisal
    Report"/"Appraisal Delivery Confirmation"/"Government-Issued Photo ID"
    entries below for how that gets surfaced instead -- as a
    `reference_documents` attachment (full source text for the judge to
    read the date off of directly), not a `loan_facts` scalar, since
    picking the single right date out of possibly-conflicting document
    revisions needs the judge's own reasoning (see SYSTEM_PROMPT), not a
    value this function could respond with on its own. Borrower name and
    subject property address, by contrast, ARE populated for every real
    loan checked:
      - `borrower_first_name`/`borrower_last_name` (from `eligibility.json`'s
        `application_data`, when `--eligibility` is supplied) -- confirmed
        non-null in all 4 real loans. Real-data analysis found ~7 specs
        across Flood Hazard Determination/Hazard Insurance/W2 asking the
        document to show "names of borrowers that reflect the same as the
        note" with no other evidence path at all.
      - `scenario_summary.property.address` (from `final_output` itself,
        no extra file needed) -- confirmed non-null in all 4 real loans.
        Real-data analysis found ~14 specs across UCDP SSR/Property Tax
        Certificate/Payoff Statement/Flood Hazard Determination/Condo PUD
        Questionnaire/LOE for HOA Dues asking the document to show a
        property address that matches the subject property.

    `eligibility` is optional (default None) -- omitting it (or passing a
    dict with no usable `application_data`) just means `borrower_names`
    is left out, same as before this function existed.
    """
    facts: dict = {}

    scenario_summary = (
        final_output.get("scenario_summary") if isinstance(final_output, dict) else None
    ) or {}
    address = (scenario_summary.get("property") or {}).get("address")
    if address:
        facts["subject_property_address"] = address

    numbers = scenario_summary.get("numbers") or {}
    for src_key, out_key in (("loan_amount", "loan_amount"), ("purchase_price", "purchase_price")):
        val = numbers.get(src_key)
        if val not in (None, "", [], "unknown"):
            facts[out_key] = val

    application_data = (eligibility or {}).get("application_data") or {}
    first = application_data.get("borrower_first_name")
    last = application_data.get("borrower_last_name")
    borrower_names = []
    if first or last:
        borrower_names.append(" ".join(part for part in (first, last) if part))
    co_borrower = application_data.get("co_borrower")
    if isinstance(co_borrower, dict):
        co_first = co_borrower.get("borrower_first_name") or co_borrower.get("first_name")
        co_last = co_borrower.get("borrower_last_name") or co_borrower.get("last_name")
        if co_first or co_last:
            borrower_names.append(" ".join(part for part in (co_first, co_last) if part))
    if borrower_names:
        facts["borrower_names"] = borrower_names

    return facts


def convert(
    final_output: dict,
    manifest: dict,
    document_type: str | None,
    s3_client=None,
    eligibility: dict | None = None,
    canonical_specs_path=None,
) -> list[dict]:
    """`s3_client` is optional (default None, exact prior pure/offline
    behavior) -- pass a boto3 S3 client (see `main()`'s `--probe-s3`) to
    additionally resolve `uploads/...`-sourced documents via
    `resolve_bucket_key_with_s3_probe()`.

    Multiple resolvable `document_ids` on the same document_request are
    now combined into a single `AuditRequest` (list-shaped `key`) instead
    of one independent request per document_id -- see module docstring.

    Also attaches `reference_documents` (see `ocr_auditor/contracts.py`'s
    `ReferenceDocument`) for document_types covered by
    `_CROSS_REFERENCE_RULES` above, when the matching reference source is
    present and resolvable in this same loan. `canonical_specs_path`
    (optional, see `main()`'s `--canonical-specs`) additionally folds in
    predicted-conditions' own per-spec `cross_references` -- see
    `load_canonical_cross_reference_rules()` above."""
    raw_requests = (
        final_output["document_requests"]
        if isinstance(final_output, dict) and "document_requests" in final_output
        else final_output
    )

    loan_facts = _extract_loan_facts(
        final_output if isinstance(final_output, dict) else {}, eligibility
    )
    canonical_rules = load_canonical_cross_reference_rules(canonical_specs_path)
    reference_index = _build_reference_index(
        raw_requests, manifest, s3_client, canonical_rules=canonical_rules
    )

    audit_requests = []
    for req in raw_requests:
        req_doc_type = req.get("document_type", "")
        if document_type and req_doc_type.strip().lower() != document_type.strip().lower():
            continue

        raw_specs = req.get("specifications_unsatisfied", req.get("specifications", []))
        specs = [_spec_text(spec) for spec in raw_specs]

        resolved = _resolve_document_ids(req.get("document_ids", []), manifest, s3_client)
        if not resolved:
            # See _PRIMARY_DOCUMENT_FALLBACK's docstring -- some
            # document_types (FNMA Form 1007) are legitimately satisfied
            # by a document that was never tracked as THEIR OWN
            # document_ids (the evidence lives inside a different
            # document_type's own physical file). Without this, such a
            # request is silently dropped and never judged at all.
            fallback_type = _PRIMARY_DOCUMENT_FALLBACK.get(req_doc_type)
            if fallback_type:
                fallback_doc_ids = _find_manifest_document_ids_by_category(manifest, fallback_type)
                resolved = _resolve_document_ids(fallback_doc_ids, manifest, s3_client)
        if not resolved:
            continue

        # Group by bucket -- AuditRequest's list-shaped `key` shares one
        # bucket per request (see contracts.py's AuditKey docstring).
        # Practically always a single bucket; keep this safe if that ever
        # isn't true rather than assuming it.
        buckets_in_order: list[str] = []
        keys_by_bucket: dict[str, list[str]] = {}
        for bucket, key in resolved:
            if bucket not in keys_by_bucket:
                buckets_in_order.append(bucket)
                keys_by_bucket[bucket] = []
            keys_by_bucket[bucket].append(key)

        # Two independent reference-candidate sources, each with its own
        # semantics, merged into one deduplicated (by label) list:
        #   1. The hand-curated `_CROSS_REFERENCE_RULES`, keyed by this
        #      request's whole document_type -- "first available
        #      candidate wins" (unchanged from before canonical_rules
        #      existed, see that break below).
        #   2. Per spec actually on THIS request, whatever predicted-
        #      conditions' own canonical_doc_specs.json `cross_references`
        #      resolves to (see `canonical_rules` /
        #      `load_canonical_cross_reference_rules()`) -- ALL resolvable
        #      candidates are attached (not first-wins), since different
        #      specs on the same request can legitimately need different
        #      reference documents (e.g. "EMD Check" needs the Purchase
        #      Contract for its amount spec AND the Bank Statement for its
        #      cleared-funds spec -- two different facts, two different
        #      sources).
        reference_documents = []
        seen_labels: set[str] = set()

        def _add_reference(candidate_type: str) -> bool:
            ref = reference_index.get(candidate_type)
            if ref is None:
                return False
            ref_bucket, ref_key = ref
            label = _REFERENCE_LABEL_OVERRIDES.get(candidate_type, candidate_type)
            if label in seen_labels:
                return True
            seen_labels.add(label)
            reference_documents.append({"label": label, "bucket": ref_bucket, "key": ref_key})
            return True

        for candidate_type in _CROSS_REFERENCE_RULES.get(req_doc_type, []):
            if _add_reference(candidate_type):
                break  # first available candidate wins, see rule docstring
        for candidate_type in _ADDITIONAL_REFERENCES.get(req_doc_type, []):
            _add_reference(candidate_type)

        if canonical_rules:
            for spec_text in specs:
                for candidate_type in canonical_rules.get(spec_text, []):
                    _add_reference(candidate_type)  # attach every resolvable one, no break

        for bucket in buckets_in_order:
            keys = keys_by_bucket[bucket]
            audit_request = {
                "bucket": bucket,
                "key": keys[0] if len(keys) == 1 else keys,
                "document_type": req_doc_type,
                "specifications_unsatisfied": specs,
            }
            if reference_documents:
                audit_request["reference_documents"] = reference_documents
            if loan_facts:
                audit_request["loan_facts"] = loan_facts
            audit_requests.append(audit_request)

    return audit_requests


def _build_s3_client():
    """Mirrors `ocr_auditor.ocr_fetcher.S3OCRTextFetcher.from_env()`'s
    credential wiring -- local import, kept optional, so this script has
    no boto3/AWS dependency at all unless `--probe-s3` is actually used."""
    import os

    import boto3  # local import -- keep boto3 optional for the default path

    access_key_id = os.environ.get("TASK_TILE_S3_ACCESS_KEY")
    secret_access_key = os.environ.get("TASK_TILE_S3_SECRET_KEY")
    if not access_key_id or not secret_access_key:
        print(
            "--probe-s3 requires TASK_TILE_S3_ACCESS_KEY/TASK_TILE_S3_SECRET_KEY "
            "to be set (see auditor-predicted-conditions/.env)",
            file=sys.stderr,
        )
        sys.exit(1)
    return boto3.client(
        "s3",
        region_name=os.environ.get("TASK_TILE_S3_REGION", "us-west-2"),
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--final-output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--document-type",
        default=None,
        help="Only convert document_requests with this exact document_type. Omit for all.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--eligibility",
        type=Path,
        default=None,
        help=(
            "Optional path to predicted-conditions' eligibility.json for this "
            "same loan -- supplies borrower_names for AuditRequest.loan_facts "
            "(see _extract_loan_facts()). Omit to leave loan_facts limited to "
            "what final_output's own scenario_summary already has (subject "
            "property address, loan amount, purchase price)."
        ),
    )
    parser.add_argument(
        "--probe-s3",
        action="store_true",
        help=(
            "Also resolve 'uploads/...'-sourced documents (no derivable OCR "
            "key) via live, read-only S3 HeadObject probes -- see module "
            "docstring. Requires TASK_TILE_S3_ACCESS_KEY/TASK_TILE_S3_SECRET_KEY."
        ),
    )
    parser.add_argument(
        "--canonical-specs",
        type=Path,
        default=None,
        help=(
            "Optional path to predicted-conditions' own "
            "data/canonical_doc_specs.json -- additionally folds in ITS "
            "per-spec `cross_references` (see "
            "load_canonical_cross_reference_rules()) alongside this "
            "script's own hand-curated _CROSS_REFERENCE_RULES. Read-only, "
            "no import; omit to leave reference_documents exactly as "
            "before this feature existed."
        ),
    )
    args = parser.parse_args()

    final_output = json.loads(args.final_output.read_text())
    manifest = json.loads(args.manifest.read_text())
    eligibility = json.loads(args.eligibility.read_text()) if args.eligibility else None

    s3_client = _build_s3_client() if args.probe_s3 else None
    audit_requests = convert(
        final_output,
        manifest,
        args.document_type,
        s3_client=s3_client,
        eligibility=eligibility,
        canonical_specs_path=args.canonical_specs,
    )

    out = json.dumps({"audit_requests": audit_requests}, indent=2)
    if args.output:
        args.output.write_text(out)
        print(f"Wrote {len(audit_requests)} audit_requests to {args.output}", file=sys.stderr)
    else:
        print(out)


if __name__ == "__main__":
    main()
