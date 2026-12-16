"""
Pydantic models for the auditor's input and output data contracts.

Simplified "direct key" contract: the caller (predicted-conditions) already
knows exactly which OCR artifact backs a given document_request -- it has
its own manifest access -- so this repo no longer resolves document_ids
against a manifest itself. The input is just the OCR artifact's exact S3
location (`bucket` + `key`) plus the specifications to adjudicate against
it; there is no manifest-resolution step in this pipeline at all.

(An earlier version of this contract took `document_type` +
`document_ids` + a full `manifest.json` and resolved OCR locations itself
-- see git history / `scripts/manifest_to_audit_requests.py` for that
derivation logic, now kept only as a local dev/test convenience for
building `AuditRequest`s out of existing manifest+final_output fixtures.)
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

# "needs_review" added alongside the original binary satisfied/unsatisfied:
# real-data analysis (round-6 UAT accuracy follow-up, 2026-12-10) found ~25
# specs across 4 real loans where the model answered "satisfied" with a real
# `evidence_quote` but confidence just under CONFIDENCE_THRESHOLD -- e.g.
# Hazard Insurance "coverage must be in the amount of the lesser of UPB or
# 100% RCC" at confidence 0.65 with the RCC amount quoted. Collapsing those
# straight to "unsatisfied" (the old behavior) throws away a real, evidenced
# near-miss signal that's much more actionable for a human reviewer than a
# generic "unsatisfied". See `judge._apply_confidence_gate()` for exactly
# when this is assigned -- the model itself never outputs "needs_review"
# directly (see `judge.RawVerdict.verdict`), only "satisfied"/"unsatisfied";
# this third value is purely a post-hoc relabeling of a low-confidence
# "satisfied" call that still has supporting evidence.
Verdict = Literal["satisfied", "unsatisfied", "needs_review"]

# A document_type may have been OCR'd into more than one separate blob --
# e.g. a multi-page Bank Statement submitted as several individual files
# rather than one combined artifact. `key` accepts either a single string
# (the common case, unchanged from before) or a list of strings when the
# same document_type/specifications_unsatisfied/borrower need to be
# checked against several OCR artifacts combined into one logical document.
# All keys in a list share the single `bucket` on the same AuditRequest --
# if documents ever need per-key buckets too, that's a future extension,
# not covered here (not requested yet).
AuditKey = Union[str, list[str]]

# Purely a pass-through tag: the auditor never reads or branches on this --
# it's just carried from AuditRequest to the matching DocumentAuditResult so
# the caller (predicted-conditions) can tell which borrower's copy of a
# document a given result row belongs to, for loan files where both the
# primary borrower and a coborrower each submit their own copy of the same
# document_type (e.g. two separate Bank Statement audits in one batch).
Borrower = Literal["primary", "coborrower"]

# A verdict can only be "satisfied" when the judge's own confidence meets
# this bar; anything below it is downgraded (see NEEDS_REVIEW_THRESHOLD
# below and judge._apply_confidence_gate()), so a shaky/ambiguous call
# never slips through as a pass.
CONFIDENCE_THRESHOLD = 0.8

# A "satisfied" call that doesn't clear CONFIDENCE_THRESHOLD is downgraded
# to "needs_review" (not all the way to "unsatisfied") when its confidence
# is still at or above this bar AND the model backed it with a real
# `evidence_quote` -- i.e. the model found something that looks relevant,
# it just isn't sure enough to call it a clean pass. Below this bar (or
# with no evidence_quote at all), it's downgraded all the way to
# "unsatisfied" instead, same as before this tier existed -- low confidence
# with nothing to point to is a generic "can't tell", not a specific
# near-miss worth flagging for review. Chosen as the midpoint between "no
# signal" and CONFIDENCE_THRESHOLD based on where the real near-miss cases
# actually clustered (0.58-0.79); low-confidence-with-evidence rows below
# 0.5 observed in practice tended to be genuinely wrong readings, not
# near-misses, so 0.5 is deliberately not lower.
NEEDS_REVIEW_THRESHOLD = 0.5


class ReferenceDocument(BaseModel):
    """One *other* document attached purely as cross-reference context for
    the document actually being judged -- e.g. a Title Commitment's OCR
    text, attached to a Title Company E&O Insurance `AuditRequest` so the
    judge can compare the E&O cert's named title company against the one
    actually handling the transaction.

    This exists for the class of specs `loan_facts` can't cover: facts
    that live in prose inside *another document*, not in any structured
    loan-level field (so there's nothing to put in `loan_facts` -- the
    fact itself has to be extracted from text at judge time). Real-data
    analysis (round-6 UAT accuracy follow-up, 2026-12-10) found this exact
    pattern recurring identically across all 4 loans checked: "Title
    company name matches the title company handling this transaction" is
    unresolvable from the E&O cert alone, but the Title Commitment/Invoice
    for the same loan states that name directly.

    Fetched the same way as the main document (see `graph.py`'s
    `_fetch_node`) and rendered as a clearly separate, clearly labeled
    block in the prompt -- the judge is told explicitly to use these only
    for cross-referencing, never to adjudicate specifications against the
    reference document's own content (that's `loan_facts`'s job for
    structured facts, and a separate `AuditRequest` entirely if the
    reference document itself also needs its own specs checked).

    A best-effort fetch failure on a reference document does NOT fail the
    whole `AuditRequest` -- it's supplementary context, not the subject
    being judged; see `graph.py`'s `_fetch_node`.
    """

    label: str = Field(
        description="Short human-readable tag for this reference document "
        "(e.g. 'Title Commitment', 'Closing Disclosure'), shown verbatim "
        "in the prompt so the judge can tell which fact came from where."
    )
    bucket: str
    key: AuditKey


class AuditRequest(BaseModel):
    """One document to audit: its exact OCR artifact location(s) plus the
    specifications an earlier sparse-metadata pass marked unsatisfied.

    `specifications_unsatisfied` matches the field name used by real
    production `document_request`s; `specifications` (plain list of
    strings) is also accepted as an alias for convenience/older samples.

    `key` is usually a single string, but accepts a list of strings when
    the same logical document was OCR'd into multiple separate artifacts
    (e.g. a multi-file Bank Statement) -- all of them are fetched and
    combined into one document before judging, still producing exactly one
    `DocumentAuditResult` with one verdict per specification, same as the
    single-key case. See `AuditKey`'s docstring above.
    """

    bucket: str
    key: AuditKey
    document_type: str = ""
    specifications_unsatisfied: list[str] = Field(default_factory=list)
    borrower: Optional[Borrower] = Field(
        default=None,
        description="Opt-in, purely a pass-through -- see Borrower's docstring above.",
    )
    loan_facts: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Opt-in, small set of loan-level facts (e.g. borrower_names, "
            "property_address, loan_amount, note_date, closing_date) that "
            "the single document's own OCR text can never contain but that "
            "many specifications ask the document to be checked AGAINST -- "
            "e.g. 'names reflect the same as the note', 'ID must remain "
            "valid through the anticipated closing date', 'coverage must "
            "equal the lesser of the unpaid principal balance or 100% "
            "RCC'. Real-data analysis found dozens of specs like these "
            "stuck at moderate confidence purely because the judge had no "
            "loan-level context to compare the document's own content "
            "against -- see `prompts.build_user_prompt()`'s LOAN FACTS "
            "block. Caller-supplied, opt-in: omitted/empty entirely "
            "preserves the exact prior single-document-only prompt."
        ),
    )
    reference_documents: Optional[list[ReferenceDocument]] = Field(
        default=None,
        description=(
            "Opt-in list of OTHER documents attached purely as "
            "cross-reference context (see ReferenceDocument's docstring "
            "above) -- for facts that live in another document's prose "
            "rather than any structured loan-level field (loan_facts "
            "can't help there since there's nothing to put in it). "
            "Omitted/empty preserves the exact prior single-document-only "
            "prompt."
        ),
    )
    specifications_satisfied: Optional[list[str]] = Field(
        default=None,
        description=(
            "Opt-in. Already-confirmed specification text for this same "
            "document_request from predicted-conditions' own first "
            "(sparse-metadata) pass -- NOT re-verified by this auditor "
            "against the OCR text. Context for `reasoning` only "
            "(see docs/ocr-auditor-document-reasoning-spec.md): lets that "
            "paragraph mention what's already confirmed without implying "
            "this auditor itself re-checked it. Mirrors "
            "predicted-conditions' own satisfied_specifications/"
            "satisfied_requirements split. Omitted/empty preserves exact "
            "prior behavior (reasoning, if generated, only draws "
            "on this audit's own verdicts)."
        ),
    )
    reasons_needed: Optional[list[str]] = Field(
        default=None,
        description=(
            "Opt-in. Why this document is required at all (e.g. "
            "'Wholesale transactions require a Closing Protection Letter "
            "protecting the lender against closing-agent errors or "
            "fraud'), joined from predicted-conditions' own "
            "document_request.reasons_needed. Context for "
            "`reasoning` only -- see "
            "docs/ocr-auditor-document-reasoning-spec.md. Omitted means "
            "the reasoning paragraph (if generated) skips the "
            "why-it's-required opening clause, same as before this field "
            "existed."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "specifications_unsatisfied" not in data and "specifications" in data:
            data["specifications_unsatisfied"] = data["specifications"]
        return data

    @field_validator("key")
    @classmethod
    def _key_list_not_empty(cls, v: AuditKey) -> AuditKey:
        if isinstance(v, list) and not v:
            raise ValueError("key list must not be empty")
        return v

    @property
    def keys(self) -> list[str]:
        """Normalized list form of `key`, regardless of which shape was
        actually sent -- the one place other code should read from instead
        of branching on `isinstance(self.key, list)` itself."""
        return self.key if isinstance(self.key, list) else [self.key]


class SpecVerdict(BaseModel):
    """Per-specification output row. Deliberately lean: `reasoning` is used
    internally by the judge step (helps the model think, and is logged on
    failure) but is NOT part of this contract -- callers get the verdict,
    how confident it is, and the verbatim OCR evidence backing it, nothing
    more verbose than that."""

    specification: str
    verdict: Verdict
    confidence: float = 0.0
    evidence_quote: Optional[str] = Field(
        default=None,
        description="Verbatim excerpt from the OCR text supporting the verdict, or null",
    )


class DocumentAuditResult(BaseModel):
    """All verdicts produced for one `AuditRequest`, plus fetch bookkeeping
    so a failed S3 fetch is distinguishable from a genuinely-judged
    document. `verdicts` is always exactly one row per specification that
    was asked about -- every specification is persisted in the output
    regardless of its verdict (nothing is filtered out), so a caller never
    has to guess whether a missing spec means "satisfied" or "we didn't
    check"."""

    bucket: str
    key: AuditKey
    document_type: str = ""
    borrower: Optional[Borrower] = None
    fetched: bool
    error: Optional[str] = None
    verdicts: list[SpecVerdict] = Field(default_factory=list)
    reasoning: Optional[str] = Field(
        default=None,
        description=(
            "One short (2-3 sentence) document-level paragraph in the "
            "same style as predicted-conditions' own dr['reasoning'] / "
            "display['reasoning'] -- see "
            "docs/ocr-auditor-document-reasoning-spec.md. Populated ONLY "
            "when this document has at least one 'unsatisfied' or "
            "'needs_review' verdict after THIS audit's own judging -- a "
            "document the audit fully clears has nothing left to "
            "explain, same as predicted-conditions' own "
            "only-generate-when-something-is-still-open trigger. None "
            "when every verdict came back 'satisfied', when the document "
            "couldn't be fetched/judged at all, or when the model didn't "
            "produce one."
        ),
    )


class AuditReport(BaseModel):
    """Aggregate report rolled up across all `AuditRequest`s passed in."""

    generated_at: str
    document_results: list[DocumentAuditResult] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
