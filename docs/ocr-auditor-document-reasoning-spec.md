# OCR Auditor Agent — Document-Level Reasoning Extension

> This copy is vendored into `auditor-predicted-conditions` (this repo) as
> the design doc this repo implements. Source of truth / origin:
> `predicted-conditions/docs/ocr-auditor-document-reasoning-spec.md` in the
> sibling `predicted-conditions` repo.

A proposed extension to the **OCR Auditor Agent** (this repo, see
[`docs/ocr-auditor-agent-spec.md`](./ocr-auditor-agent-spec.md) for the base
design) so it also produces the short, document-level "why is this still open"
paragraph `predicted-conditions` currently generates itself from sparse
metadata — grounded instead in the **full raw OCR text** this auditor already
reads, plus its own re-judged, evidence-quoted verdicts.

---

## Table of Contents

- [Why this is needed](#why-this-is-needed)
- [What predicted-conditions does today](#what-predicted-conditions-does-today)
- [Why the auditor can do this more accurately](#why-the-auditor-can-do-this-more-accurately)
- [Proposed contract changes](#proposed-contract-changes)
- [Generation approach](#generation-approach)
- [Wording rules (shared with predicted-conditions)](#wording-rules-shared-with-predicted-conditions)
- [How predicted-conditions would consume this](#how-predicted-conditions-would-consume-this)
- [Open questions / risks](#open-questions--risks)

---

## Why this is needed

`predicted-conditions` generates one short paragraph per document_request that
still has open (unsatisfied) specifications — `dr["reasoning"]` /
`display["reasoning"]` — explaining why the document is required, what's
already confirmed, and the single most important concrete gap in the
submitted evidence (see that repo's `tools/merger_tools.py`,
`_llm_summarize_document_requirements`).

That function is built on exactly the same sparse `metadata` extraction the
base OCR Auditor spec already identified as the root limitation of
predicted-conditions' satisfaction checking (see that spec's
["Why this is needed"](./ocr-auditor-agent-spec.md#why-this-is-needed) — a
40-page Appraisal Report reduced to 4 extracted fields, etc.). So the
reasoning paragraph inherits the same blind spot: it can only describe gaps
in terms of what the sparse metadata happens to contain, not what the actual
document does or doesn't say. Concretely, it can say *"the submitted letter
doesn't identify a title insurance underwriter as the issuer"* only because
`issuer` happens to be one of the handful of extracted metadata fields — it
has no way to notice, say, that the letter's own body text actually does name
the underwriter three paragraphs down, just not in a field the sparse
template captured.

This repo already re-reads the full OCR text and re-judges every unsatisfied
spec against it, producing a real `evidence_quote` per specification. It is a
strictly better-informed place to generate this same reasoning paragraph than
predicted-conditions' own sparse-metadata pass.

---

## What predicted-conditions does today

From `tools/merger_tools.py` (`_DOC_REQUIREMENTS_SUMMARY_INSTRUCTIONS`,
current as of 15 Dec 2026, in that repo):

- **Trigger**: generated only for a document_request that has ≥1 open
  (unsatisfied) specification. A fully satisfied document gets no reasoning
  (nothing left to explain).
- **Scope**: ONE paragraph per document (not per-spec), covering the FULL
  picture — both already-confirmed specs and still-open ones together.
- **Length**: 2 sentences, 3 as an absolute ceiling (tightened 15 Dec 2026
  from an earlier, too-long 3-5 sentence target).
- **Content**: (1) opens with a brief why-this-document-is-required, (2)
  briefly notes what's confirmed if anything, then (3) names ONLY the single
  most important concrete gap — never a field-by-field checklist, never a
  document-by-document description when multiple physical documents were
  submitted.
- **Guarantee**: LLM call → one retry → deterministic fallback paragraph.
  Never leaves an open-spec document without some reasoning text.
- **Input available to it**: the document's own sparse `extracted_fields`,
  the satisfied/open specification text lists, and why the document is
  required (`reasons_needed`). **No raw OCR text at all.**

---

## Why the auditor can do this more accurately

For any document this repo is asked to audit, it already has in hand:

1. The document's **full raw OCR text** (all pages), not a 4-25 field sparse
   template.
2. Its own **re-judged verdict per specification** (`satisfied` /
   `unsatisfied` / `needs_review`), each with a real `confidence` and a
   verbatim `evidence_quote` where one exists — i.e. it already knows
   *exactly* what the document's own text does and doesn't support, spec by
   spec, before any reasoning paragraph is written.
3. Optionally, `loan_facts` and `reference_documents` (see
   `ocr_auditor/contracts.py`) for cross-document/cross-loan-fact
   specifications.

A reasoning paragraph generated from this is not a restatement of a sparse
field dict — it can cite the actual evidence_quote behind the single most
important open gap (e.g. *"the letter's signature block identifies Beaudette
and Swain, LLC as closing agent, but the text never identifies them as, or
names, the title insurance underwriter"* instead of the sparse-metadata
version's vaguer *"the extracted data does not identify a title insurance
underwriter as the issuer"*).

---

## Proposed contract changes

In `ocr_auditor/contracts.py`:

```python
class AuditRequest(BaseModel):
    ...
    # NEW, opt-in. Already-confirmed specification text for this same
    # document_request from predicted-conditions' own first pass (NOT
    # re-judged by this auditor -- for reasoning-paragraph context only, so
    # it can mention what's already confirmed without re-auditing it).
    # Mirrors predicted-conditions' own satisfied_specs/open_specs split in
    # _llm_summarize_document_requirements. Omitted/empty preserves
    # existing behavior exactly (reasoning covers only this audit's own
    # findings).
    specifications_satisfied: Optional[list[str]] = None

    # NEW, opt-in. Same shape/purpose as the "Why This Document Is Needed"
    # input to predicted-conditions' _llm_summarize_document_requirements
    # (joined from that document_request's own reasons_needed). Omitted
    # means the reasoning paragraph (if generated) skips the
    # why-it's-required opening clause.
    reasons_needed: Optional[list[str]] = None


class DocumentAuditResult(BaseModel):
    ...
    # NEW. One short (2-3 sentence) paragraph in the same style as
    # predicted-conditions' dr["reasoning"] -- see "Wording rules" below.
    # Populated ONLY when this document has at least one unsatisfied or
    # needs_review verdict after THIS audit (a document the audit fully
    # clears has nothing left to explain -- mirrors predicted-conditions'
    # own "only generate when something is still open" trigger). None
    # when every verdict came back "satisfied", or when reasoning
    # generation wasn't requested/failed after its retry.
    reasoning: Optional[str] = None
```

---

## Generation approach

**Recommended: extend the existing judge call, don't add a second LLM
round-trip.** The judge call already has the full OCR text in context for
this document; add one more field to the SAME structured-output schema
(`JudgeResponse` in `ocr_auditor/judge.py`) rather than re-sending the OCR
text in a follow-up call:

```python
class JudgeResponse(BaseModel):
    verdicts: list[RawVerdict]
    # NEW. See SYSTEM_PROMPT addition below for the generation rules.
    # Optional so a model that doesn't comply, or a case where it isn't
    # applicable, degrades to "no reasoning" rather than failing
    # the whole judge call.
    reasoning: Optional[str] = None
```

`judge_document()` already loops over `response.verdicts` to build the
`SpecVerdict` list — it would additionally read `response.reasoning`
once per document and attach it to the result, with the same "only when ≥1
verdict isn't satisfied" gate predicted-conditions uses, applied to this
audit's OWN post-judge verdicts (not the pre-audit unsatisfied list it was
handed) — this is important: a spec the sparse pass flagged unsatisfied that
this audit's full-text read upgrades to `satisfied` should NOT still be
treated as an open gap in the reasoning paragraph.

This needs `build_user_prompt()` (`ocr_auditor/prompts.py`) to also render
`specifications_satisfied` and `reasons_needed` when present (new, small,
opt-in template blocks — same additive pattern as the existing
`LOAN_FACTS_NOTE_TEMPLATE`/`REFERENCE_DOCUMENTS_NOTE_TEMPLATE`), and
`SYSTEM_PROMPT` to carry the reasoning-generation rules (see next section) —
written to apply only when those optional fields are actually supplied, so
every existing caller/test that doesn't send them sees byte-identical
behavior to today, exactly like every other optional block in that prompt.

**Fallback consideration**: if combining per-spec adjudication and
document-level summarization in one structured-output call proves unreliable
in practice (lower per-field compliance on complex multi-section schemas is
a real, previously-observed failure mode in this same file — see `judge.py`'s
own notes on `gpt-5`'s structured-output flakiness), fall back to a second,
cheap follow-up call that reuses the OCR text block already in context (same
message history) plus the now-known verdicts, instead of combining into one
schema. Not resolved by this spec — flagged as an implementation-time
decision, not a blocker to designing the contract above.

---

## Wording rules (shared with predicted-conditions)

To keep the tone and format identical regardless of which system actually
produced a given document's reasoning (since predicted-conditions' own
`_llm_summarize_document_requirements` remains the fallback for documents
this auditor never covers — see below), reuse the same rules verbatim as
predicted-conditions' `tools/merger_tools.py`
`_DOC_REQUIREMENTS_SUMMARY_INSTRUCTIONS` (current as of 15 Dec 2026):

- 2 sentences is the target; 3 is the absolute ceiling.
- Opens with a short phrase on why the document is required (only if
  `reasons_needed` was supplied).
- Briefly notes what's confirmed (if anything — from `specifications_satisfied`
  plus any specs THIS audit itself confirmed), then names the single most
  important concrete gap — not every gap.
- If nothing was submitted at all (no OCR text / fetch failed), say that
  plainly instead of describing what a document that doesn't exist is
  missing — this case should defer to predicted-conditions' own version
  entirely (this auditor has nothing more to add when there's no text to
  read).
- Never list or describe multiple submitted artifacts one by one, never
  enumerate every missing field.
- Never invent a detail/date/quote not actually present in the OCR text.
- No filler ("In conclusion", "It is important to note").
- Ground the named gap in a real quote or fact from the OCR text where
  possible (this is the one rule stricter than predicted-conditions' own
  version, since this auditor — unlike the sparse-metadata pass — actually
  has text to ground it in).

---

## How predicted-conditions would consume this

Per the base spec's own stated philosophy, the two systems stay **decoupled
by the data contract, not by shared code** — this section is a downstream
integration note for the `predicted-conditions` repo, not something this
repo needs to build as part of this contract change itself:

- When an `AuditReport` is available for a loan, a
  `DocumentAuditResult.reasoning` that is non-null **should
  override** that document_request's own `dr["reasoning"]` /
  `display["reasoning"]` in `predicted-conditions` — it is strictly
  better-grounded.
- When this auditor hasn't run for a loan yet, or a specific document's
  `reasoning` came back `None` (fully satisfied after audit, or
  generation failed), predicted-conditions' own
  `_llm_summarize_document_requirements` output remains the reasoning shown
  — i.e. this is a **tiered fallback**, not a hard dependency. This auditor
  stays genuinely optional and read-only with respect to that pipeline,
  exactly as the base spec requires.
- `AuditRequest.specifications_satisfied` / `reasons_needed` (new, opt-in
  inputs above) would be populated directly from the same
  `satisfied_specifications` / `reasons_needed` fields already present on
  each `document_requests[]` entry predicted-conditions produces — no new
  data needs to be generated upstream for this half of the contract either.
- `AuditRequest.loan_facts` (already defined, see `contracts.py`'s docstring
  example listing `note_date`/`closing_date`) is a natural fit for
  predicted-conditions' `tools.merger_tools._build_reference_context`'s
  `loan_facts` output — including its `closing_date` (now the REAL,
  scheduled ClosingDate when available, per that repo's 15 Dec 2026 MISMO
  cross-check fix), `note_rate`, `fico`, and `dti` — giving this auditor's
  judge call the same authoritative, eligibility-locked facts to compare
  document text against that predicted-conditions' own satisfaction check
  now uses.

---

## Open questions / risks

1. **Combined-schema reliability** (see "Generation approach" above) —
   whether asking for `reasoning` in the same structured-output
   call as 20+ per-spec verdicts degrades either output's quality/compliance
   needs to be checked empirically before committing to the single-call
   design over the two-call fallback.
2. **Staleness of `specifications_satisfied`** — these are predicted-conditions'
   OWN already-confirmed specs from its sparse-metadata pass, not re-verified
   by this auditor against the full OCR text. The reasoning paragraph should
   phrase these as "already confirmed" (per the original pass), not imply
   this auditor itself re-checked them — wording the system prompt correctly
   here matters so it doesn't inadvertently vouch for something it never
   actually read.
3. **Same OCR-availability gap as the base spec** — the base spec's own
   [Open question #2](./ocr-auditor-agent-spec.md#open-questions--risks)
   (roughly 40% of sampled real `manifest_json` payloads have no `artifacts`
   array at all, so OCR text can't be resolved) applies identically here:
   for those loans, no `reasoning` can ever be generated, and
   predicted-conditions' own sparse-metadata version remains the only
   reasoning available — reinforcing that this must stay a tiered fallback,
   never a hard dependency.
4. **Multi-document-type batching** — if a loan has many documents each
   needing both per-spec judging AND a reasoning paragraph, confirm the
   added `reasoning` field doesn't meaningfully change the
   "batch by document, not by spec" cost/latency math from the base spec.
