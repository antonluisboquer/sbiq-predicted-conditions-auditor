"""
LLM adjudication step, per docs/ocr-auditor-agent-spec.md (#audit-logic).

Sends one document's full OCR text plus its unsatisfied specifications to
the model in a single structured-output call and parses the response into a
list of `SpecVerdict`, one per specification requested.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from pydantic import BaseModel, Field

from .contracts import CONFIDENCE_THRESHOLD, NEEDS_REVIEW_THRESHOLD, SpecVerdict, Verdict
from .prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

# Long-context model: a 40-page appraisal's OCR text can be tens of
# thousands of tokens (spec #audit-logic "Long-context handling"). Override
# via the `model` kwarg / AUDITOR_MODEL env var (see api/main.py) if a
# different model is preferred.
#
# NOTE: this is no longer the default primary as of the gpt-5.6-luna
# switch below -- OPENROUTER_MODEL is the default primary now. This stays
# as the safety-net model used only when `_get_llm()` falls through to
# direct Anthropic construction (OPENROUTER_API_KEY missing/unusable, or
# an explicit `PRIMARY_PROVIDER=anthropic` pin).
DEFAULT_MODEL = "claude-sonnet-4-5-20250929"

# Cross-provider fallback (Tier 2), mirroring predicted-conditions'
# agent.py pattern exactly: if the primary Anthropic call fails with a
# transient/overload-shaped error, retry once against OpenAI instead of
# failing the whole document. Enabled only when OPENAI_API_KEY is set (see
# ocr_auditor/secrets.py) and langchain-openai is installed -- otherwise
# this is a complete no-op and primary failures propagate exactly as
# before. Override the model via OPENAI_FALLBACK_MODEL.
#
# NOTE: this Tier-2 path only ever fires when the primary is Anthropic
# (the default fallthrough construction below, or an explicit
# `PRIMARY_PROVIDER=anthropic` pin). Since OpenRouter (gpt-5.6-luna) is now
# the default primary, and `judge_document()` deliberately skips
# auto-fallback-construction whenever the primary is already OpenAI or
# OpenRouter (see that function's except block), the new default primary
# has NO Tier-2 fallback -- a retryable gpt-5.6-luna failure just
# propagates. This was a deliberate choice, not an oversight; revisit if
# that turns out to be too brittle in practice.
#
# "gpt-5.1" not "gpt-5": plain gpt-5's `.with_structured_output()` was
# observed to be flaky at this document's scale (~144K char OCR text, 22
# specs) -- identical prompt, ~1-in-3 runs silently returned ZERO verdicts
# (no exception, just an empty list -- see judge_document()'s fail-safe
# path, which would then report fabricated "unsatisfied, 0% confidence"
# results for every spec). gpt-5.1 ran the same prompt reliably (3/3 in
# testing) at the same price tier ($1.25/1M in, $10/1M out -- identical to
# gpt-5, not a price jump).
OPENAI_FALLBACK_MODEL = os.environ.get("OPENAI_FALLBACK_MODEL", "gpt-5.1")

# Third primary-provider option: OpenRouter, an OpenAI-API-compatible proxy
# in front of Claude (and other models) -- INCLUDING `openai/gpt-5.6-luna`,
# which is now the DEFAULT primary model (see `_primary_provider_mode()`
# below), not just an emergency escape hatch. Originally ported from
# predicted-conditions' identical setup (see that repo's
# docs/openrouter-integration.md) as a *second* escape hatch alongside
# PRIMARY_PROVIDER=openai, so one provider key going stale couldn't also
# take out the other override.
#
# ⚠️ UNVERIFIED as of this switch to gpt-5.6-luna (unlike the previous
# `anthropic/claude-sonnet-5.5` default, which was confirmed live
# end-to-end on 2026-11-19 -- see README.md). This OpenRouter workspace's
# guardrail was previously confirmed to ONLY allowlist
# `anthropic/claude-sonnet-5.5`; `anthropic/claude-sonnet-4.5` returned a
# 404 ("0 endpoints... matching your guardrail restrictions") when tried.
# It is NOT yet confirmed whether `openai/gpt-5.6-luna` is allowlisted
# there too -- check
# https://openrouter.ai/workspaces/predicted-conditions/guardrails and/or
# run a real end-to-end call before relying on this in production. If
# gpt-5.6-luna isn't allowlisted, every judge call will 404 and -- per the
# note above DEFAULT_MODEL -- there is deliberately no Tier-2 fallback for
# this default primary, so that 404 would take the whole service down
# until PRIMARY_PROVIDER is flipped to "anthropic" or "openai".
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-5.6-luna")
OPENROUTER_MAX_TOKENS = int(os.environ.get("OPENROUTER_MAX_TOKENS", "8192"))

# Same retryable-status/keyword heuristic as predicted-conditions' agent.py
# _is_retryable() -- deliberately NOT a blanket "any exception falls back"
# policy, so e.g. a bad/invalid API key or a malformed request still fails
# loudly instead of masking a real bug behind a silent provider switch.
_RETRYABLE_STATUS = {429, 500, 502, 503, 529}
_TRANSIENT_KEYWORDS = (
    "overload",
    "rate_limit",
    "ratelimit",
    "timeout",
    "connection",
    "serviceunavailable",
    "service_unavailable",
    "internalserver",
    "internal_server",
    "api_error",
    "apierror",
)


def _is_retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in _RETRYABLE_STATUS:
        return True
    text = str(exc).lower()
    return any(keyword in text for keyword in _TRANSIENT_KEYWORDS)


# Primary-provider override -- set PRIMARY_PROVIDER=anthropic or
# PRIMARY_PROVIDER=openai to pin to that provider instead of the default
# below, bypassing OpenRouter construction altogether. Mirrors
# predicted-conditions' agent.py mechanism. Originally this override
# existed for the opposite scenario (a revoked/invalid ANTHROPIC_API_KEY
# hard-failing every request with a non-retryable 401, which never even
# reaches judge_document()'s Tier-2 fallback) -- now that OpenRouter
# (gpt-5.6-luna) is the default primary, these two explicit pins are the
# escape hatches if *that* default has problems (e.g. the OpenRouter
# guardrail rejecting gpt-5.6-luna -- see the ⚠️ note above OPENROUTER_MODEL).
# A plain Lambda env var update, no redeploy needed.
def _primary_provider_mode() -> str:
    """Which provider `_get_llm()` will actually try to construct a client
    for: one of `"anthropic"`, `"openai"`, or `"openrouter"`.

    This is the single source of truth both `_get_llm()` and
    `judge_document()`'s "don't fall back onto the provider you're already
    running on" guard key off of -- see each for how they use it.
    `_use_openai_primary()` below is kept as a thin boolean wrapper purely
    for backwards compatibility with existing call sites/tests.
    """
    primary_provider = os.environ.get("PRIMARY_PROVIDER", "").strip().lower()
    if primary_provider == "openrouter":
        return "openrouter"
    if primary_provider == "openai":
        return "openai"
    if primary_provider == "anthropic":
        return "anthropic"
    # No explicit (recognized) override: OpenRouter (-> gpt-5.6-luna, see
    # OPENROUTER_MODEL) is now the default primary -- this used to default
    # to Anthropic (auto-escalating to OpenAI only when ANTHROPIC_API_KEY
    # was missing), but that's been superseded. Unconditional regardless
    # of which provider keys happen to be set: `_get_llm()` already falls
    # through to Anthropic construction on its own if OPENROUTER_API_KEY
    # isn't set/usable (see below), so this stays safe even in
    # environments that haven't been given an OpenRouter key yet.
    return "openrouter"


def _use_openai_primary() -> bool:
    return _primary_provider_mode() == "openai"


class RawVerdict(BaseModel):
    # The actual matching key back to `specifications[i]` -- see
    # `judge_document()`. Deliberately NOT a text match: relying on the
    # model to echo the specification text back 100% verbatim turned out to
    # be fragile across providers in practice (Claude mostly complies, but
    # GPT-5/5.1 sometimes echo it back with the prompt's own "1. "-style
    # numbering prefix still attached, silently breaking an exact-string
    # match and converting every real verdict into a false "model dropped
    # this spec" fail-safe -- see git log / this file's judge_document()
    # docstring for the incident that surfaced this). A 1-based integer
    # index is a much smaller, much harder to mangle surface for a model to
    # get right than reproducing a long sentence byte-for-byte.
    index: int = Field(
        description=(
            "1-based position of this specification in the numbered list "
            "from the prompt (e.g. 1 for the first one, 2 for the second). "
            "Must exactly match that numbering -- this is how your verdict "
            "gets matched back to the right specification, not the "
            "specification text below."
        )
    )
    specification: str = Field(
        description=(
            "The specification text, for readability/debugging only -- "
            "paraphrasing/reformatting it is fine, it is NOT used for "
            "matching (index is)."
        )
    )
    verdict: Verdict
    evidence_quote: Optional[str] = Field(
        default=None,
        description="Verbatim excerpt from the OCR text, or null if none applies",
    )
    confidence: float = Field(ge=0.0, le=1.0)
    # Asked of the model (forces it to show its work, which measurably
    # improves verdict quality) but deliberately NOT exposed on the
    # `SpecVerdict` output contract -- see contracts.py. Still logged at
    # debug level so it's not lost entirely, just not part of the API
    # surface.
    reasoning: str


class JudgeResponse(BaseModel):
    verdicts: list[RawVerdict]
    # Opt-in document-level reasoning paragraph, per
    # docs/ocr-auditor-document-reasoning-spec.md. Optional so a model that
    # doesn't comply, or a case where it genuinely isn't applicable (every
    # spec satisfied, or no "reasoning" generated at all),
    # degrades to "no reasoning" rather than failing the whole
    # judge call. `judge_document()` below applies its own gate on top of
    # whatever the model returns here -- see that function's docstring --
    # so this field is never trusted blindly even when non-null.
    reasoning: Optional[str] = None


def _get_llm(model: str):
    mode = _primary_provider_mode()

    if mode == "openrouter":
        openrouter_llm = _get_openrouter_llm()
        if openrouter_llm is not None:
            logger.info(
                "running primary judge call on OpenRouter (model=%s, "
                "PRIMARY_PROVIDER=%r)",
                OPENROUTER_MODEL,
                os.environ.get("PRIMARY_PROVIDER", ""),
            )
            return openrouter_llm
        # Same fall-through contract as the OpenAI override below: don't
        # silently do nothing just because OpenRouter couldn't be built
        # (e.g. OPENROUTER_API_KEY missing -- this is the default path
        # now, so this isn't necessarily an "override" that failed, it may
        # just be an environment that hasn't been given an OpenRouter key
        # yet).
        logger.error(
            "OpenRouter primary (model=%s) requested/implied but no usable "
            "OpenRouter client could be constructed; falling back to "
            "Anthropic construction (model=%s)",
            OPENROUTER_MODEL,
            model,
        )
        mode = "anthropic"

    if mode == "openai":
        openai_llm = _get_fallback_llm(
            os.environ.get("OPENAI_PRIMARY_MODEL", OPENAI_FALLBACK_MODEL)
        )
        if openai_llm is not None:
            logger.warning(
                "PRIMARY MODEL OVERRIDE: running on OpenAI instead of Anthropic "
                "(PRIMARY_PROVIDER=%r, ANTHROPIC_API_KEY set=%s)",
                os.environ.get("PRIMARY_PROVIDER", ""),
                bool(os.environ.get("ANTHROPIC_API_KEY")),
            )
            return openai_llm
        # Override was requested/implied but no usable OpenAI client could
        # be built (e.g. OPENAI_API_KEY also missing) -- fall through to
        # the normal Anthropic construction below, which will raise its own
        # clear error if ANTHROPIC_API_KEY is genuinely unusable too, rather
        # than silently doing nothing.
        logger.error(
            "OpenAI primary override requested/implied but no usable OpenAI "
            "client could be constructed; falling back to Anthropic construction"
        )

    from langchain_anthropic import ChatAnthropic

    # Default max_tokens (1024) is nowhere near enough once a document_request
    # has a couple dozen specs, each needing its own reasoning + quote --
    # hit in practice against Sahay's real 22-spec Appraisal Report request
    # (truncated tool call -> empty/invalid structured output). 8192 covers
    # every real sample checked so far; revisit if a document ever needs more.
    return ChatAnthropic(model=model, temperature=0, max_tokens=8192).with_structured_output(
        JudgeResponse
    )


def _get_fallback_llm(model: str = OPENAI_FALLBACK_MODEL):
    """Best-effort cross-provider fallback LLM, or None if unavailable.

    Returns None (fallback disabled, not an error) whenever OPENAI_API_KEY
    isn't set, langchain-openai isn't installed, or the client fails to
    construct for any other reason -- this must never be the thing that
    breaks a request that would otherwise have worked fine on Anthropic
    alone.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning(
            "OPENAI_API_KEY is set but langchain-openai is not installed; "
            "cross-provider fallback disabled"
        )
        return None

    kwargs: dict = {"model": model, "max_retries": 0}
    effort = os.environ.get("OPENAI_REASONING_EFFORT", "medium")
    if effort:
        kwargs["reasoning_effort"] = effort

    try:
        return ChatOpenAI(**kwargs).with_structured_output(JudgeResponse)
    except Exception:
        logger.exception("Failed to construct OpenAI fallback LLM (model=%s)", model)
        return None


def _get_openrouter_llm(model: str = OPENROUTER_MODEL):
    """OpenRouter-proxied LLM, or None if unavailable. This is now the
    DEFAULT PRIMARY (model=`openai/gpt-5.6-luna`, via `OPENROUTER_MODEL`),
    not just an emergency escape hatch -- see `_primary_provider_mode()`.

    OpenRouter is OpenAI-API-compatible, so like `_get_fallback_llm()` this
    just reuses `langchain_openai.ChatOpenAI`, pointed at OpenRouter's
    `base_url` instead of OpenAI's own endpoint -- identical construction
    to predicted-conditions' own `agent.py` (see that repo's
    docs/openrouter-integration.md, section 2a). Originally adopted here
    as a *second*, independent escape hatch (a proxy key unrelated to
    either ANTHROPIC_API_KEY or OPENAI_API_KEY going stale) after
    OPENAI_API_KEY went stale while PRIMARY_PROVIDER=openai was the only
    active override, taking the whole service down -- see git log around
    2026-11-19.

    Known quirks, carried over from the previous `anthropic/claude-sonnet-5.5`
    default and predicted-conditions' writeup -- RE-VERIFY ALL OF THESE
    against `openai/gpt-5.6-luna` specifically, since none have been
    confirmed for this model/this OpenRouter workspace yet:
      - ⚠️ UNVERIFIED: whether this workspace's guardrail allowlists
        `openai/gpt-5.6-luna` at all. The guardrail was previously
        confirmed (2026-11-19) to only allowlist `anthropic/claude-sonnet-5.5`
        -- `anthropic/claude-sonnet-4.5` got a 404 ("0 endpoints... matching
        your guardrail restrictions"). Check
        https://openrouter.ai/workspaces/predicted-conditions/guardrails
        and/or make one real end-to-end call before trusting this in prod.
      - Claude via OpenRouter was observed defaulting to mandatory "high"
        reasoning effort if OPENROUTER_REASONING_EFFORT isn't set
        explicitly -- unclear whether this applies to gpt-5.6-luna too;
        "low" is kept as the default below pending re-verification.
      - A `402 Payment Required` from OpenRouter can mean either a
        per-key weekly spend cap OR the org's prepaid credit balance is
        exhausted -- two different limits that look identical from here.
        This judge step does NOT retry 402s itself, and -- since
        OpenRouter is the default primary now -- there is deliberately no
        further fallback (see judge_document()'s except block and the
        note above DEFAULT_MODEL), so a 402 here just fails the document
        outright.
      - Forcing a generic `tool_choice="required"` across multiple tools
        was rejected by Claude via OpenRouter per predicted-conditions'
        writeup; CONFIRMED NOT an issue for Claude here (single-schema
        `.with_structured_output()` targets one named tool, real live call
        against claude-sonnet-5.5 succeeded end-to-end 2026-11-19) -- NOT
        yet re-confirmed for gpt-5.6-luna.

    Returns None (not an error) whenever OPENROUTER_API_KEY isn't set,
    langchain-openai isn't installed, or construction fails for any other
    reason -- same best-effort contract as `_get_fallback_llm()`.
    """
    if not os.environ.get("OPENROUTER_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning(
            "OPENROUTER_API_KEY is set but langchain-openai is not installed; "
            "OpenRouter primary disabled"
        )
        return None

    kwargs: dict = {
        "model": model,
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": os.environ.get("OPENROUTER_API_KEY"),
        "max_tokens": OPENROUTER_MAX_TOKENS,
        "max_retries": 0,  # this module's own fallback logic handles retries
        "temperature": 0,
    }
    effort = os.environ.get("OPENROUTER_REASONING_EFFORT", "low")
    if effort:
        kwargs["reasoning_effort"] = effort

    try:
        return ChatOpenAI(**kwargs).with_structured_output(JudgeResponse)
    except Exception:
        logger.exception("Failed to construct OpenRouter primary LLM (model=%s)", model)
        return None


class JudgeDocumentResult(list):
    """`list[SpecVerdict]` subclass carrying `reasoning` alongside
    the per-spec verdicts, per docs/ocr-auditor-document-reasoning-spec.md.

    This is a `list` (not a separate container type) on purpose: every
    existing call site that treats `judge_document()`'s return value as a
    plain `list[SpecVerdict]` -- indexing, iterating, `len()`, equality
    against a plain list -- keeps working completely unchanged.
    `reasoning` is a new, purely additive attribute riding along
    on top, not a left-hand-side shape change callers need to migrate for.
    """

    reasoning: Optional[str] = None


def judge_document(
    *,
    document_type: str,
    ocr_text: str,
    specifications: list[str],
    model: str = DEFAULT_MODEL,
    llm=None,
    fallback_llm=None,
    is_partial: bool = False,
    whisper_metadata: Optional[dict] = None,
    loan_facts: Optional[dict] = None,
    reference_documents: Optional[dict] = None,
    reasons_needed: Optional[list[str]] = None,
    specifications_satisfied: Optional[list[str]] = None,
) -> JudgeDocumentResult:
    """Adjudicate every specification for one document in a single LLM call.

    `llm` can be injected (anything with an `.invoke(messages) -> JudgeResponse`-
    shaped return) for testing without making real API calls — see
    tests/test_judge.py.

    `fallback_llm` can likewise be injected for testing the cross-provider
    fallback path explicitly. Left as None (the default) in production, in
    which case it's auto-constructed from OPENAI_API_KEY/OPENAI_FALLBACK_MODEL
    the *first* time the primary call actually fails -- but only when `llm`
    itself wasn't explicitly injected either, so existing single-LLM tests
    stay exactly as deterministic as before.

    `is_partial`/`whisper_metadata` (from `ocr_fetcher.OCRTextResult`) flag
    when Tasktile only OCR'd some of the document's pages, so the model is
    told not to treat "not mentioned in this text" as "not in the document"
    — see `prompts.PARTIAL_COVERAGE_NOTE_TEMPLATE`.

    `loan_facts` (from `AuditRequest.loan_facts`, see contracts.py) is an
    opt-in, caller-supplied dict of loan-level facts (borrower names,
    property address, loan amount, note/closing dates, ...) that the
    single document's own OCR text can never contain, but that many
    specifications ask to be checked against -- see
    `prompts.LOAN_FACTS_NOTE_TEMPLATE`. Omitted/None preserves the exact
    prior prompt.

    `reference_documents` (from `AuditRequest.reference_documents` +
    `graph.py`'s `_fetch_node`, see contracts.py's `ReferenceDocument`) is
    an opt-in dict of {label: fetched_text} for OTHER documents attached
    purely as cross-reference context -- for facts that live in another
    document's prose rather than any structured loan-level field (the
    case `loan_facts` can't cover). Omitted/None preserves the exact prior
    prompt.

    `reasons_needed`/`specifications_satisfied` (from
    `AuditRequest.reasons_needed`/`.specifications_satisfied`, see
    contracts.py) are opt-in context for the returned result's
    `reasoning` ONLY -- per
    docs/ocr-auditor-document-reasoning-spec.md, they are never evidence
    that any specification itself is satisfied. Omitted/None preserves
    the exact prior prompt.

    Returns a `JudgeDocumentResult` (a `list[SpecVerdict]` subclass --
    every existing use as a plain list keeps working) whose
    `.reasoning` is populated ONLY when at least one of THIS
    call's own post-confidence-gate verdicts is not "satisfied" -- a
    document this audit itself fully clears has nothing left to explain,
    regardless of what the pre-audit `specifications` list originally
    flagged. None whenever every verdict here is "satisfied", the model
    didn't produce one, or there were no specifications to judge at all.
    """
    if not specifications:
        return JudgeDocumentResult()

    user_prompt = build_user_prompt(
        document_type=document_type,
        ocr_text=ocr_text,
        specifications=specifications,
        is_partial=is_partial,
        whisper_metadata=whisper_metadata,
        loan_facts=loan_facts,
        reference_documents=reference_documents,
        reasons_needed=reasons_needed,
        specifications_satisfied=specifications_satisfied,
    )

    messages = [("system", SYSTEM_PROMPT), ("human", user_prompt)]
    chain = llm if llm is not None else _get_llm(model)
    try:
        response = chain.invoke(messages)
    except Exception as exc:  # noqa: BLE001
        # Only auto-construct a fallback when the primary itself wasn't
        # explicitly injected, and isn't already running on OpenAI or
        # OpenRouter (_primary_provider_mode()) -- building a second OpenAI
        # client to "fall back" from a failed OpenAI call onto itself would
        # be pointless, and falling back from OpenRouter (already a
        # Claude-reaching proxy) onto a plain OpenAI model wouldn't be a
        # like-for-like retry either. Same skip predicted-conditions makes
        # for PRIMARY_PROVIDER=openrouter -- see docs/openrouter-integration.md
        # section 6 in that repo.
        fallback = fallback_llm if fallback_llm is not None else (
            None
            if llm is not None or _primary_provider_mode() in ("openai", "openrouter")
            else _get_fallback_llm()
        )
        if fallback is None or not _is_retryable_error(exc):
            raise
        logger.warning(
            "primary judge call failed (%s); falling back to cross-provider "
            "model for document_type=%r",
            exc,
            document_type,
        )
        response = fallback.invoke(messages)

    # Matched by 1-based `index`, NOT specification text -- see
    # `RawVerdict.index`'s docstring for why a text match proved fragile
    # across providers. Duplicate indices (model repeated one by mistake)
    # resolve to whichever came last in the response; out-of-range indices
    # are silently ignored (treated the same as a dropped spec below).
    by_index = {
        v.index: v for v in response.verdicts if 1 <= v.index <= len(specifications)
    }
    results: list[SpecVerdict] = []
    for i, spec in enumerate(specifications, start=1):
        raw = by_index.get(i)
        if raw is None:
            # Model dropped a spec (or returned a bad/out-of-range index)
            # rather than a usable indexed verdict -- fail safe to human
            # review instead of silently omitting it.
            logger.warning(
                "judge response missing verdict for spec #%d on document_type=%s: %r",
                i,
                document_type,
                spec,
            )
            results.append(
                SpecVerdict(
                    specification=spec,
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.0,
                )
            )
            continue
        logger.debug("spec=%r verdict=%r reasoning=%r", spec, raw.verdict, raw.reasoning)
        results.append(
            SpecVerdict(
                specification=spec,
                verdict=_apply_confidence_gate(
                    raw.verdict, raw.confidence, raw.evidence_quote
                ),
                evidence_quote=raw.evidence_quote,
                confidence=raw.confidence,
            )
        )

    judge_result = JudgeDocumentResult(results)
    # Gate applied here, not left to the model's own compliance with the
    # SYSTEM_PROMPT's "set to null if everything is satisfied" instruction
    # -- this audit's OWN post-confidence-gate verdicts are the single
    # source of truth for whether anything is still open, not the
    # pre-audit `specifications` list this call was handed (a spec the
    # sparse pass flagged unsatisfied that this audit's full-text read
    # upgrades to "satisfied" must NOT still be treated as an open gap).
    reasoning = getattr(response, "reasoning", None)
    if reasoning and any(r.verdict != "satisfied" for r in results):
        judge_result.reasoning = reasoning
    return judge_result


def _apply_confidence_gate(
    verdict: Verdict, confidence: float, evidence_quote: Optional[str]
) -> Verdict:
    """A "satisfied" verdict only survives as-is if the model's own
    confidence clears CONFIDENCE_THRESHOLD. Below that, it's downgraded --
    but not always all the way to "unsatisfied": real-data analysis found a
    real cluster of cases where the model said "satisfied" with a genuine
    `evidence_quote` but confidence just under the bar (e.g. Hazard
    Insurance "coverage must equal the lesser of UPB or 100% RCC" at 0.65,
    RCC amount quoted) -- collapsing those straight to "unsatisfied" threw
    away a specific, actionable near-miss signal. Those become
    "needs_review" instead; anything with no evidence at all, or confidence
    below NEEDS_REVIEW_THRESHOLD, still becomes "unsatisfied" exactly as
    before. "unsatisfied" verdicts are never upgraded by this gate -- it
    only ever makes a verdict stricter or flags it for review, never
    looser."""
    if verdict != "satisfied" or confidence >= CONFIDENCE_THRESHOLD:
        return verdict
    if confidence >= NEEDS_REVIEW_THRESHOLD and evidence_quote:
        return "needs_review"
    return "unsatisfied"
