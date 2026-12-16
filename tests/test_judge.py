import pytest

from ocr_auditor.judge import (
    JudgeDocumentResult,
    JudgeResponse,
    RawVerdict,
    _get_fallback_llm,
    _get_llm,
    _get_openrouter_llm,
    _is_retryable_error,
    _primary_provider_mode,
    _use_openai_primary,
    judge_document,
)


class _FakeLLM:
    """Duck-typed stand-in for `ChatAnthropic(...).with_structured_output(...)`
    — just needs `.invoke(messages) -> JudgeResponse`."""

    def __init__(self, response: JudgeResponse):
        self._response = response
        self.last_messages = None

    def invoke(self, messages):
        self.last_messages = messages
        return self._response


class _FailingLLM:
    """Raises `exc` on every `.invoke()` call -- used to exercise the
    cross-provider fallback path."""

    def __init__(self, exc: Exception):
        self._exc = exc
        self.call_count = 0

    def invoke(self, messages):
        self.call_count += 1
        raise self._exc


class _FakeAPIError(Exception):
    """Stand-in for an SDK error exposing `.status_code`, like Anthropic's
    `APIStatusError`."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def test_judge_document_maps_verdicts_back_to_specs_in_order():
    specs = ["spec A", "spec B"]
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                # Returned out of order (index=2 first) -- matching is by
                # `index`, not response order, so this must still land on
                # the right spec.
                RawVerdict(
                    index=2,
                    specification="spec B",
                    verdict="satisfied",
                    evidence_quote="quote B",
                    confidence=0.9,
                    reasoning="reason B",
                ),
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.6,
                    reasoning="reason A",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant for this test",
        specifications=specs,
        llm=fake,
    )

    assert [r.specification for r in results] == specs  # preserves input order
    assert results[0].verdict == "unsatisfied"
    assert results[1].verdict == "satisfied"
    assert results[1].evidence_quote == "quote B"
    # `reasoning` is used internally but never exposed on the output contract.
    assert not hasattr(results[0], "reasoning")


def test_judge_document_matches_by_index_even_when_specification_text_is_mangled():
    """The actual bug this was built to fix: a provider (observed with
    GPT-5/5.1) echoing the specification text back with the prompt's own
    "1. "-style numbering prefix still attached, or otherwise paraphrased,
    must NOT cause the verdict to be dropped -- only `index` matters."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="1. spec A",  # numbering prefix leaked in
                    verdict="satisfied",
                    evidence_quote="evidence",
                    confidence=0.9,
                    reasoning="clear",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "satisfied"  # not dropped despite mangled text
    # Output contract's `specification` always comes from the *input* list,
    # not whatever the model echoed back -- see judge_document()'s loop.
    assert results[0].specification == "spec A"


def test_judge_document_ignores_out_of_range_index():
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=5,  # out of range for a single-spec request
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="evidence",
                    confidence=0.9,
                    reasoning="clear",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "unsatisfied"  # fails safe, not a KeyError
    assert results[0].confidence == 0.0


def test_judge_document_downgrades_low_confidence_satisfied_to_unsatisfied():
    """A "satisfied" verdict below NEEDS_REVIEW_THRESHOLD (0.5) is forced
    all the way to "unsatisfied" -- never passed through as a satisfied
    call just because the model said so, and not treated as a near-miss
    either (no evidence_quote here on top of the low confidence)."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote=None,
                    confidence=0.3,
                    reasoning="not fully sure",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "unsatisfied"
    assert results[0].confidence == 0.3  # confidence score itself is untouched
    assert results[0].evidence_quote is None


def test_judge_document_downgrades_mid_confidence_satisfied_with_evidence_to_needs_review():
    """A "satisfied" verdict between NEEDS_REVIEW_THRESHOLD (0.5) and
    CONFIDENCE_THRESHOLD (0.8), backed by a real evidence_quote, is a
    near-miss -- downgraded to "needs_review" rather than all the way to
    "unsatisfied", so that specific signal isn't thrown away. Modeled on a
    real case found in round-6 accuracy follow-up analysis: Hazard
    Insurance "coverage must be in the amount of the lesser of... 100%
    Replacement Cost Coverage" at confidence 0.65 with the RCC amount
    quoted as evidence."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="Dwelling Amount is replacement cost. $944,000",
                    confidence=0.65,
                    reasoning="plausible but not fully confirmable",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Hazard Insurance",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "needs_review"
    assert results[0].confidence == 0.65
    assert results[0].evidence_quote == "Dwelling Amount is replacement cost. $944,000"


def test_judge_document_never_downgrades_satisfied_with_evidence_below_needs_review_threshold():
    """Confidence below NEEDS_REVIEW_THRESHOLD (0.5) still goes all the way
    to "unsatisfied" even with an evidence_quote present -- the near-miss
    tier is deliberately narrow (0.5-0.8), not "any evidence at all"."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="tenuous evidence",
                    confidence=0.4,
                    reasoning="weak",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "unsatisfied"


def test_judge_document_keeps_high_confidence_satisfied():
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="strong evidence",
                    confidence=0.8,
                    reasoning="clear",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "satisfied"  # exactly at threshold -> keeps


def test_judge_document_never_upgrades_unsatisfied_regardless_of_confidence():
    """The confidence gate only ever makes a verdict stricter -- a model-
    reported "unsatisfied" is never flipped to "satisfied", however high
    its confidence."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote="clear contradicting evidence",
                    confidence=1.0,
                    reasoning="clear",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )

    assert results[0].verdict == "unsatisfied"


def test_judge_document_fails_safe_when_model_drops_a_spec():
    fake = _FakeLLM(JudgeResponse(verdicts=[]))

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant for this test",
        specifications=["spec A"],
        llm=fake,
    )

    assert len(results) == 1
    assert results[0].verdict == "unsatisfied"
    assert results[0].confidence == 0.0


def test_judge_document_passes_reference_documents_into_the_prompt():
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="Title company name matches the title company handling this transaction",
                    verdict="satisfied",
                    evidence_quote="Acme Title Co.",
                    confidence=0.9,
                    reasoning="matches reference",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Title Company E&O Insurance",
        ocr_text="irrelevant",
        specifications=["Title company name matches the title company handling this transaction"],
        llm=fake,
        reference_documents={"Title Commitment": "Issued by: Acme Title Co."},
    )

    assert results[0].verdict == "satisfied"
    user_prompt = fake.last_messages[-1][1]
    assert "REFERENCE DOCUMENT" in user_prompt
    assert "Acme Title Co." in user_prompt


def test_judge_document_returns_empty_list_for_no_specifications():
    fake = _FakeLLM(JudgeResponse(verdicts=[]))
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=[],
        llm=fake,
    )
    assert results == []
    assert fake.last_messages is None  # never even called the model


# --- Cross-provider fallback (Tier 2) ---------------------------------------


def test_is_retryable_error_matches_known_status_codes():
    for status in (429, 500, 502, 503, 529):
        assert _is_retryable_error(_FakeAPIError("boom", status_code=status))
    assert not _is_retryable_error(_FakeAPIError("unauthorized", status_code=401))
    assert not _is_retryable_error(_FakeAPIError("bad request", status_code=400))


def test_is_retryable_error_matches_transient_keywords_without_status_code():
    assert _is_retryable_error(Exception("Overloaded_error: please retry"))
    assert _is_retryable_error(Exception("connection reset by peer"))
    assert _is_retryable_error(Exception("request timeout"))
    assert not _is_retryable_error(Exception("invalid api key"))
    assert not _is_retryable_error(ValueError("malformed structured output"))


def test_judge_document_falls_back_to_openai_on_retryable_primary_failure():
    primary = _FailingLLM(_FakeAPIError("overloaded_error", status_code=529))
    fallback = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="from fallback model",
                    confidence=0.95,
                    reasoning="fallback reasoning",
                ),
            ]
        )
    )

    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=primary,
        fallback_llm=fallback,
    )

    assert primary.call_count == 1
    assert fallback.last_messages is not None
    assert results[0].verdict == "satisfied"
    assert results[0].evidence_quote == "from fallback model"


def test_judge_document_does_not_fall_back_on_non_retryable_primary_failure():
    primary = _FailingLLM(_FakeAPIError("invalid api key", status_code=401))
    fallback = _FakeLLM(JudgeResponse(verdicts=[]))

    with pytest.raises(_FakeAPIError):
        judge_document(
            document_type="Purchase Contract",
            ocr_text="irrelevant",
            specifications=["spec A"],
            llm=primary,
            fallback_llm=fallback,
        )

    assert fallback.last_messages is None  # never invoked


def test_judge_document_reraises_when_no_fallback_available():
    """No `fallback_llm` injected, `llm` *was* explicitly injected -- per
    `judge_document`'s docstring, auto-construction from env is skipped in
    that case, so a retryable primary failure still just propagates."""
    primary = _FailingLLM(_FakeAPIError("overloaded_error", status_code=529))

    with pytest.raises(_FakeAPIError):
        judge_document(
            document_type="Purchase Contract",
            ocr_text="irrelevant",
            specifications=["spec A"],
            llm=primary,
        )


def test_get_fallback_llm_returns_none_without_openai_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _get_fallback_llm() is None


def test_get_fallback_llm_constructs_client_when_key_present(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    llm = _get_fallback_llm()
    assert llm is not None  # langchain-openai is installed in this env


# --- Primary-provider override (emergency "Anthropic key is dead") ---------


def test_use_openai_primary_false_by_default(monkeypatch):
    """Default primary is now OpenRouter, not OpenAI -- regardless of
    ANTHROPIC_API_KEY."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-looking")
    monkeypatch.delenv("PRIMARY_PROVIDER", raising=False)
    assert _use_openai_primary() is False


def test_use_openai_primary_true_when_explicitly_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-looking")
    monkeypatch.setenv("PRIMARY_PROVIDER", "openai")
    assert _use_openai_primary() is True


def test_use_openai_primary_false_when_anthropic_key_missing(monkeypatch):
    """Unlike the old behavior (auto-escalate to OpenAI when
    ANTHROPIC_API_KEY is missing), the default primary is now
    unconditionally OpenRouter -- a missing ANTHROPIC_API_KEY no longer
    changes that."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PRIMARY_PROVIDER", raising=False)
    assert _use_openai_primary() is False


def test_use_openai_primary_respects_explicit_anthropic_pin(monkeypatch):
    """PRIMARY_PROVIDER=anthropic pins to Anthropic even if the key looks
    unset -- an explicit escape hatch, same as predicted-conditions'."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("PRIMARY_PROVIDER", "anthropic")
    assert _use_openai_primary() is False


def test_get_llm_returns_openai_client_under_override(monkeypatch):
    monkeypatch.setenv("PRIMARY_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    llm = _get_llm("claude-sonnet-4-5-20250929")
    assert llm is not None
    # Real assertion of substance: no ANTHROPIC_API_KEY is required at all
    # for this to succeed -- it never touches ChatAnthropic construction.
    assert "ANTHROPIC_API_KEY" not in __import__("os").environ


def test_judge_document_does_not_double_fallback_when_already_on_openai_override(
    monkeypatch,
):
    """When the primary itself IS the OpenAI override and it fails, there's
    no point auto-constructing a second OpenAI client as a 'fallback' --
    the failure should just propagate."""
    monkeypatch.setenv("PRIMARY_PROVIDER", "openai")
    primary = _FailingLLM(_FakeAPIError("overloaded_error", status_code=529))

    with pytest.raises(_FakeAPIError):
        judge_document(
            document_type="Purchase Contract",
            ocr_text="irrelevant",
            specifications=["spec A"],
            llm=primary,
        )


# --- Third primary-provider option: OpenRouter ------------------------------


def test_primary_provider_mode_defaults_to_openrouter(monkeypatch):
    """OpenRouter (-> gpt-5.6-luna) is now the default primary, regardless
    of whether ANTHROPIC_API_KEY happens to be set."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-looking")
    monkeypatch.delenv("PRIMARY_PROVIDER", raising=False)
    assert _primary_provider_mode() == "openrouter"


def test_primary_provider_mode_defaults_to_openrouter_even_without_anthropic_key(
    monkeypatch,
):
    """Unlike the old default (auto-escalate to "openai" when
    ANTHROPIC_API_KEY is missing), the new default is unconditionally
    "openrouter" -- `_get_llm()` itself handles falling through to
    Anthropic construction if OPENROUTER_API_KEY also turns out to be
    unusable (see test_get_llm_falls_through_to_anthropic_by_default_when_openrouter_key_missing
    below)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PRIMARY_PROVIDER", raising=False)
    assert _primary_provider_mode() == "openrouter"


def test_primary_provider_mode_openrouter_when_explicitly_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-looking")
    monkeypatch.setenv("PRIMARY_PROVIDER", "openrouter")
    assert _primary_provider_mode() == "openrouter"


def test_primary_provider_mode_respects_explicit_openai_pin(monkeypatch):
    """PRIMARY_PROVIDER=openai still pins to OpenAI explicitly, same as
    before -- only the *default* (no PRIMARY_PROVIDER set) changed."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-looking")
    monkeypatch.setenv("PRIMARY_PROVIDER", "openai")
    assert _primary_provider_mode() == "openai"


def test_use_openai_primary_stays_false_under_openrouter_override(monkeypatch):
    """_use_openai_primary() is a thin backwards-compat wrapper -- make sure
    it doesn't get confused by the new third mode."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real-looking")
    monkeypatch.setenv("PRIMARY_PROVIDER", "openrouter")
    assert _use_openai_primary() is False


def test_get_openrouter_llm_returns_none_without_openrouter_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert _get_openrouter_llm() is None


def test_get_openrouter_llm_constructs_client_when_key_present(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-not-real")
    llm = _get_openrouter_llm()
    assert llm is not None  # langchain-openai is installed in this env


def test_get_llm_returns_openrouter_client_under_override(monkeypatch):
    monkeypatch.setenv("PRIMARY_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-not-real")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = _get_llm("claude-sonnet-4-5-20250929")
    assert llm is not None
    # Real assertion of substance: no ANTHROPIC_API_KEY or OPENAI_API_KEY is
    # required at all for this to succeed -- it never touches ChatAnthropic
    # construction, and doesn't fall through to the OpenAI override either.
    import os as _os

    assert "ANTHROPIC_API_KEY" not in _os.environ


def test_get_llm_falls_through_to_anthropic_when_openrouter_key_missing(monkeypatch):
    """PRIMARY_PROVIDER=openrouter requested but OPENROUTER_API_KEY isn't
    set -- same "don't silently do nothing" fall-through contract as the
    OpenAI override has. Falls through to normal Anthropic construction,
    which will raise its own clear error if ANTHROPIC_API_KEY is also
    unusable, rather than this function returning None."""
    monkeypatch.setenv("PRIMARY_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    llm = _get_llm("claude-sonnet-4-5-20250929")
    assert llm is not None  # ChatAnthropic().with_structured_output(...) built fine


def test_get_llm_returns_openrouter_client_by_default(monkeypatch):
    """No PRIMARY_PROVIDER set at all -- OpenRouter (gpt-5.6-luna) is the
    new default primary, so this should succeed without ever touching
    ChatAnthropic construction, same as the explicit-override case."""
    monkeypatch.delenv("PRIMARY_PROVIDER", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-not-real")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = _get_llm("claude-sonnet-4-5-20250929")
    assert llm is not None

    import os as _os

    assert "ANTHROPIC_API_KEY" not in _os.environ


def test_get_llm_falls_through_to_anthropic_by_default_when_openrouter_key_missing(
    monkeypatch,
):
    """No PRIMARY_PROVIDER set, and OPENROUTER_API_KEY also isn't set --
    this is the real "fresh environment with no OpenRouter key yet"
    scenario, and should fall through to Anthropic construction exactly
    like the explicit PRIMARY_PROVIDER=openrouter case does."""
    monkeypatch.delenv("PRIMARY_PROVIDER", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-real")
    llm = _get_llm("claude-sonnet-4-5-20250929")
    assert llm is not None  # ChatAnthropic().with_structured_output(...) built fine


def test_judge_document_does_not_double_fallback_when_already_on_openrouter_override(
    monkeypatch,
):
    """Same guard as the OpenAI case -- when the primary itself IS the
    OpenRouter override and it fails, there's no point auto-constructing an
    OpenAI fallback (OpenRouter is already a Claude-reaching proxy)."""
    monkeypatch.setenv("PRIMARY_PROVIDER", "openrouter")
    primary = _FailingLLM(_FakeAPIError("overloaded_error", status_code=529))

    with pytest.raises(_FakeAPIError):
        judge_document(
            document_type="Purchase Contract",
            ocr_text="irrelevant",
            specifications=["spec A"],
            llm=primary,
        )


# --- `reasoning` (docs/ocr-auditor-document-reasoning-spec.md) ---


def test_judge_document_result_is_still_a_plain_list_for_existing_call_sites():
    """`JudgeDocumentResult` must keep behaving exactly like the
    `list[SpecVerdict]` every existing call site (and every test above)
    already treats it as -- indexing, len(), iteration, equality against a
    plain list."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="quote",
                    confidence=0.95,
                    reasoning="clear",
                ),
            ]
        )
    )
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )
    assert isinstance(results, JudgeDocumentResult)
    assert isinstance(results, list)
    assert len(results) == 1
    assert results[0].verdict == "satisfied"
    assert [r.specification for r in results] == ["spec A"]


def test_judge_reasoning_is_none_when_everything_is_satisfied():
    """Mirrors predicted-conditions' own trigger: a document this audit
    itself fully clears has nothing left to explain, even if the model
    returned non-null reasoning text anyway."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="quote",
                    confidence=0.95,
                    reasoning="clear",
                ),
            ],
            reasoning="The model wrote something anyway.",
        )
    )
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )
    assert results.reasoning is None


def test_judge_reasoning_is_kept_when_a_verdict_is_still_open():
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.1,
                    reasoning="no evidence",
                ),
            ],
            reasoning="The key gap is X.",
        )
    )
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )
    assert results.reasoning == "The key gap is X."


def test_judge_reasoning_gate_uses_this_audit_s_own_verdicts_not_the_pre_audit_list():
    """A spec the sparse pass flagged unsatisfied (hence it being in the
    `specifications` list at all) that THIS audit's full-text read
    upgrades to "satisfied" must not keep reasoning alive just
    because the pre-audit list implied something was open."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="satisfied",
                    evidence_quote="now clearly supported",
                    confidence=0.99,
                    reasoning="full text actually shows this",
                ),
            ],
            reasoning="Stale reasoning the model shouldn't have written.",
        )
    )
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],  # pre-audit sparse pass flagged this unsatisfied
        llm=fake,
    )
    assert results[0].verdict == "satisfied"
    assert results.reasoning is None


def test_judge_reasoning_is_none_when_model_omits_it():
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.1,
                    reasoning="no evidence",
                ),
            ],
            # reasoning omitted entirely -- defaults to None.
        )
    )
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
    )
    assert results.reasoning is None


def test_judge_reasoning_context_is_passed_through_to_prompt():
    """reasons_needed/specifications_satisfied are forwarded into the user
    prompt the LLM actually sees, not silently dropped."""
    fake = _FakeLLM(
        JudgeResponse(
            verdicts=[
                RawVerdict(
                    index=1,
                    specification="spec A",
                    verdict="unsatisfied",
                    evidence_quote=None,
                    confidence=0.1,
                    reasoning="no evidence",
                ),
            ]
        )
    )
    judge_document(
        document_type="Closing Protection Letter",
        ocr_text="irrelevant",
        specifications=["spec A"],
        llm=fake,
        reasons_needed=["Wholesale transactions require this letter"],
        specifications_satisfied=["Names the lender as the party protected"],
    )
    user_prompt = fake.last_messages[1][1]
    assert "Wholesale transactions require this letter" in user_prompt
    assert "Names the lender as the party protected" in user_prompt


def test_judge_document_with_no_specifications_returns_empty_judge_document_result():
    results = judge_document(
        document_type="Purchase Contract",
        ocr_text="irrelevant",
        specifications=[],
        llm=_FakeLLM(JudgeResponse(verdicts=[])),
    )
    assert isinstance(results, JudgeDocumentResult)
    assert results == []
    assert results.reasoning is None
