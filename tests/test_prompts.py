from ocr_auditor.prompts import SYSTEM_PROMPT, build_user_prompt


# --- SYSTEM_PROMPT guidance for OCR-unconfirmable signatures and
# conditionally-inapplicable requirements (round-6 "closing the 50% gap"
# follow-up, 2026-12-10) -----------------------------------------------


def test_system_prompt_instructs_low_confidence_for_unconfirmable_signatures():
    """Real-data analysis found 'signed and dated by agent'-style specs
    being marked unsatisfied at HIGH confidence purely because OCR text
    captured the printed signature-line label, not whether it was
    actually signed -- the system prompt must steer this to a LOW-
    confidence unsatisfied instead (same treatment as the pre-existing
    'contains color photographs' example)."""
    assert "signature" in SYSTEM_PROMPT.lower()
    assert "low confidence" in SYSTEM_PROMPT.lower()


def test_system_prompt_instructs_satisfied_for_inapplicable_conditional_requirements():
    """Real-data analysis found ALL 4 real loans' Flood Hazard
    Determination forms stating the property is NOT in a Special Flood
    Hazard Area (so flood insurance isn't legally required), yet a dozen
    'Evidence of [flood] Insurance must show X' specs were still being
    judged unsatisfied against that same determination form -- the
    system prompt must recognize a document establishing its own
    requirement doesn't apply and mark those specs satisfied instead."""
    prompt_lower = SYSTEM_PROMPT.lower()
    assert "special flood hazard area" in prompt_lower
    assert "inapplicable" in prompt_lower
    assert "satisfied" in prompt_lower


def test_build_user_prompt_omits_loan_facts_block_by_default():
    prompt = build_user_prompt(
        document_type="Purchase Contract",
        ocr_text="some OCR text",
        specifications=["spec A"],
    )
    assert "LOAN FACTS" not in prompt


def test_build_user_prompt_renders_loan_facts_block_when_supplied():
    prompt = build_user_prompt(
        document_type="Flood Hazard Determination",
        ocr_text="some OCR text",
        specifications=["Evidence of Insurance must show names of borrowers that reflect the same as the note"],
        loan_facts={
            "borrower_names": ["Darius A Cubbage"],
            "property_address": "15785 Mandan Rd, Apple Valley, CA 92307",
            "loan_amount": 480000,
            "closing_date": "2026-12-15",
        },
    )
    assert "LOAN FACTS" in prompt
    assert "Darius A Cubbage" in prompt
    assert "15785 Mandan Rd, Apple Valley, CA 92307" in prompt
    assert "480000" in prompt
    assert "2026-12-15" in prompt
    # The loan facts block must come before the OCR text, and the note
    # about how to (not) use it belongs in the system prompt, not repeated
    # here per-call.
    assert prompt.index("LOAN FACTS") < prompt.index("=== OCR TEXT START ===")


def test_build_user_prompt_skips_empty_loan_facts_values():
    """None/empty values are dropped rather than rendered as noise (e.g.
    'property address: None') -- only facts the caller actually knows."""
    prompt = build_user_prompt(
        document_type="Hazard Insurance",
        ocr_text="some OCR text",
        specifications=["spec A"],
        loan_facts={"borrower_names": ["Jane Doe"], "closing_date": None, "note_date": ""},
    )
    assert "Jane Doe" in prompt
    assert "closing date:" not in prompt.lower()
    assert "note date:" not in prompt.lower()


def test_build_user_prompt_omits_block_entirely_when_loan_facts_all_empty():
    prompt = build_user_prompt(
        document_type="Hazard Insurance",
        ocr_text="some OCR text",
        specifications=["spec A"],
        loan_facts={"closing_date": None, "note_date": ""},
    )
    assert "LOAN FACTS" not in prompt


def test_build_user_prompt_coverage_note_and_loan_facts_can_coexist():
    prompt = build_user_prompt(
        document_type="Flood Hazard Determination",
        ocr_text="some OCR text",
        specifications=["spec A"],
        is_partial=True,
        whisper_metadata={"processed_page_count": 3, "total_page_count": 29},
        loan_facts={"loan_amount": 670000},
    )
    assert "only processed 3 of this document's 29 total pages" in prompt
    assert "LOAN FACTS" in prompt
    assert "670000" in prompt


# --- `reference_documents` (cross-document context for the judge) ---------


def test_build_user_prompt_omits_reference_documents_block_by_default():
    prompt = build_user_prompt(
        document_type="Purchase Contract",
        ocr_text="some OCR text",
        specifications=["spec A"],
    )
    assert "REFERENCE DOCUMENT" not in prompt


def test_build_user_prompt_renders_reference_documents_block_when_supplied():
    prompt = build_user_prompt(
        document_type="Title Company E&O Insurance",
        ocr_text="E&O policy text",
        specifications=["Title company name matches the title company handling this transaction"],
        reference_documents={"Title Commitment": "Issued by: Acme Title Co."},
    )
    assert "REFERENCE DOCUMENT" in prompt
    assert "Title Commitment" in prompt
    assert "Acme Title Co." in prompt
    # The reference block must come before the main OCR text, and must not
    # be confused with the document actually being judged.
    assert prompt.index("REFERENCE DOCUMENT") < prompt.index("=== OCR TEXT START ===")


def test_build_user_prompt_skips_empty_reference_document_values():
    prompt = build_user_prompt(
        document_type="Title Company E&O Insurance",
        ocr_text="some OCR text",
        specifications=["spec A"],
        reference_documents={"Title Commitment": "Acme Title Co.", "Closing Disclosure": ""},
    )
    assert "Acme Title Co." in prompt
    assert "Closing Disclosure" not in prompt


def test_build_user_prompt_omits_reference_documents_block_when_all_empty():
    prompt = build_user_prompt(
        document_type="Title Company E&O Insurance",
        ocr_text="some OCR text",
        specifications=["spec A"],
        reference_documents={"Title Commitment": "", "Closing Disclosure": None},
    )
    assert "REFERENCE DOCUMENT" not in prompt


def test_build_user_prompt_truncates_oversized_reference_document_text():
    from ocr_auditor.prompts import REFERENCE_DOCUMENT_TEXT_CHAR_LIMIT

    long_text = "A" * (REFERENCE_DOCUMENT_TEXT_CHAR_LIMIT + 500)
    prompt = build_user_prompt(
        document_type="Title Company E&O Insurance",
        ocr_text="some OCR text",
        specifications=["spec A"],
        reference_documents={"Title Commitment": long_text},
    )
    assert "[reference text truncated]" in prompt
    assert prompt.count("A") <= REFERENCE_DOCUMENT_TEXT_CHAR_LIMIT + 10


def test_build_user_prompt_reference_documents_and_loan_facts_can_coexist():
    prompt = build_user_prompt(
        document_type="Title Company E&O Insurance",
        ocr_text="some OCR text",
        specifications=["spec A"],
        loan_facts={"loan_amount": 670000},
        reference_documents={"Title Commitment": "Acme Title Co."},
    )
    assert "LOAN FACTS" in prompt
    assert "REFERENCE DOCUMENT" in prompt
    assert "670000" in prompt
    assert "Acme Title Co." in prompt


# --- `reasons_needed` / `specifications_satisfied` (reasoning
# context, see docs/ocr-auditor-document-reasoning-spec.md) ----------------


def test_system_prompt_instructs_reasoning_generation_rules():
    prompt_lower = SYSTEM_PROMPT.lower()
    assert "reasoning" in prompt_lower
    assert "2 sentences" in prompt_lower
    assert "null" in prompt_lower


def test_build_user_prompt_omits_reasons_needed_and_satisfied_blocks_by_default():
    prompt = build_user_prompt(
        document_type="Purchase Contract",
        ocr_text="some OCR text",
        specifications=["spec A"],
    )
    assert "WHY THIS DOCUMENT IS REQUIRED" not in prompt
    assert "ALREADY CONFIRMED BY AN EARLIER PASS" not in prompt


def test_build_user_prompt_renders_reasons_needed_and_satisfied_blocks_when_supplied():
    prompt = build_user_prompt(
        document_type="Closing Protection Letter",
        ocr_text="some OCR text",
        specifications=["Covers the closing agent handling this transaction"],
        reasons_needed=[
            "Wholesale transactions require a Closing Protection Letter "
            "protecting the lender against closing-agent errors or fraud"
        ],
        specifications_satisfied=["Issued by the title insurance underwriter"],
    )
    assert "WHY THIS DOCUMENT IS REQUIRED" in prompt
    assert "closing-agent errors or fraud" in prompt
    assert "ALREADY CONFIRMED BY AN EARLIER PASS" in prompt
    assert "Issued by the title insurance underwriter" in prompt
    # Both blocks must come before the OCR text, same as the other
    # additive context blocks.
    assert prompt.index("WHY THIS DOCUMENT IS REQUIRED") < prompt.index(
        "=== OCR TEXT START ==="
    )
    assert prompt.index("ALREADY CONFIRMED BY AN EARLIER PASS") < prompt.index(
        "=== OCR TEXT START ==="
    )


def test_build_user_prompt_skips_empty_reasons_needed_and_satisfied_entries():
    prompt = build_user_prompt(
        document_type="Purchase Contract",
        ocr_text="some OCR text",
        specifications=["spec A"],
        reasons_needed=["", None],
        specifications_satisfied=["", None],
    )
    assert "WHY THIS DOCUMENT IS REQUIRED" not in prompt
    assert "ALREADY CONFIRMED BY AN EARLIER PASS" not in prompt


def test_system_prompt_covers_1003_section_completeness():
    assert "[X] Does not apply" in SYSTEM_PROMPT
    assert "printed without any" in SYSTEM_PROMPT


def test_system_prompt_requires_reading_every_worksheet():
    assert "never answer from one account alone" in SYSTEM_PROMPT


def test_reference_document_padding_does_not_use_up_the_limit():
    prompt = build_user_prompt(
        document_type="Non QM Bank Statement Analysis Worksheet",
        ocr_text="some OCR text",
        specifications=["spec A"],
        reference_documents={"1003": "Citizenship" + " " * 20000 + "[X] U.S. Citizen"},
    )
    assert "Citizenship  [X] U.S. Citizen" in prompt
    assert "[reference text truncated]" not in prompt


def test_system_prompt_does_not_let_growing_accounts_hide_a_declining_one():
    assert '"unsatisfied" when even ONE account shows a decline' in SYSTEM_PROMPT


def test_system_prompt_accepts_uad_36_urar_but_not_every_same_titled_report():
    assert 'Mark EVERY legacy \\\nform-type'.replace("\\\n", "") in SYSTEM_PROMPT
    assert "the title alone is not enough" in SYSTEM_PROMPT
    assert "Fannie Mae Form 1004 March 2005" in SYSTEM_PROMPT
