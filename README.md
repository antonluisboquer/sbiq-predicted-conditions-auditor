# ocr-auditor-agent

A separate, read-only, downstream agent that re-checks mortgage-loan
document specifications that [`predicted-conditions`](../predicted-conditions)
marked **unsatisfied**, by reading the document's **full raw OCR text**
instead of the sparse structured `metadata` fields that pipeline is limited
to.

Full design: [`docs/ocr-auditor-agent-spec.md`](docs/ocr-auditor-agent-spec.md).

## Why

`predicted-conditions` only ever sees a fixed-size extraction template per
document category (e.g. an Appraisal Report yields ~4 fields regardless of
its ~40 pages), so specs like *"must contain street-view photographs"* can
never be verified from that metadata alone — they always come back
unsatisfied. Some Tasktile manifests include a pointer to the document's
full OCR `.txt` output; this agent fetches that text and re-adjudicates the
unsatisfied specs directly against it.

## Status

Validated end-to-end against real data (Sahay Vibhor Binayprasad's
Appraisal Report, the exact case that originally motivated this project):
real S3 fetch from `tasktile-staging`, real Sonnet judge call, 22 real
unsatisfied specs re-adjudicated (note: the default judge model has since
changed to `gpt-5.6-luna` via OpenRouter — see "Model / cross-provider
fallback" below; this historical validation run predates that switch and
has not yet been re-run against the new default). Of spec open questions
#1/#2/#5:

1. AWS access to `tasktile-staging` **is confirmed working** (scoped
   credentials; a separate bucket, `tasktile-dev`, is not yet covered).
2. The caller now passes each document's exact OCR `bucket`/`key` directly
   (see **Input/output contract** below) — this repo no longer resolves
   `document_ids` against a manifest itself, so "manifests with no
   `artifacts[]` key" is no longer this repo's problem to solve.
5. Real OCR artifacts are JSON (`{"result_text": ..., "whisper_metadata": ...}`),
   not plain text — handled in `ocr_auditor/ocr_fetcher.py`.

Everything here can be exercised **locally today** with fixture data via
`scripts/run_local.py` and `LocalDirOCRTextFetcher`, or against real S3 via
`S3OCRTextFetcher.from_env()`.

## Input/output contract

The engine runs **per document**, not per loan: give it an OCR artifact's
exact `bucket`/`key` plus the specifications to re-check against it. No
manifest, no `document_ids` — the caller (predicted-conditions) already
knows where each document's OCR text lives.

```json
{
  "audit_requests": [
    {
      "bucket": "tasktile-staging",
      "key": "clients/<client>/jobs/<job>/blobs/<blob>/ocr/<document_id>.txt",
      "document_type": "Appraisal Report",
      "specifications_unsatisfied": ["spec 1", "spec 2", "..."],
      "borrower": "primary"
    }
  ]
}
```

`key` can also be a **list** of keys when the same `document_type` was OCR'd
into multiple separate artifacts (e.g. a multi-file Bank Statement) that
should be checked together as one logical document:

```json
{
  "bucket": "tasktile-staging",
  "key": [
    "clients/<client>/jobs/<job>/blobs/<blob-1>/ocr/<document_id-1>.txt",
    "clients/<client>/jobs/<job>/blobs/<blob-2>/ocr/<document_id-2>.txt"
  ],
  "document_type": "Bank Statement",
  "specifications_unsatisfied": ["spec 1", "spec 2"]
}
```

All listed keys share the single `bucket` on the request, are fetched and
concatenated (each wrapped with a `=== DOCUMENT i/N (key: ...) ===` header
so the judge can still tell which artifact a piece of evidence came from),
and judged as one document — still exactly one `DocumentAuditResult` with
one verdict row per specification, same shape as the single-key case. If
*any* of the listed keys fails to fetch, the whole document fails safe
(same all-or-nothing behavior as a single-key fetch failure) rather than
judging against a silently incomplete combined text. The output
`DocumentAuditResult.key` echoes back whatever shape (string or list) was
sent in the request. See `ocr_auditor/contracts.py`'s `AuditKey` docstring.

`borrower` (optional: `"primary"` | `"coborrower"`, omit if not applicable)
is a **pure pass-through** — the auditor never reads or branches on it, it's
just echoed onto the matching `DocumentAuditResult` so a caller can tell
which borrower's copy of a document a given result row belongs to when a
batch includes both borrowers' copies of the same `document_type` (see
`contracts.py`'s `Borrower` docstring).

returns an `AuditReport` with one `DocumentAuditResult` per request, and
**one verdict row per specification requested — every spec is persisted in
the output regardless of its verdict** (nothing is silently dropped):

```json
{
  "generated_at": "...",
  "document_results": [
    {
      "bucket": "tasktile-staging",
      "key": "...",
      "document_type": "Appraisal Report",
      "borrower": "primary",
      "fetched": true,
      "error": null,
      "verdicts": [
        {
          "specification": "spec 1",
          "verdict": "satisfied",
          "confidence": 1.0,
          "evidence_quote": "verbatim OCR excerpt backing the verdict"
        }
      ]
    }
  ],
  "summary": {
    "total_documents_audited": 1,
    "documents_fetched": 1,
    "documents_fetch_failed": 0,
    "verdict_counts": {"satisfied": 1, "unsatisfied": 0}
  }
}
```

`verdict` is always one of `satisfied` / `unsatisfied` — a binary call,
no third "needs review" value. A verdict can only come back `satisfied`
if the judge's own `confidence` clears `CONFIDENCE_THRESHOLD` (0.8,
`ocr_auditor/contracts.py`); anything less confident is forced to
`unsatisfied` regardless of what the model said, so low confidence is the
human-review signal — a low-confidence `unsatisfied` means "this needs a
human to check", not "this document fails the requirement" outright.
`reasoning` is used internally by the judge step (improves verdict
quality, logged on failure) but is deliberately not part of this output
contract — see `ocr_auditor/contracts.py`.

If you only have the older `final_output.json` + `manifest.json` shape
(predicted-conditions' own data), convert it first with
`scripts/manifest_to_audit_requests.py` (dev/test convenience only — not
used by the core engine; see its module docstring for the OCR-key-
derivation logic it uses when a manifest has no `artifacts[]` entry for a
document).

## Architecture

```
Fetcher -> Judge -> Report
```

A linear [LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph`
(`ocr_auditor/graph.py`) wiring three deterministic-except-one-step stages:

| Stage | Module | What it does |
|---|---|---|
| Fetch | `ocr_auditor/ocr_fetcher.py` | Retrieve the raw OCR text from the request's `bucket`/`key` — `S3OCRTextFetcher` (real) or `LocalDirOCRTextFetcher` (local fixtures). |
| Judge | `ocr_auditor/judge.py` + `prompts.py` | One LLM call per document: full OCR text + that document's unsatisfied specs → a verdict per spec, grounded only in quoted text. |
| Report | `ocr_auditor/graph.py` (`_report_node`) | Aggregate per-document verdicts into an `AuditReport` with summary counts. |

See `ocr_auditor/contracts.py` for the full input/output pydantic schemas.

## Running locally (no AWS, no deployment)

```bash
pip install -r requirements.txt

# Dry run: exercises fetch -> report, skips the LLM call entirely (no API
# key needed).
python scripts/run_local.py \
  --audit-requests tests/fixtures/sample_audit_requests.json \
  --ocr-dir tests/fixtures/ocr_texts \
  --dry-run

# Real run: calls the LLM judge step (requires ANTHROPIC_API_KEY).
export ANTHROPIC_API_KEY=...
python scripts/run_local.py \
  --audit-requests tests/fixtures/sample_audit_requests.json \
  --ocr-dir tests/fixtures/ocr_texts

# Against real S3 (requires .env's TASK_TILE_S3_ACCESS_KEY/
# TASK_TILE_S3_SECRET_KEY) -- omit --ocr-dir:
python scripts/run_local.py --audit-requests /tmp/my_audit_requests.json
```

`tests/fixtures/` pairs real spec wording (from
`predicted-conditions/data/canonical_doc_specs.json`) with **synthetic**
OCR text — see `tests/fixtures/README.md`.

## Running tests

```bash
pip install -r requirements.txt
pytest
```

All tests run offline (no AWS, no LLM API calls) via `dry_run=True` and a
fake LLM stand-in in `tests/test_judge.py`.

## Deployment

`infra/` is an AWS CDK stack (`OcrAuditorStack`) deploying a single
container-image Lambda behind a Function URL — see
`infra/stacks/ocr_auditor_stack.py`. It is a **genuinely separate** stack
from `predicted-conditions`' own (no shared Lambda, table, or runtime; see
spec `#deployment-shape`), but is deployed into the **same shared AWS
account** predicted-conditions already uses (`828351637694`, `us-east-2`),
rather than standing up a new one.

**Auth**: the Function URL is `FunctionUrlAuthType.NONE` (not
`AWS_IAM`/SigV4) — callers authenticate with a static `x-api-key` header
instead (checked in `api/main.py`'s `_check_api_key()`), the same pattern
predicted-conditions itself uses. This means any caller can reach it over
plain HTTP with just the key, without needing AWS credentials in this
account at all.

Tasktile OCR bucket access (`tasktile-staging`, a **different** AWS account
from the one this Lambda runs in) uses dedicated static credentials
(`TASK_TILE_S3_ACCESS_KEY`/`TASK_TILE_S3_SECRET_KEY`), not an IAM role on
this stack's own Lambda — see `ocr_auditor/ocr_fetcher.py`.

All five secrets (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
`TASK_TILE_S3_ACCESS_KEY`, `TASK_TILE_S3_SECRET_KEY`, `API_KEY`) live in
Secrets Manager, hydrated into `os.environ` at Lambda cold start by
`ocr_auditor/secrets.py`. They are **never** passed as CloudFormation
properties — push/update them out-of-band after any deploy:

```bash
cd infra
pip install -r requirements.txt
export OCR_AUDITOR_AWS_ACCOUNT_ID=828351637694
export OCR_AUDITOR_AWS_REGION=us-east-2
export OCR_AUDITOR_STAGE=dev   # or "prod"
cdk deploy

# then push real secret values (see AuditorSecretsArn in the deploy output)
aws secretsmanager put-secret-value --secret-id <AuditorSecretsArn> \
  --secret-string '{"ANTHROPIC_API_KEY":"...","OPENAI_API_KEY":"...","OPENROUTER_API_KEY":"...","TASK_TILE_S3_ACCESS_KEY":"...","TASK_TILE_S3_SECRET_KEY":"...","API_KEY":"..."}'
```

**Model / cross-provider fallback**: the judge step (`ocr_auditor/judge.py`)
now calls `openai/gpt-5.6-luna` **via OpenRouter** (`OPENROUTER_MODEL`) by
default — this is the DEFAULT PRIMARY, not just an escape hatch.
`claude-sonnet-4-5-20250929` (`AUDITOR_MODEL`, direct Anthropic) is kept
only as the safety-net model used if OpenRouter can't be reached
(`OPENROUTER_API_KEY` missing/unusable) or if `PRIMARY_PROVIDER=anthropic`
is pinned explicitly — see "Emergency primary-provider override" below.

⚠️ **This switch is UNVERIFIED end-to-end.** Unlike the previous default
(`anthropic/claude-sonnet-5.5` via OpenRouter, confirmed live 2026-11-19 —
see the note further down), nobody has yet confirmed that this OpenRouter
workspace's guardrail allowlists `openai/gpt-5.6-luna`. Check
`https://openrouter.ai/workspaces/predicted-conditions/guardrails` and/or
run one real end-to-end call before relying on this in production.

⚠️ **There is deliberately no Tier-2 fallback for this default primary.**
The old Tier-2 cross-provider fallback (automatically retrying against
OpenAI's `gpt-5.1`, via `OPENAI_FALLBACK_MODEL`, on a retryable/overload-shaped
error — HTTP 429/500/502/503/529, or a timeout/connection/overload-looking
exception, see `_is_retryable_error()`) only fires when the primary is
Anthropic. Since OpenRouter is the default primary now, a retryable
`gpt-5.6-luna` failure (or a guardrail-rejection 404, per the point above)
just fails the document outright — there's no automatic retry onto another
provider. That Tier-2 path still exists and still works exactly as before,
but only if you explicitly pin `PRIMARY_PROVIDER=anthropic`. Worth
revisiting (e.g. by re-adding an OpenRouter→Anthropic or OpenRouter→OpenAI
fallback) if `gpt-5.6-luna`'s reliability in production doesn't hold up.

⚠️ **Gotcha #2 — matching is by index, not specification text.**
`RawVerdict` used to rely on the model echoing the specification text back
100% verbatim to match it to `specifications[i]`. That's fragile across
providers in practice: Claude mostly complies, but GPT-5/5.1 sometimes echo
the prompt's own `"1. "`-style numbering prefix back along with it,
silently breaking an exact-string match and turning every real verdict
into a false "model dropped this spec" fail-safe result (`unsatisfied`,
confidence `0.0`) — indistinguishable from a real finding unless you check
the logs. Fixed by having the model return a 1-based `index` instead
(matched against the prompt's own numbered list), with the specification
text kept only for readability/debugging, never for matching. See
`RawVerdict.index`'s docstring in `ocr_auditor/judge.py`.

Also worth knowing: plain `gpt-5`'s `.with_structured_output()` was observed
to be flakier than `gpt-5.1` at real document scale (~144K char OCR text, 22
specs) — same prompt, byte-for-byte, roughly 1-in-3 runs silently returned
zero verdicts (no exception). `gpt-5.1` ran reliably (3/3 in testing) at the
same price ($1.25/1M input, $10/1M output — not a price jump from `gpt-5`).

**Emergency primary-provider override**: as of the `gpt-5.6-luna` switch
above, `PRIMARY_PROVIDER` left unset (`""`) now means **run on OpenRouter**
by default, not Anthropic. So the override scenarios are now the reverse
of how this section originally read (kept below for history): if
`OPENROUTER_API_KEY` goes stale, or the OpenRouter workspace's guardrail
rejects `openai/gpt-5.6-luna` (see the ⚠️ notes above — this is genuinely
possible and unverified), set `PRIMARY_PROVIDER=anthropic` **or**
`PRIMARY_PROVIDER=openai` (a plain Lambda env var —
`aws lambda update-function-configuration`, no redeploy needed) to run
entirely on that provider instead, bypassing OpenRouter construction
altogether:

```bash
aws lambda update-function-configuration --function-name ocr-auditor-agent-dev \
  --region us-east-2 \
  --environment "Variables={...<all existing vars>...,PRIMARY_PROVIDER=anthropic}"
# or PRIMARY_PROVIDER=openai
```

Flip it back to `""` once `OPENROUTER_API_KEY`/the guardrail issue is
fixed. The original scenario this override was built for — a
dead/revoked `ANTHROPIC_API_KEY` failing every request with a
`401 authentication_error` (deliberately *not* retryable, see above, so
it wouldn't even reach the old Tier-2 fallback either) — is still handled
the same way, just by pinning `PRIMARY_PROVIDER=openai` or
`PRIMARY_PROVIDER=openrouter` instead, since Anthropic is no longer the
thing you'd be routing *away from* by default. Mirrors predicted-conditions'
own identical `PRIMARY_PROVIDER` override mechanism either way.

⚠️ **Gotcha #3 — don't let the escape hatch become a second single point
of failure.** On 2026-11-19, `PRIMARY_PROVIDER=openai` was left active from
an earlier Anthropic outage. In the meantime `ANTHROPIC_API_KEY` came back
healthy, but `OPENAI_API_KEY` had separately gone stale — so the service
was fully down (`500`s on every request) even though a perfectly good
Anthropic key was sitting right there unused, just because the override
flag was still pointed at the now-broken provider. Two takeaways:

1. **Flip `PRIMARY_PROVIDER` back to `""` as soon as the original problem is
   fixed** — don't leave an override active "just in case," since it can
   itself become the outage later.
2. **`PRIMARY_PROVIDER=openrouter` exists as a *second*, independent
   escape hatch** (ported from predicted-conditions, see that repo's
   `docs/openrouter-integration.md`) — OpenRouter proxies to Claude via its
   own `OPENROUTER_API_KEY`, unrelated to either direct provider key. If
   one override's key is also dead, there's now another one to try instead
   of being fully down. See `ocr_auditor/judge.py`'s `_get_openrouter_llm()`
   for the exact construction and known model-specific quirks (mandatory
   high reasoning effort on Claude unless `OPENROUTER_REASONING_EFFORT` is
   set explicitly; ambiguous `402` errors that can mean either a per-key
   weekly cap or an exhausted org credit balance).

This OpenRouter path was confirmed live end-to-end on 2026-11-19 (real
Sahay Appraisal Report call through `PRIMARY_PROVIDER=openrouter`) — but
**at that time the OpenRouter workspace's guardrail only allowlisted
`anthropic/claude-sonnet-5.5`**; a first attempt with
`anthropic/claude-sonnet-4.5` (this repo's own `AUDITOR_MODEL` generation,
tried as a closer match) came back as a `404`
("0 endpoints... matching your guardrail restrictions"). `OPENROUTER_MODEL`
defaulted to `anthropic/claude-sonnet-5.5` for that reason.

⚠️ **`OPENROUTER_MODEL` has since been changed to default to
`openai/gpt-5.6-luna`** (see "Model / cross-provider fallback" above), and
that specific guardrail-allowlist check has **not** been re-run against
this new model/value — check
`https://openrouter.ai/workspaces/predicted-conditions/guardrails` and/or
make one real end-to-end call before trusting this in production. If the
guardrail still only allowlists Claude models, every judge call will get
the same `404` described above, and — unlike the Anthropic-primary
configuration this repo used to ship with — there is no automatic Tier-2
fallback to catch that, so the whole service would go down until
`PRIMARY_PROVIDER` is pinned to `"anthropic"` or `"openai"`.

⚠️ **Gotcha** (see the comment above `agent_secrets` in
`infra/stacks/ocr_auditor_stack.py`): never derive
`generate_secret_string`'s template from `SECRET_KEYS` — changing that
property on an existing `AWS::SecretsManager::Secret` makes CloudFormation
regenerate the *entire* secret value on the next `cdk deploy`, silently
wiping out whatever real values were pushed out-of-band. The template is
deliberately a fixed `"{}"`, independent of `SECRET_KEYS`, so adding new
keys later can't trigger this again.

Calling the deployed agent once secrets are pushed:

```bash
curl -X POST "<FunctionUrl from deploy output>" \
  -H "Content-Type: application/json" \
  -H "x-api-key: <API_KEY>" \
  -d '{"audit_requests": [...]}'
```

## Repo layout

```
ocr_auditor/                          # core library (fetch, judge, graph, contracts)
api/                                   # Lambda handler + Dockerfile
scripts/run_local.py                   # CLI runner against local fixtures or real S3
scripts/manifest_to_audit_requests.py  # dev/test-only: old manifest shape -> AuditRequest
infra/                                  # CDK stack
tests/                                  # pytest suite + fixtures
docs/ocr-auditor-agent-spec.md          # the design spec this repo implements
```
