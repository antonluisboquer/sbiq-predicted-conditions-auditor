"""AWS CDK stack for the OCR Auditor Agent.

Deliberately a SEPARATE stack/deployment from predicted-conditions' own
`PredictedConditionsStack` (see docs/ocr-auditor-agent-spec.md
#deployment-shape): no shared Lambda, no shared DynamoDB checkpoint table,
no live code import. The only coupling is the JSON data contract
(`ocr_auditor.contracts`).

This agent is stateless and read-only (it doesn't write back into
predicted-conditions' state), so unlike that stack there is no DynamoDB
table or checkpoint-offload S3 bucket here at all -- just the Lambda
function itself.

Lambda-only (no Fargate): a per-document LLM judge call plus a handful of
documents per request_requests batch is expected to run well under
Lambda's 900s cap -- revisit only if the "Long-context handling" /
multi-document chunking fallback from the spec's #audit-logic section ends
up needing longer-running batch jobs.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_ecr_assets as ecr_assets,
    aws_iam as iam,
    aws_lambda as lambda_,
    aws_secretsmanager as secretsmanager,
)
from constructs import Construct

REPO_ROOT = Path(__file__).resolve().parents[2]

# Keep in sync with ocr_auditor/secrets.py:SECRET_KEYS.
SECRET_KEYS = [
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "TASK_TILE_S3_ACCESS_KEY",
    "TASK_TILE_S3_SECRET_KEY",
    "API_KEY",
]

_DOCKER_BUILD_EXCLUDES = [
    ".venv",
    "venv",
    ".git",
    "tests",
    "docs",
    "infra",
    "*.log",
    "*.zip",
]
_DOCKER_PLATFORM = ecr_assets.Platform.LINUX_ARM64

_IMAGE_SOURCE_PATHS = ["api/Dockerfile", "api/requirements.txt", "ocr_auditor", "api"]


def _image_source_hash() -> str:
    """CDK's default docker-asset source hash has been known to miss
    Dockerfile-only edits on large repo trees (see predicted-conditions'
    identical workaround) -- compute our own content hash of exactly the
    shipped files and pass it as extra_hash to force rebuilds reliably."""
    h = hashlib.sha256()
    paths: list[Path] = []
    for rel in _IMAGE_SOURCE_PATHS:
        p = REPO_ROOT / rel
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            paths.extend(sorted(f for f in p.rglob("*") if f.is_file()))
    for f in sorted(paths):
        h.update(str(f.relative_to(REPO_ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _deploy_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


class OcrAuditorStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, stage: str = "dev", **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        is_prod = stage == "prod"
        suffix = "" if is_prod else f"-{stage}"

        # Real secret values are NOT passed to CDK/CloudFormation -- pushed
        # out-of-band via `aws secretsmanager put-secret-value` after
        # `cdk deploy`, same pattern as predicted-conditions.
        #
        # IMPORTANT: `generate_secret_string`'s template is DELIBERATELY NOT
        # derived from SECRET_KEYS (don't do `",".join(f'"{k}":""' for k in
        # SECRET_KEYS)` here, however tempting). AWS::SecretsManager::Secret
        # regenerates its ENTIRE SecretString -- wiping out any real values
        # already pushed out-of-band -- on any stack update that changes the
        # GenerateSecretString property at all, even just adding a new key
        # to the template string. Keeping this template fixed and totally
        # independent of SECRET_KEYS means future SECRET_KEYS additions
        # don't silently nuke already-deployed secrets on the next
        # `cdk deploy`. (Hit this exact bug once already -- see git log.)
        agent_secrets = secretsmanager.Secret(
            self,
            "AuditorSecrets",
            secret_name=(None if is_prod else f"ocr-auditor-secrets{suffix}"),
            description=f"ocr-auditor-agent API keys ({stage}). Managed out-of-band.",
            generate_secret_string=secretsmanager.SecretStringGenerator(
                secret_string_template="{}",
                generate_string_key="_cfn_placeholder",
                exclude_punctuation=True,
            ),
        )

        auditor_fn = lambda_.DockerImageFunction(
            self,
            "AuditorFunction",
            function_name=(None if is_prod else f"ocr-auditor-agent{suffix}"),
            description=f"OCR Auditor Agent ({stage}) -- see docs/ocr-auditor-agent-spec.md",
            code=lambda_.DockerImageCode.from_image_asset(
                str(REPO_ROOT),
                file="api/Dockerfile",
                exclude=_DOCKER_BUILD_EXCLUDES,
                platform=_DOCKER_PLATFORM,
                extra_hash=_image_source_hash(),
            ),
            memory_size=2048,
            # 900s is the Lambda platform maximum. A single document's
            # fetch+judge call runs in ~1-2 minutes; this gives headroom for
            # a batch of several documents in one audit_requests payload
            # (processed sequentially -- see ocr_auditor/graph.py) without
            # needing a Fargate worker (see module docstring).
            timeout=Duration.seconds(900),
            architecture=lambda_.Architecture.ARM_64,
            environment={
                "AGENT_SECRETS_ARN": agent_secrets.secret_arn,
                # No longer the default primary -- see OPENROUTER_MODEL /
                # PRIMARY_PROVIDER below. Still the Anthropic safety-net
                # model used if OpenRouter can't be reached, or if
                # PRIMARY_PROVIDER=anthropic is pinned explicitly.
                "AUDITOR_MODEL": _deploy_env("AUDITOR_MODEL", "claude-sonnet-4-5-20250929"),
                # Tier 2 cross-provider fallback (ocr_auditor/judge.py),
                # only ever invoked if the primary call fails with a
                # retryable/overload-shaped error AND the primary is
                # Anthropic (default fallthrough, or an explicit
                # PRIMARY_PROVIDER=anthropic pin) AND OPENAI_API_KEY is set
                # in Secrets Manager (see ocr_auditor/secrets.py). Does NOT
                # apply while OpenRouter (gpt-5.6-luna) is the default
                # primary -- see judge.py's note above DEFAULT_MODEL.
                # Harmless to set even if the key isn't present -- fallback
                # stays fully disabled either way.
                "OPENAI_FALLBACK_MODEL": _deploy_env("OPENAI_FALLBACK_MODEL", "gpt-5.1"),
                # "low" confirmed working and fast for this fallback's use
                # case (it's a rare last-resort path, not the everyday
                # model) -- see ocr_auditor/judge.py's _get_fallback_llm().
                "OPENAI_REASONING_EFFORT": _deploy_env("OPENAI_REASONING_EFFORT", "low"),
                # DEFAULT PRIMARY PROVIDER (ocr_auditor/judge.py's
                # _get_openrouter_llm()) -- an OpenAI-API-compatible proxy,
                # independent of both ANTHROPIC_API_KEY and
                # OPENAI_API_KEY. See OPENROUTER_API_KEY in Secrets Manager
                # (ocr_auditor/secrets.py) -- harmless to set these even if
                # that key isn't present, same as the OpenAI fallback above.
                #
                # ⚠️ UNVERIFIED whether this OpenRouter workspace's
                # guardrail allowlists "openai/gpt-5.6-luna" -- it was
                # previously confirmed (2026-11-19) to only allowlist
                # "anthropic/claude-sonnet-5.5" ("anthropic/claude-sonnet-4.5"
                # got a 404, "0 endpoints... matching your guardrail
                # restrictions"). Check
                # https://openrouter.ai/workspaces/predicted-conditions/guardrails
                # and/or run one real end-to-end call before trusting this
                # in prod. See ocr_auditor/judge.py's OPENROUTER_MODEL.
                "OPENROUTER_MODEL": _deploy_env("OPENROUTER_MODEL", "openai/gpt-5.6-luna"),
                "OPENROUTER_MAX_TOKENS": _deploy_env("OPENROUTER_MAX_TOKENS", "8192"),
                "OPENROUTER_REASONING_EFFORT": _deploy_env("OPENROUTER_REASONING_EFFORT", "low"),
                # Escape-hatch override (ocr_auditor/judge.py's
                # _primary_provider_mode()) -- normally "" (runs on
                # OpenRouter/gpt-5.6-luna, the default primary, as above).
                # Set to "anthropic" or "openai" here (or via a direct `aws
                # lambda update-function-configuration` for an instant,
                # no-redeploy flip) to run entirely on that provider
                # instead, e.g. if the OpenRouter guardrail rejects
                # gpt-5.6-luna or its key goes stale. Having both options
                # matters: if whichever one you flip to also has a stale
                # key, you still have the other to try instead of being
                # fully down (this happened once already -- see
                # judge.py's _get_openrouter_llm() docstring).
                "PRIMARY_PROVIDER": _deploy_env("PRIMARY_PROVIDER", ""),
                # NOT "AWS_REGION" -- that name is reserved by the Lambda
                # runtime and always gets force-set to wherever this
                # function itself is deployed (see ocr_fetcher.py). This is
                # tasktile-staging's own region, independent of that.
                "TASK_TILE_S3_REGION": _deploy_env("TASK_TILE_S3_REGION", "us-west-2"),
            },
        )
        agent_secrets.grant_read(auditor_fn)

        # --- Tasktile OCR bucket access (spec open question #1) ---
        # RESOLVED: dedicated static credentials (TASK_TILE_S3_ACCESS_KEY/
        # TASK_TILE_S3_SECRET_KEY, a separate Tasktile-scoped IAM user, NOT
        # this stack's own Lambda role) are hydrated from Secrets Manager
        # at cold start (ocr_auditor/secrets.py) and used directly by
        # S3OCRTextFetcher.from_env() -- confirmed working against
        # `tasktile-staging` (see docs/tasktile-bucket-access-request.md
        # for the resolution). No IAM policy grant on the Lambda's own role
        # is needed for that path, since the S3 calls authenticate as a
        # different, externally-managed identity entirely.
        #
        # The block below is an ALTERNATIVE path, not currently used: if
        # Tasktile later grants access via a bucket policy on this stack's
        # own Lambda role, or an assumable cross-account role, instead of
        # handing out static keys, set ONE of the two env vars below before
        # `cdk deploy` to switch to that mechanism instead.
        source_bucket_name = _deploy_env("OCR_SOURCE_BUCKET_NAME")
        source_bucket_role_arn = _deploy_env("OCR_SOURCE_BUCKET_ROLE_ARN")
        if source_bucket_name:
            auditor_fn.add_to_role_policy(
                iam.PolicyStatement(
                    actions=["s3:GetObject"],
                    resources=[f"arn:aws:s3:::{source_bucket_name}/*"],
                )
            )
        elif source_bucket_role_arn:
            auditor_fn.add_to_role_policy(
                iam.PolicyStatement(
                    actions=["sts:AssumeRole"],
                    resources=[source_bucket_role_arn],
                )
            )
            auditor_fn.add_environment("OCR_SOURCE_BUCKET_ROLE_ARN", source_bucket_role_arn)
        # else: neither alternative env var is set -- expected/normal.
        # S3OCRTextFetcher.from_env() uses the static TASK_TILE_S3_* secret
        # values hydrated above instead (the default, working path).

        # Lambda Function URL -- simple HTTP entry point, no API Gateway
        # needed for a single-endpoint read-only service.
        #
        # auth_type=NONE (not AWS_IAM): callers (e.g. predicted-conditions,
        # or any other service) authenticate with a static `x-api-key`
        # header checked in api/main.py's handler() instead of signing
        # requests with AWS SigV4 -- same pattern as predicted-conditions'
        # own API_KEY/x-api-key middleware, and avoids requiring every
        # caller to hold AWS credentials in this specific account.
        function_url = auditor_fn.add_function_url(
            auth_type=lambda_.FunctionUrlAuthType.NONE,
            invoke_mode=lambda_.InvokeMode.BUFFERED,
        )

        CfnOutput(self, "FunctionUrl", value=function_url.url)
        CfnOutput(self, "AuditorSecretsArn", value=agent_secrets.secret_arn)
        CfnOutput(self, "LambdaFunctionName", value=auditor_fn.function_name)
        CfnOutput(self, "Stage", value=stage)
