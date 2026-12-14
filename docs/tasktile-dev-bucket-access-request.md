# Tasktile `tasktile-dev` bucket access — request & findings

Companion to [`tasktile-bucket-access-request.md`](tasktile-bucket-access-request.md)
(which covers `tasktile-staging`, now resolved and confirmed working). This
doc exists because `tasktile-staging` access does **not** cover
`tasktile-dev` — a separate bucket, in a separate region, that a real slice
of manifests actually point OCR artifacts at. Until this is granted too,
those loans get **zero** benefit from the OCR Auditor no matter how good its
judge/cross-reference logic gets.

## What's confirmed (read-only diagnostic, no writes made, 2026-12-14)

Of the 17 locally cached `compiled_inputs/*/manifest.json` samples (in the
`predicted-conditions` repo) that carry an `artifacts[]` array, 12 point at
`tasktile-staging` and **5 point at `tasktile-dev` instead**: `montes`,
`niccum`, `nyarko`, `nyarko_reeval`, `weingarten` (see
`docs/ocr-auditor-agent-spec.md`'s "OCR retrieval mechanism" section in that
repo). That's ~30% of the real sample — not an edge case.

| Check | Result |
|---|---|
| Credential used | `TASK_TILE_S3_ACCESS_KEY`/`TASK_TILE_S3_SECRET_KEY` (the same dedicated, Tasktile-issued credential that already works for `tasktile-staging` — **not** this project's own AWS account) |
| IAM identity (from the `AccessDenied` message itself) | `arn:aws:iam::872194582181:user/svc.fintor.tasktile.stg` — note the credential's own name is scoped to **`.stg`** (staging) |
| `tasktile-staging` `GetObject` (control check, same run) | **Succeeds** — 249,153 bytes fetched live from a real OCR artifact, confirming the credential itself is healthy and this isn't a general auth problem |
| `tasktile-dev` `HeadBucket` | `403 Forbidden` — bucket exists, region `us-east-1` (staging is a different region), not covered by this identity |
| `tasktile-dev` `GetObject` on a real, known OCR artifact key* | `AccessDenied`: *"User: .../svc.fintor.tasktile.stg is not authorized to perform: s3:GetObject ... because no identity-based policy allows the s3:GetObject action"* |

\* Key tested:
`clients/9480b522-c02e-47de-a3d6-bc4e526745f1/jobs/4583a339-9583-4a0f-83bf-a1f0549f95b0/blobs/08e37601-4259-4a80-82f2-b74608f13958/ocr/da616d88-454c-485b-8f7c-c52361e11bcf.txt`
— a real `manifest.artifacts[]` entry from `compiled_inputs/montes/manifest.json`
in the `predicted-conditions` repo, not a guess.

**Conclusion**: this is narrower and more specific than the original
`tasktile-staging` ask. The credential isn't a generic cross-account AWS
principal needing a bucket-policy grant from scratch — it's an **IAM user
Tasktile itself already issued us, explicitly scoped to staging only** (its
own name says so: `svc.fintor.tasktile.stg`). The ask is simply to extend
that same identity's permissions (or issue an equivalent `.dev`-scoped one)
to also cover `tasktile-dev`.

## What to ask for

Whoever manages this IAM user on Tasktile's side (account `872194582181`)
needs to attach a policy statement to `svc.fintor.tasktile.stg` (or
issue/attach an equivalent grant) allowing:

```json
{
  "Effect": "Allow",
  "Action": "s3:GetObject",
  "Resource": "arn:aws:s3:::tasktile-dev/clients/*/jobs/*/blobs/*/ocr/*"
}
```

(scoped to the `ocr/` prefix only, same as the staging grant — this agent
never needs the original PDF blobs, just the OCR `.txt` artifacts.) No
change needed on our side — `S3OCRTextFetcher`/`resolve_bucket_key()`
already read `source.bucket` per artifact rather than hardcoding either
bucket name, so once the grant lands, `tasktile-dev`-sourced documents
start working with zero code changes.

## Who to route this to

Since the credential (`TASK_TILE_S3_ACCESS_KEY`/`TASK_TILE_S3_SECRET_KEY`,
IAM user `svc.fintor.tasktile.stg`) was clearly issued *by* Tasktile for
*this* project already, whoever arranged that original staging grant is the
right person to ask for the `tasktile-dev` extension too — this is almost
certainly the same conversation/ticket, not a new vendor relationship to
establish from zero.

## Once access is granted

1. No env var or code change needed — `source.bucket` is already read
   per-artifact.
2. Re-run the real 4-loan / `montes`-style test set that includes
   `tasktile-dev`-sourced loans and confirm live `GetObject` succeeds the
   same way the `tasktile-staging` control check above does.
3. Pull a handful of real `tasktile-dev` OCR artifacts to spot-check they
   have the same `.txt` format assumptions as `tasktile-staging` (page
   boundaries, encoding) before trusting verdicts on those loans in
   production.
