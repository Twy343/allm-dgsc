# GCP GPU quota request

Submitted December 4, 2026, 19:37 EST for project `hpml-hw-512521`
(`584737006371`). No RTX VM or new disk remained after provisioning attempts.

- Region: `us-east4`.
- GPU family: `NVIDIA_RTX_PRO_6000`.
- Requested quota: 1; granted at submission: 0.
- Preference: `allm-rtx6000-us-east4-20261204`.
- Trace: `2cb96125-cff0-42da-b402-324c078ae43d`.
- Final response at 19:37:46 EST: `Quota request denied`; granted quota remains0.
- Initial `reconciling: true` was transient and was not approval.
- Purpose: inference-only DiffusionGemma context-update experiments; one GPU
  at a time, no training or fine-tuning.

The first CLI attempt exhausted the shared client project's daily quota-request
allowance. Enabled `cloudquotas.googleapis.com` in this project, then successfully
submitted using `--billing-project=hpml-hw-512521`. No GPU quota was bypassed.
The existing Insomnia request remains separate and was not changed.
No further GCP quota requests or VM retries are planned after the user's stop
instruction. The API response did not provide a detailed denial reason.

```powershell
gcloud quotas preferences describe allm-rtx6000-us-east4-20261204 --project=584737006371 --billing-project=hpml-hw-512521 --format=json
```

Provisioning attempts before this request: `us-central1-b/c/f` returned capacity
errors; `us-east4-b` returned a configuration/capacity error; `us-east4-c`,
`us-east1-b/d` and `us-west1-a/b` returned GPU-family quota0. Capacity errors do
not demonstrate available quota. Quota approval does not guarantee VM capacity.
