# NovaTech Engineering Handbook (2026)

## Remote & Hybrid Work Policy
Full-time engineers may work remotely up to 3 days per week. Core collaboration hours are
10:00 AM to 4:00 PM IST. Working from outside India for more than 14 calendar days requires
written sign-off from both HR and InfoSec at least 10 business days in advance.

## Equipment & Learning Stipend
Every engineer receives a ₹1,20,000 laptop refresh budget every 3 years and an annual
₹40,000 learning stipend covering technical books, cloud sandboxes, and AI engineering courses.
Unused learning stipends expire on March 31 and do not roll over to the next fiscal year.

## Production Incident Response
Severity-1 (SEV-1) incidents must be acknowledged within 15 minutes via PagerDuty. A blameless
postmortem document must be published within 48 hours of resolution and reviewed during Friday's
engineering sync.

### Common API Error Codes
- `ERR_429_QUOTA_BURST`: Triggered when a tenant exceeds 120 requests per minute on the inference
  gateway. Remediation: apply exponential backoff starting at 2 seconds and verify token-bucket
  burst settings in `gateway.yaml`.
- `ERR_504_EMBED_TIMEOUT`: Triggered when batch embedding takes longer than 30 seconds.
  Remediation: lower `UPSERT_BATCH_SIZE` from 100 to 50 and check upstream network latency.