---
doc_id: SOP-INC-002
title: Tier-3 Incident Response and RCA Procedure
classification: CUI
---

## Severity 1 Escalation Window
Any Severity 1 outage affecting more than 500 virtual desktop endpoints or authentication brokers must be escalated to Tier-3 Lead Engineering within 15 minutes of detection. An incident bridge must be opened and a designated Incident Commander assigned immediately.

## Root Cause Analysis and Remediation
Within 48 hours of service restoration, Tier-3 engineering must publish a formal Root Cause Analysis (RCA) documenting the timeline, contributing factors, and permanent corrective actions. Temporary workarounds must be tracked as change tickets with an expiration date not exceeding 30 days.

## Audit Logging Requirements
All privileged administrative actions and automated AI triage tool invocations must emit structured JSON audit logs containing timestamp, caller identity, request ID, and target resource. Audit logs must be retained for a minimum of 365 days in an append-only store.
