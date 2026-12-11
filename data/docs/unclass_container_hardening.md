---
doc_id: SOP-CON-001
title: Container Hardening Standard
classification: UNCLASS
---

## Non-Root Execution
All production containers deployed in enterprise or public sector environments must run as a dedicated unprivileged user with a non-login shell (for example, UID 10001). Running containers as root is prohibited because an application exploit could allow privilege escalation on the host node.

## Multi-Stage Builds and Minimal Dependencies
Dockerfiles must separate build-time dependencies from runtime dependencies using multi-stage builds. Test frameworks, linters, and compilers (such as pytest and ruff) must be excluded from final runtime images via `--no-dev` to minimize the CVE attack surface during ATO security scans.

## Network Binding and Health Probes
Local development containers should bind published ports explicitly to `127.0.0.1` rather than `0.0.0.0` to prevent unintended LAN exposure. Every web service must expose a lightweight `/health` endpoint and define a container `HEALTHCHECK` or Kubernetes readiness probe.
