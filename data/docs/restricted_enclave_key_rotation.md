---
doc_id: SOP-ENC-003
title: Air-Gapped Enclave Key Rotation and Egress Controls
classification: RESTRICTED
---

## Cryptographic Key Rotation Schedule
In disconnected sovereign enclaves, Hardware Security Module (HSM) master wrapping keys must be rotated every 90 days using dual-custody approval from two cleared security officers. Emergency key revocation must complete across all cluster nodes within 2 hours of compromise detection.

## Zero-Trust Egress Policy
Kubernetes workloads operating inside restricted enclaves must enforce a default-deny egress `NetworkPolicy`. Model inference pods are permitted to communicate solely with the internal vector database (`qdrant:6333`) and local inference gateway (`ollama:11434`); outbound internet routing is physically and logically blocked.

## Cross-Domain Image Transfer
Container images entering an air-gapped enclave must pass offline vulnerability scanning with zero Critical or High CVEs, be cryptographically signed with Cosign, and include a verified Software Bill of Materials (SBOM) generated from locked dependency manifests (`uv.lock`).
