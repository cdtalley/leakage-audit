"""leakage-audit: catch target, temporal and post-outcome leakage in tabular ML data."""

from leakage_audit.audit import AuditConfig, AuditReport, Finding, Severity, audit

__all__ = ["AuditConfig", "AuditReport", "Finding", "Severity", "audit"]
__version__ = "0.1.0"
