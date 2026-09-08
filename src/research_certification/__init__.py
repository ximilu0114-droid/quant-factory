"""Strict source-evidence certification for one complete research snapshot.

The v1 verifier supports explicit action-free scopes. The v2 verifier additionally
supports source-resolved fixed-net cash and integral stock entitlements.
Source signatures establish provenance under an independently approved trust
policy; neither an owner signature nor a submitted ``ready`` flag supplies
missing market facts. Synthetic source evidence remains synthetic permanently.
"""

from .contracts import (
    CORPORATE_ACTION_EVIDENCE_KINDS,
    CORPORATE_ACTION_VERIFIER_VERSION,
    REQUIRED_EVIDENCE_KINDS,
    VERIFIER_VERSION,
    CertificationRequest,
    ResearchDataCertificationError,
    ResearchDataTrustPolicy,
    VerifiedResearchDataCertification,
    assert_verified_research_data_certification,
    certification_request_from_dict,
    trust_policy_from_dict,
    verify_research_data_certification,
)

__all__ = [
    "CORPORATE_ACTION_EVIDENCE_KINDS",
    "CORPORATE_ACTION_VERIFIER_VERSION",
    "REQUIRED_EVIDENCE_KINDS",
    "VERIFIER_VERSION",
    "CertificationRequest",
    "ResearchDataCertificationError",
    "ResearchDataTrustPolicy",
    "VerifiedResearchDataCertification",
    "assert_verified_research_data_certification",
    "certification_request_from_dict",
    "trust_policy_from_dict",
    "verify_research_data_certification",
]
