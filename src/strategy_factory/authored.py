"""Import predeclared authored strategies through the same immutable artifact contract."""

from collections.abc import Mapping

from .artifact import strategy_artifact_from_dict


def authored_catalogue(plan: Mapping):
    """Require a finite, exclusive catalogue; authored code receives no trust exemption."""
    values = plan.get("authored_artifacts")
    if not isinstance(values, list) or not values:
        raise ValueError("explicit nonempty authored_artifacts required")
    if plan.get("generation_prompts") or plan.get("frozen_failed_screen"):
        raise ValueError("authored catalogue cannot mix generation or repair replay")
    maximum = plan["budget"]["max_candidates"]
    if type(maximum) is not int or maximum < len(values):
        raise ValueError("authored catalogue exceeds the predeclared budget")
    artifacts = tuple(strategy_artifact_from_dict(value) for value in values)
    if len({item.artifact_hash for item in artifacts}) != len(artifacts):
        raise ValueError("duplicate authored artifact")
    return artifacts
