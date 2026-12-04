# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool
from vllm.exceptions import VLLMValidationError

EXPECTED_VERIFY_TOKENS = "expected_verify_tokens"
SCENARIO_VERIFICATION_CONFIG = "scenario_verification_config"


class ScenarioVerificationConfig(BaseModel):
    """Per-request target verification limits, including the anchor token."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: StrictBool = False
    default_verify_tokens: Annotated[int, Field(strict=True, ge=1)] | None = None
    scene_rules_path: Annotated[str, Field(strict=True, min_length=1, pattern=r"\S")] | None = None
    strict_request_validation: StrictBool = False
    log_interval: Annotated[int, Field(strict=True, ge=0)] = 50

    def validate_width(self, max_verify_tokens: int) -> None:
        if self.default_verify_tokens is not None and self.default_verify_tokens > max_verify_tokens:
            raise ValueError(f"scenario_verification_config.default_verify_tokens must be <= {max_verify_tokens}")

    def resolve(self, extra_args: Mapping | None, max_verify_tokens: int) -> int | None:
        if not self.enabled:
            return None
        if extra_args is None or EXPECTED_VERIFY_TOKENS not in extra_args:
            return self.default_verify_tokens if self.default_verify_tokens is not None else max_verify_tokens
        value = extra_args[EXPECTED_VERIFY_TOKENS]
        if type(value) is not int or value < 1:
            raise verification_error("expected_verify_tokens must be a positive integer")
        if value > max_verify_tokens and self.strict_request_validation:
            raise verification_error(f"expected_verify_tokens must be <= {max_verify_tokens}")
        return min(value, max_verify_tokens)


_DISABLED_CONFIG = ScenarioVerificationConfig()


def read_scenario_verification_config(vllm_config) -> ScenarioVerificationConfig:
    raw = (getattr(vllm_config, "additional_config", None) or {}).get(SCENARIO_VERIFICATION_CONFIG, _DISABLED_CONFIG)
    return ScenarioVerificationConfig.model_validate(raw)


def scenario_verification_enabled(config) -> bool:
    return read_scenario_verification_config(config).enabled


def verification_error(message: str) -> VLLMValidationError:
    return VLLMValidationError(message, parameter=EXPECTED_VERIFY_TOKENS)
