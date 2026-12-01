"""What each authenticated service may ask the gateway to do.

A bearer token names a service; the service's policy says which purposes it may charge, which
aliases it may call, whether it may use the upper price tier and whether it may register
prompts. The policies are a committed file, checked against the budget configuration and the
aliases when they are loaded. Tokens themselves are not in the file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from tars.core.yamlio import load_yaml_file
from tars.gateway.config import AliasTable
from tars.ledger.budget import BudgetConfig, purpose_matches

SERVICE_NAME = re.compile(r"^[a-z0-9-]{1,32}$")


class ServicePolicyError(Exception):
    """The service policy file is malformed or disagrees with the other configuration."""


@dataclass(frozen=True)
class ServicePolicy:
    name: str
    purposes: tuple[str, ...]
    aliases: frozenset[str]
    allow_upper_tier: bool
    may_register_prompts: bool

    def __post_init__(self) -> None:
        if not SERVICE_NAME.fullmatch(self.name):
            raise ServicePolicyError("a service name is lower-case letters, digits and hyphens")
        if not self.purposes or not all(self.purposes):
            raise ServicePolicyError(f"service {self.name!r} needs non-empty purposes")

    def permits_purpose(self, purpose: str) -> bool:
        return any(purpose_matches(key, purpose) for key in self.purposes)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _RawService(_Strict):
    purposes: Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]
    aliases: Literal["all"] | Annotated[list[str], Field(min_length=1)]
    allow_upper_tier: Annotated[bool, Field(strict=True)]
    may_register_prompts: Annotated[bool, Field(strict=True)]


class _RawPolicies(_Strict):
    version: str
    services: dict[str, _RawService]


def load_service_policies(
    path: Path, budget: BudgetConfig, aliases: AliasTable
) -> dict[str, ServicePolicy]:
    """The policies in `path`. Every purpose entry must be matched by a purpose key of the
    budget configuration (so every purpose it allows has a budget line) and every alias must
    exist; `aliases: all` means every alias configured now."""
    try:
        raw = _RawPolicies.model_validate(load_yaml_file(path))
    except (OSError, yaml.YAMLError, ValueError) as exc:  # includes pydantic's ValidationError
        raise ServicePolicyError(f"invalid service file {path.name}: {exc}") from exc
    policies: dict[str, ServicePolicy] = {}
    for name, svc in raw.services.items():
        for entry in svc.purposes:
            # every purpose the entry allows must have a budget line: the entry must be
            # matched by some budget key under the one matching rule
            if not any(purpose_matches(key, entry) for key in budget.purpose_lines):
                raise ServicePolicyError(f"service {name!r}: {entry!r} has no budget line")
        if svc.aliases == "all":
            names = frozenset(aliases.targets)
        else:
            missing = set(svc.aliases) - set(aliases.targets)
            if missing:
                raise ServicePolicyError(f"service {name!r}: unknown aliases {sorted(missing)}")
            names = frozenset(svc.aliases)
        policies[name] = ServicePolicy(
            name,
            tuple(svc.purposes),
            names,
            svc.allow_upper_tier,
            svc.may_register_prompts,
        )
    return policies


def check_tokens_have_policies(
    tokens: Mapping[str, str], policies: Mapping[str, ServicePolicy]
) -> None:
    """Refuse a token whose service has no policy."""
    missing = sorted(set(tokens) - set(policies))
    if missing:
        raise ServicePolicyError(f"services without a policy: {missing}")
