"""SecretProvider abstraction supporting local env and optional Azure Key Vault."""

from __future__ import annotations

import os
from typing import Protocol

from app.security.exceptions import SecretNotFoundError


class SecretProvider(Protocol):
    """Minimal interface for resolving signing keys, DB passwords, and API secrets."""

    def get_secret(self, name: str) -> str: ...


class EnvSecretProvider:
    """Local development secret provider reading from environment variables only."""

    def __init__(self, *, prefix: str = "") -> None:
        self._prefix = prefix

    def get_secret(self, name: str) -> str:
        env_key = f"{self._prefix}{name}"
        val = os.environ.get(env_key)
        if not val or not val.strip():
            raise SecretNotFoundError(f"Required secret '{env_key}' is not configured.")
        return val.strip()


class AzureKeyVaultSecretProvider:
    """Optional Azure Key Vault provider using DefaultAzureCredential (managed identity friendly).

    Lazily imports Azure SDK packages so local zero-cost setups need no cloud dependencies.
    NOTE: Requires live Azure Key Vault provisioning & credentials; NOT exercised locally.
    """

    def __init__(self, vault_url: str) -> None:
        if not vault_url or not vault_url.strip().startswith("https://"):
            raise ValueError("Azure Key Vault URL must be a valid https:// URI.")
        self._vault_url = vault_url.strip()
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from azure.identity import DefaultAzureCredential
                from azure.keyvault.secrets import SecretClient
            except ImportError as error:
                raise SecretNotFoundError(
                    "Optional Azure Key Vault dependencies not installed "
                    "(pip install azure-identity azure-keyvault-secrets)."
                ) from error
            self._client = SecretClient(
                vault_url=self._vault_url,
                credential=DefaultAzureCredential(),
            )
        return self._client

    def get_secret(self, name: str) -> str:
        client = self._get_client()
        secret = client.get_secret(name)
        if not secret or not getattr(secret, "value", None):
            raise SecretNotFoundError(f"Secret '{name}' not found in Key Vault.")
        return str(secret.value)

