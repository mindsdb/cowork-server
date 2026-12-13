"""The identity and billing credential for desktop Claude Code tabs."""

from cowork import app_secret, capability_tokens
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required


def is_desktop_sidecar() -> bool:
    return (
        app_secret.held_handoff() is not None
        and not tenant_scope_required()
        and get_app_settings().deployment_kind != "self-hosted"
    )


class ClaudeAccess:
    def __init__(self) -> None:
        self.identity: tuple[str, str] | None = None
        self.generation = 0

    def handoff(self, *, account_id: str | None, active_org: str | None, key_changed: bool) -> None:
        # A turn-key refresh for the same sign-in keeps the running tabs.
        identity = None
        if account_id and active_org and runtime_credential.get_minds_credential():
            identity = (account_id, active_org)
        if identity != self.identity or (identity is not None and key_changed):
            self.generation += 1
            self.identity = identity

    def credential(self) -> str | None:
        identity = self.identity
        if identity is None:
            return None
        held = runtime_credential.get_minds_credential()
        if held and held.startswith("mdb_"):
            value = held
        else:
            value = runtime_credential.get_pinned_inference_credential(identity[1])
        if value and value.isascii() and value.isprintable() and " " not in value:
            return value
        return None

    def tab(self, task_id: str) -> capability_tokens.AnthropicTab | None:
        generation = self.generation
        if is_desktop_sidecar() and self.credential():
            return capability_tokens.AnthropicTab(task_id, generation)
        return None


desktop_access = ClaudeAccess()
