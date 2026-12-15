from __future__ import annotations

from uuid import UUID

import re2
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from cowork.channels.registry import PluginRegistry, get_registry
from cowork.db.scoped import ScopedSession, unsafe_unscoped_session
from cowork.models.channel import ChannelBinding, ChannelSession
from cowork.models.conversation import Conversation
from cowork.services.project_access import visible_project_or_none
from cowork.schemas.channels import (
    BindingCreateRequest,
    BindingResponse,
    BindingUpdateRequest,
)

_DEFAULT_THREAD_KEY = "__default__"

# re2 logs pattern-compile errors to the process's raw stderr by default
# (before absl::InitializeLog() — bypasses Python logging entirely), which
# would misrepresent ordinary user input mistakes (a typo'd trigger_pattern)
# as server errors in production logs.
_QUIET_REGEX_OPTIONS = re2.Options()
_QUIET_REGEX_OPTIONS.log_errors = False


class BindingNotFoundError(Exception):
    """Binding id does not exist (→ 404)."""


class BindingForbiddenError(Exception):
    """Caller can see the binding but may not change it (→ 403)."""


class BindingConflictError(Exception):
    """A binding for the same channel/group/thread already exists (→ 409)."""


class ChannelBindingService:
    def __init__(self, session: ScopedSession, registry: PluginRegistry | None = None) -> None:
        self.session = session
        self.registry = registry if registry is not None else get_registry()

    def list(self, channel_type: str | None = None, *, org_admin: bool = False) -> list[BindingResponse]:
        stmt = self.session.select(ChannelBinding)
        if channel_type:
            stmt = stmt.where(ChannelBinding.channel_type == channel_type)
        rows = self.session.exec(stmt).all()
        return [self._dto(row, org_admin=org_admin) for row in rows if self._binding_readable(row)]

    def create(self, req: BindingCreateRequest, *, org_admin: bool = False) -> BindingResponse:
        self._validate_channel(req.channel_type)
        self._validate_trigger(req.trigger_rule.value, req.trigger_pattern)
        self._validate_links(req.anton_project_id, req.anton_conversation_id)

        thread_key = req.external_thread_id or _DEFAULT_THREAD_KEY
        if self._find(req.channel_type, req.external_group_id, thread_key) is not None:
            raise BindingConflictError(
                f"binding already exists for {req.channel_type}/{req.external_group_id}"
                + (f" thread {req.external_thread_id}" if req.external_thread_id else "")
            )

        binding = ChannelBinding(
            channel_type=req.channel_type,
            external_group_id=req.external_group_id,
            external_thread_id=req.external_thread_id,
            external_thread_key=thread_key,
            display_name=req.display_name,
            trigger_rule=req.trigger_rule.value,
            trigger_pattern=req.trigger_pattern,
            instructions=req.instructions,
            anton_project_id=req.anton_project_id,
            anton_conversation_id=req.anton_conversation_id,
        )
        self.session.add(binding)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise BindingConflictError("binding already exists") from exc
        self.session.refresh(binding)
        return self._dto(binding, org_admin=org_admin)

    def update(self, binding_id: UUID, req: BindingUpdateRequest, *, org_admin: bool = False) -> BindingResponse:
        binding = self.session.get(ChannelBinding, binding_id)
        if binding is None or not self._binding_readable(binding):
            raise BindingNotFoundError(str(binding_id))
        self._require_writable(binding, org_admin=org_admin)

        provided = req.model_fields_set
        eff_rule = (
            req.trigger_rule.value
            if "trigger_rule" in provided and req.trigger_rule is not None
            else binding.trigger_rule
        )
        eff_pattern = req.trigger_pattern if "trigger_pattern" in provided else binding.trigger_pattern
        self._validate_trigger(eff_rule, eff_pattern)
        project_changed = "anton_project_id" in provided and req.anton_project_id != binding.anton_project_id
        eff_conversation = (
            req.anton_conversation_id if "anton_conversation_id" in provided else binding.anton_conversation_id
        )
        # Only a new project is checked: org admins get no extra project
        # visibility, and a route a member made into their own private project
        # must stay editable by an admin.
        self._validate_links(
            req.anton_project_id if project_changed else None,
            eff_conversation,
            pinning="anton_conversation_id" in provided,
        )

        if "display_name" in provided:
            binding.display_name = req.display_name
        if "trigger_rule" in provided and req.trigger_rule is not None:
            binding.trigger_rule = req.trigger_rule.value
        if "trigger_pattern" in provided:
            binding.trigger_pattern = req.trigger_pattern
        if "instructions" in provided:
            binding.instructions = req.instructions
        if "anton_project_id" in provided:
            # Detach the pinned conversation on project change, else the runtime keeps serving the old project's conversation.
            binding.anton_project_id = req.anton_project_id
            if project_changed and "anton_conversation_id" not in provided:
                binding.anton_conversation_id = None
                self._drop_sessions(binding.id)
        if "anton_conversation_id" in provided:
            binding.anton_conversation_id = req.anton_conversation_id

        self.session.add(binding)
        self.session.commit()
        self.session.refresh(binding)
        return self._dto(binding, org_admin=org_admin)

    def detach_conversation(self, binding: ChannelBinding) -> None:
        """Unpin the binding's conversation so the next inbound message starts a fresh one."""
        binding.anton_conversation_id = None
        self.session.add(binding)
        self._drop_sessions(binding.id)
        self.session.commit()

    def reset_conversations(self, channel_type: str | None = None) -> int:
        """Detach bindings from their current conversation so the next inbound
        message starts a fresh one — used when the channel agent changes, so
        existing chats pick up the new agent instead of staying pinned to the
        old one. Past conversations are preserved (just no longer the active
        thread). Returns how many bindings had an active conversation.
        """
        stmt = self.session.select(ChannelBinding)
        if channel_type:
            stmt = stmt.where(ChannelBinding.channel_type == channel_type)
        reset = 0
        for binding in self.session.exec(stmt).all():
            if binding.anton_conversation_id is None:
                continue
            binding.anton_conversation_id = None
            self.session.add(binding)
            # Drop the session rows too so a fresh one is recorded against the
            # new conversation on the next message.
            self._drop_sessions(binding.id)
            reset += 1
        if reset:
            self.session.commit()
        return reset

    def release_conversation(self, conversation_id: UUID) -> None:
        """Unpin every binding pinned to a conversation that is being deleted.

        Same outcome as `detach_conversation`, reached from the other side: here
        the conversation is the thing going away, so the binding is looked up by
        what it points at. The binding survives, so a Telegram or Slack group
        stays bound to its project, and the next inbound message starts a fresh
        conversation (`ChannelRuntime._ensure_conversation` already handles an
        empty pointer). The session rows go with the pointer, matching
        `detach_conversation` and `reset_conversations` (`update`'s explicit
        repoint is the one path that keeps them): `anton_session_id` would
        otherwise keep naming a conversation that no longer exists.

        Staged into the caller's transaction, unlike `detach_conversation`,
        which commits. The conversation delete commits once so a crash cannot
        leave a conversation whose contents are gone, and committing here would
        flush that half-finished work.

        Keyed on the conversation id alone, and run on the raw session, for the
        same reason `ScheduleService.release_conversation` is: the scoped select
        adds an org filter for `ChannelBinding`, and a row it hides is a row
        left pointing at a deleted conversation, which is the foreign-key
        violation this exists to stop.
        """
        raw = unsafe_unscoped_session(self.session)
        pinned = raw.execute(
            sa.select(ChannelBinding.id).where(
                ChannelBinding.anton_conversation_id == conversation_id
            )
        ).scalars().all()
        if not pinned:
            return
        raw.execute(sa.delete(ChannelSession).where(ChannelSession.binding_id.in_(pinned)))
        raw.execute(
            sa.update(ChannelBinding)
            .where(ChannelBinding.id.in_(pinned))
            .values(anton_conversation_id=None)
        )

    def delete(self, binding_id: UUID, *, org_admin: bool = False) -> bool:
        """False when the binding doesn't exist or isn't visible to the caller;
        raises BindingForbiddenError when it is visible but not theirs to remove."""
        binding = self.session.get(ChannelBinding, binding_id)
        if binding is None or not self._binding_readable(binding):
            return False
        self._require_writable(binding, org_admin=org_admin)

        self._drop_sessions(binding_id)
        # No relationship() orders these, so one flush would delete the binding
        # before its sessions and trip their foreign key.
        self.session.flush()
        self.session.delete(binding)
        self.session.commit()
        return True

    def _drop_sessions(self, binding_id: UUID) -> None:
        # ChannelSession is a child (no org_id): anchored by the caller's binding.
        for sess in self.session.exec(
            self.session.select(ChannelSession).where(ChannelSession.binding_id == binding_id)
        ).all():
            self.session.delete(sess)

    def _find(self, channel_type: str, group_id: str, thread_key: str) -> ChannelBinding | None:
        return self.session.exec(
            self.session.select(ChannelBinding).where(
                ChannelBinding.channel_type == channel_type,
                ChannelBinding.external_group_id == group_id,
                ChannelBinding.external_thread_key == thread_key,
            )
        ).first()

    def _validate_channel(self, channel_type: str) -> None:
        if self.registry.get(channel_type) is None:
            raise ValueError(f"unknown channel_type: {channel_type}")

    @staticmethod
    def _validate_trigger(rule: str, pattern: str | None) -> None:
        if rule == "regex":
            if not pattern:
                raise ValueError("trigger_pattern is required when trigger_rule is 'regex'")
            try:
                re2.compile(pattern, options=_QUIET_REGEX_OPTIONS)
            except re2.error as exc:
                raise ValueError(f"invalid trigger_pattern regex: {exc}")

    def _validate_links(
        self, project_id: UUID | None, conversation_id: UUID | None, *, pinning: bool = True
    ) -> None:
        """Refuse links the caller may not make. `pinning` is False when the
        conversation is the binding's existing one, not newly asked for."""
        # Scoped get: another org's project/conversation reads as nonexistent.
        if project_id is not None and visible_project_or_none(self.session, project_id) is None:
            raise ValueError(f"project not found: {project_id}")
        # In org mode a route is never pinned to a conversation: the runtime
        # keeps each route's conversation itself, so nobody can steer a DM into
        # a conversation they or an admin can read.
        if pinning and conversation_id is not None and self.session.scope.org_mode:
            raise ValueError("a route cannot be pinned to a conversation in org mode")
        if conversation_id is not None:
            conversation = self.session.get(Conversation, conversation_id)
            if conversation is None or not self._conversation_readable(conversation):
                raise ValueError(f"conversation not found: {conversation_id}")

    def _conversation_readable(self, conversation: Conversation) -> bool:
        # Same-org membership isn't enough for a private conversation: only its
        # own creator may bind a channel to it or see that binding.
        scope = self.session.scope
        if not scope.org_mode or conversation.created_by is None:
            return True
        return conversation.created_by == scope.user_id

    def _binding_readable(self, binding: ChannelBinding) -> bool:
        # A binding pinned to a conversation is only as visible as that
        # conversation; one that isn't pinned to anything is org-wide.
        if binding.anton_conversation_id is None:
            return True
        conversation = self.session.get(Conversation, binding.anton_conversation_id)
        return conversation is None or self._conversation_readable(conversation)

    def _require_writable(self, binding: ChannelBinding, *, org_admin: bool) -> None:
        if not self._writable(binding, org_admin=org_admin):
            raise BindingForbiddenError("only the binding's creator or an org admin can change it")

    def _writable(self, binding: ChannelBinding, *, org_admin: bool) -> bool:
        # Every org member can see a binding that is unpinned or pinned to an
        # ownerless conversation (the runtime pins one on the first message),
        # but only its creator or an org admin may change it. Rows with no
        # recorded creator (made by the runtime, or before creators were
        # stamped) are admin-only. A binding pinned to an owned conversation is
        # already limited to that conversation's owner by _binding_readable.
        scope = self.session.scope
        if not scope.org_mode or org_admin:
            return True
        if binding.anton_conversation_id is not None:
            conversation = self.session.get(Conversation, binding.anton_conversation_id)
            if conversation is not None and conversation.created_by is not None:
                return True
        return binding.created_by is not None and binding.created_by == scope.user_id

    def _dto(self, binding: ChannelBinding, *, org_admin: bool) -> BindingResponse:
        dto = BindingResponse.model_validate(binding, from_attributes=True)
        dto.can_edit = self._writable(binding, org_admin=org_admin)
        return dto
