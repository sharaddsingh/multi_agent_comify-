"""Roles on top of the existing dashboard password. The AI cannot approve its own actions."""
from __future__ import annotations

import hashlib
import os

ROLES = {
    "founder": {"approve", "delete", "edit", "view", "send"},
    "approver": {"approve", "view", "send"},
    "editor": {"edit", "view"},
    "viewer": {"view"},
}


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def current_role(username: str = "") -> str:
    configured = os.getenv("COPILOT_ROLE", "").strip().lower()
    if configured in ROLES:
        return configured
    name = (username or "founder").strip().lower()
    if name in ROLES:
        return name
    return "founder"


def allow(role: str, permission: str) -> bool:
    return permission in ROLES.get(role, set())


def require(role: str, permission: str) -> None:
    if not allow(role, permission):
        raise PermissionError(f"Role {role} cannot {permission}.")
