"""Role-based access control (RBAC) definitions."""

from enum import Enum
from typing import Optional


class Role(str, Enum):
    """System roles with hierarchical permissions."""
    ADMIN = "admin"          # Full access: manage users, view all data, configure system
    FACULTY = "faculty"      # View attendance, run reports, manage own classes
    STUDENT = "student"      # View own attendance only

    @property
    def level(self) -> int:
        levels = {"admin": 3, "faculty": 2, "student": 1}
        return levels[self.value]


# Permission definitions: maps action → minimum required role level
PERMISSIONS = {
    # Enrollment
    "enroll_student": Role.ADMIN,
    "delete_student": Role.ADMIN,
    # Checkpoint screens
    "run_checkpoint": Role.FACULTY,
    # Attendance
    "view_own_attendance": Role.STUDENT,
    "view_all_attendance": Role.FACULTY,
    "export_attendance": Role.FACULTY,
    # Analytics
    "view_analytics": Role.FACULTY,
    "run_anomaly_detection": Role.FACULTY,
    # User management
    "manage_users": Role.ADMIN,
    "assign_roles": Role.ADMIN,
    # System
    "view_system_config": Role.ADMIN,
    "modify_system_config": Role.ADMIN,
}


def check_permission(user_role: Role, action: str) -> bool:
    """Check if a role has permission for an action.

    Args:
        user_role: The role of the current user.
        action: The action to check (key in PERMISSIONS).

    Returns:
        True if permitted, False otherwise.
    """
    required_role = PERMISSIONS.get(action)
    if required_role is None:
        return False
    return user_role.level >= required_role.level


def require_role(minimum_role: Role):
    """Decorator factory to enforce minimum role on Streamlit/API handlers.

    Usage:
        @require_role(Role.FACULTY)
        def view_reports(user):
            ...
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # Expect 'current_user' dict in kwargs or first arg
            user = kwargs.get("current_user") or (args[0] if args else None)
            if user is None:
                raise PermissionError("Authentication required")
            user_role = Role(user.get("role", "student"))
            if user_role.level < minimum_role.level:
                raise PermissionError(
                    f"Requires {minimum_role.value} role, you have {user_role.value}"
                )
            return func(*args, **kwargs)
        wrapper.__name__ = func.__name__
        return wrapper
    return decorator
