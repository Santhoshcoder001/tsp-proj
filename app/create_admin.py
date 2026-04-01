"""Create the default admin user.

Usage:
    python -m app.create_admin
"""

import getpass
import sys

from app import config
from app.auth.jwt_auth import create_user
from app.auth.roles import Role
from app.utils.db import init_db


def main() -> None:
    init_db(str(config.DB_PATH))

    print("=== Create Admin User ===")
    username = input("Admin username: ").strip()
    if not username:
        print("Username cannot be empty.")
        sys.exit(1)

    display_name = input("Display name: ").strip() or username
    password = getpass.getpass("Password: ")
    confirm = getpass.getpass("Confirm password: ")

    if password != confirm:
        print("Passwords do not match.")
        sys.exit(1)

    if len(password) < 4:
        print("Password must be at least 4 characters.")
        sys.exit(1)

    success = create_user(
        str(config.DB_PATH),
        username,
        password,
        Role.ADMIN,
        display_name,
    )

    if success:
        print(f"Admin user '{username}' created successfully.")
    else:
        print("Failed to create admin user. Username may already exist.")
        sys.exit(1)


if __name__ == "__main__":
    main()
