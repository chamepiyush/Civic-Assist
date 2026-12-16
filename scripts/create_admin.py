"""Create an administrator account in the local CivicAssist database."""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.auth import AuthError, AuthStore  # noqa: E402
from app.config import DB_PATH  # noqa: E402


def main() -> int:
    print("Create a CivicAssist administrator account")
    full_name = input("Full name: ").strip()
    email = input("Email: ").strip()
    contact = input("Phone or contact (optional): ").strip()
    password = getpass.getpass("Password (12+ characters): ")
    confirmation = getpass.getpass("Confirm password: ")
    if password != confirmation:
        print("Passwords do not match.", file=sys.stderr)
        return 1

    try:
        account = AuthStore(DB_PATH).create_admin(
            full_name=full_name,
            email=email,
            contact=contact,
            password=password,
        )
    except AuthError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Administrator account created for {account['email']}.")
    print("Sign in at the CivicAssist site using this email and password.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
