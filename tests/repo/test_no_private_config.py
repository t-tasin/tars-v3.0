from tests.repo import GITIGNORE_LINES, grep_tracked


def test_no_email_address_in_repository():  # COST-14
    assert (
        grep_tracked(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            allow={"noreply@anthropic.com"},
            allow_domains={"example.com", "example.org", "example.invalid"},
        )
        == []
    )


def test_no_numeric_telegram_identity_in_config():  # CTRL-09
    assert grep_tracked(r"telegram:\d{5,}") == []


def test_gitignore_covers_env_and_key_files():  # SEC-05
    for pattern in [".env", ".env.*", "*.pem", "*.key", "secrets/", "*.age"]:
        assert pattern in GITIGNORE_LINES
