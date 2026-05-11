"""Tests for secret redaction."""

from arlo_runtime.execution.redaction import redact_sensitive_text


def test_redacts_aws_key():
    text = "access_key=AKIAIOSFODNN7EXAMPLE"
    result = redact_sensitive_text(text)
    assert "AKIAIOSFODNN7EXAMPLE" not in result
    assert "[REDACTED:AWS_KEY]" in result


def test_redacts_stripe_key():
    text = "token=sk_live_abcdefghijklmnopqrst"
    result = redact_sensitive_text(text)
    assert "sk_live_" not in result
    assert "[REDACTED:STRIPE_KEY]" in result


def test_redacts_github_token():
    text = "GITHUB_TOKEN=ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"
    result = redact_sensitive_text(text)
    assert "ghp_" not in result
    assert "[REDACTED:GITHUB_TOKEN]" in result


def test_redacts_private_key():
    text = "-----BEGIN RSA PRIVATE KEY-----\nMIIBog...\n-----END RSA PRIVATE KEY-----"
    result = redact_sensitive_text(text)
    assert "MIIBog" not in result
    assert "[REDACTED:PRIVATE_KEY]" in result


def test_redacts_generic_api_key():
    text = "key=sk-abc123def456ghi789jkl012mno"
    result = redact_sensitive_text(text)
    assert "sk-abc" not in result
    assert "[REDACTED:API_KEY]" in result


def test_preserves_normal_text():
    text = "This is normal output with no secrets"
    assert redact_sensitive_text(text) == text


def test_multiple_redactions():
    text = "aws=AKIAIOSFODNN7EXAMPLE stripe=sk_live_abcdefghijklmnopqrst"
    result = redact_sensitive_text(text)
    assert "AKIA" not in result
    assert "sk_live_" not in result
