"""Tests for agent.redact — secret masking in tool output."""

from arlo_runtime.agent.redact import redact_sensitive_text


# --- Known prefix patterns ---

class TestKnownPrefixes:
    def test_openai_key(self):
        text = "Using key sk-proj-abc123def456ghi789jkl012"
        result = redact_sensitive_text(text)
        assert "abc123def456" not in result
        assert "..." in result

    def test_anthropic_key(self):
        text = "ANTHROPIC_API_KEY=sk-ant-api03-reallyLongKeyValue1234567890abcdef"
        result = redact_sensitive_text(text)
        assert "reallyLongKeyValue" not in result

    def test_github_pat_classic(self):
        result = redact_sensitive_text("token: ghp_abc123def456ghi789jkl")
        assert "abc123def456" not in result

    def test_github_pat_fine_grained(self):
        result = redact_sensitive_text("github_pat_abc123def456ghi789jklmno")
        assert "abc123def456" not in result

    def test_slack_token(self):
        token = "xoxb-" + "0" * 12 + "-" + "a" * 14
        result = redact_sensitive_text(token)
        assert "a" * 14 not in result

    def test_aws_access_key(self):
        result = redact_sensitive_text("AKIAIOSFODNN7EXAMPLE")
        assert "IOSFODNN7EXAMPLE" not in result

    def test_stripe_live_key(self):
        result = redact_sensitive_text("sk_live_" + "x" * 24)
        assert "x" * 24 not in result

    def test_stripe_webhook_secret(self):
        result = redact_sensitive_text("whsec_" + "x" * 24)
        assert "x" * 24 not in result

    def test_huggingface_token(self):
        result = redact_sensitive_text("hf_abc123def456ghi789jkl")
        assert "abc123def456" not in result

    def test_sendgrid_key(self):
        result = redact_sensitive_text("SG.abc123def456ghi789jkl012mno")
        assert "abc123def456" not in result

    def test_gitlab_pat(self):
        result = redact_sensitive_text("glpat-abc123def456ghi789jkl")
        assert "abc123def456" not in result

    def test_short_token_fully_masked(self):
        result = redact_sensitive_text("key=sk-short12345")
        assert "***REDACTED***" in result


# --- ENV assignments ---

class TestEnvAssignments:
    def test_api_key_env(self):
        text = "OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012"
        result = redact_sensitive_text(text)
        assert "OPENAI_API_KEY=" in result
        assert "abc123def456" not in result

    def test_quoted_secret(self):
        text = 'MY_SECRET_TOKEN="supersecretvalue123456789"'
        result = redact_sensitive_text(text)
        assert "MY_SECRET_TOKEN=" in result
        assert "supersecretvalue" not in result

    def test_non_secret_env_unchanged(self):
        text = "HOME=/home/user"
        assert redact_sensitive_text(text) == text

    def test_path_unchanged(self):
        text = "PATH=/usr/local/bin:/usr/bin"
        assert redact_sensitive_text(text) == text


# --- JSON fields ---

class TestJsonFields:
    def test_api_key_field(self):
        text = '{"apiKey": "sk-proj-abc123def456ghi789jkl012"}'
        result = redact_sensitive_text(text)
        assert "abc123def456" not in result

    def test_access_token_field(self):
        text = '{"access_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.longtoken.here"}'
        result = redact_sensitive_text(text)
        assert "eyJhbGciOiJSUzI1NiIs" not in result

    def test_non_secret_json_unchanged(self):
        text = '{"name": "John", "model": "gpt-4"}'
        assert redact_sensitive_text(text) == text


# --- Authorization headers ---

class TestAuthHeaders:
    def test_bearer_token(self):
        text = "Authorization: Bearer sk-proj-abc123def456ghi789jkl012"
        result = redact_sensitive_text(text)
        assert "Authorization: Bearer" in result
        assert "abc123def456" not in result

    def test_case_insensitive(self):
        text = "authorization: bearer mytoken123456789012345678"
        result = redact_sensitive_text(text)
        assert "mytoken12345" not in result


# --- Private keys ---

class TestPrivateKeys:
    def test_rsa_private_key(self):
        text = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----"
        result = redact_sensitive_text(text)
        assert "MIIEpAIBAAKCAQEA" not in result
        assert "[REDACTED PRIVATE KEY]" in result

    def test_generic_private_key(self):
        text = "-----BEGIN PRIVATE KEY-----\nbase64data\n-----END PRIVATE KEY-----"
        result = redact_sensitive_text(text)
        assert "[REDACTED PRIVATE KEY]" in result


# --- Database connection strings ---

class TestDbConnStrings:
    def test_postgres_url(self):
        text = "postgres://admin:s3cretP4ss@db.example.com:5432/mydb"
        result = redact_sensitive_text(text)
        assert "s3cretP4ss" not in result
        assert "***REDACTED***" in result
        assert "admin:" in result
        assert "@db.example.com" in result

    def test_mongodb_srv(self):
        text = "mongodb+srv://user:password123@cluster.mongodb.net/db"
        result = redact_sensitive_text(text)
        assert "password123" not in result

    def test_redis_url(self):
        text = "redis://default:mysecret@redis.example.com:6379"
        result = redact_sensitive_text(text)
        assert "mysecret" not in result


# --- Passthrough (no false positives) ---

class TestPassthrough:
    def test_empty_string(self):
        assert redact_sensitive_text("") == ""

    def test_none_returns_falsy(self):
        assert not redact_sensitive_text(None)

    def test_normal_text_unchanged(self):
        text = "Hello world, this is a normal log message with no secrets."
        assert redact_sensitive_text(text) == text

    def test_code_unchanged(self):
        text = "def main():\n    print('hello')\n    return 42"
        assert redact_sensitive_text(text) == text

    def test_url_without_key_unchanged(self):
        text = "Connecting to https://api.openai.com/v1/chat/completions"
        assert redact_sensitive_text(text) == text

    def test_short_strings_unchanged(self):
        assert redact_sensitive_text("ok") == "ok"
        assert redact_sensitive_text("true") == "true"


# --- Realistic scenarios ---

class TestRealisticScenarios:
    def test_env_dump(self):
        """Simulate agent running `env` or `printenv`."""
        text = """HOME=/home/user
PATH=/usr/local/bin:/usr/bin
OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012mno345
BRAVE_SEARCH_API_KEY=BSA-reallyLongApiKeyValue12345678
SHELL=/bin/bash
USER=arlo"""
        result = redact_sensitive_text(text)
        assert "abc123def456" not in result
        assert "reallyLongApiKeyValue" not in result
        assert "HOME=/home/user" in result
        assert "SHELL=/bin/bash" in result
        assert "USER=arlo" in result

    def test_curl_response_with_token(self):
        """API response containing a token field."""
        text = '{"status": "ok", "access_token": "eyJhbGciOiJIUzI1NiJ9.payload.signature", "expires_in": 3600}'
        result = redact_sensitive_text(text)
        assert "eyJhbGciOiJIUzI1NiJ9" not in result
        assert '"status": "ok"' in result

    def test_git_config_with_token(self):
        text = "url = https://ghp_abc123def456ghi789jkl@github.com/user/repo.git"
        result = redact_sensitive_text(text)
        assert "abc123def456" not in result
