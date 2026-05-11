"""Tests for constraint validation."""

import pytest

from arlo_runtime.execution.constraints import validate_execution_constraints
from arlo_runtime.types import JobConstraints


def _default_constraints(**overrides) -> JobConstraints:
    defaults = {
        "maxDurationSeconds": 900,
        "allowNetwork": True,
        "allowFileWrite": True,
        "allowBrowserNavigation": True,
        "sandboxed": True,
    }
    defaults.update(overrides)
    return JobConstraints(**defaults)


class TestDangerousPatterns:
    def test_blocks_rm_rf_root(self):
        v = validate_execution_constraints("rm -rf /", _default_constraints())
        assert v is not None
        assert v.code == "DANGEROUS_COMMAND"

    def test_blocks_rm_rf_root_star(self):
        v = validate_execution_constraints("rm -rf /*", _default_constraints())
        assert v is not None
        assert v.code == "DANGEROUS_COMMAND"

    def test_blocks_fork_bomb(self):
        v = validate_execution_constraints(
            ":(){ :|: & }; :", _default_constraints()
        )
        assert v is not None
        assert v.code == "DANGEROUS_COMMAND"

    def test_blocks_mkfs(self):
        v = validate_execution_constraints(
            "mkfs.ext4 /dev/sda1", _default_constraints()
        )
        assert v is not None
        assert v.code == "DANGEROUS_COMMAND"

    def test_blocks_shutdown(self):
        v = validate_execution_constraints("shutdown -h now", _default_constraints())
        assert v is not None
        assert v.code == "DANGEROUS_COMMAND"

    def test_blocks_reboot(self):
        v = validate_execution_constraints("reboot", _default_constraints())
        assert v is not None
        assert v.code == "DANGEROUS_COMMAND"

    def test_allows_safe_commands(self):
        v = validate_execution_constraints("ls -la", _default_constraints())
        assert v is None

    def test_allows_echo(self):
        v = validate_execution_constraints('echo "hello"', _default_constraints())
        assert v is None


class TestNetworkConstraints:
    def test_blocks_curl_when_disabled(self):
        c = _default_constraints(allowNetwork=False)
        v = validate_execution_constraints("curl https://example.com", c)
        assert v is not None
        assert v.code == "NETWORK_DISABLED"

    def test_allows_curl_when_enabled(self):
        c = _default_constraints(allowNetwork=True)
        v = validate_execution_constraints("curl https://example.com", c)
        assert v is None

    def test_blocks_wget_when_disabled(self):
        c = _default_constraints(allowNetwork=False)
        v = validate_execution_constraints("wget http://evil.com", c)
        assert v is not None
        assert v.code == "NETWORK_DISABLED"


class TestFileWriteConstraints:
    def test_blocks_touch_when_disabled(self):
        c = _default_constraints(allowFileWrite=False)
        v = validate_execution_constraints("touch /tmp/test", c)
        assert v is not None
        assert v.code == "FILE_WRITE_DISABLED"

    def test_blocks_rm_when_disabled(self):
        c = _default_constraints(allowFileWrite=False)
        v = validate_execution_constraints("rm /tmp/test", c)
        assert v is not None
        assert v.code == "FILE_WRITE_DISABLED"

    def test_allows_cat_when_disabled(self):
        c = _default_constraints(allowFileWrite=False)
        v = validate_execution_constraints("cat /tmp/test", c)
        assert v is None


class TestSandboxConstraints:
    def test_blocks_sudo_when_sandboxed(self):
        c = _default_constraints(sandboxed=True)
        v = validate_execution_constraints("sudo apt install vim", c)
        assert v is not None
        assert v.code == "SANDBOX_REQUIRED"

    def test_allows_sudo_when_not_sandboxed(self):
        c = _default_constraints(sandboxed=False)
        v = validate_execution_constraints("sudo apt install vim", c)
        assert v is None


class TestToolLists:
    def test_denylisted_tool(self):
        c = _default_constraints(toolDenylist=["bash.exec"])
        v = validate_execution_constraints("ls", c)
        assert v is not None
        assert v.code == "TOOL_DENIED"

    def test_not_in_allowlist(self):
        c = _default_constraints(toolAllowlist=["file.read"])
        v = validate_execution_constraints("ls", c)
        assert v is not None
        assert v.code == "TOOL_NOT_ALLOWLISTED"

    def test_in_allowlist(self):
        c = _default_constraints(toolAllowlist=["bash.exec"])
        v = validate_execution_constraints("ls", c)
        assert v is None
