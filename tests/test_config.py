"""Settings: placeholders, wrong values, and nothing secret in messages. No test reads the real .env."""

import subprocess
from pathlib import Path

import pytest

from src.config import REPO, Settings

SECRET = "s3cret-for-this-test"


def test_defaults_without_any_setting():
    s = Settings.load(env={}, env_file=None)
    assert s == Settings() and s.database_url is None and not s.frontier_enabled


def test_the_example_file_counts_as_not_filled_in():
    s = Settings.load(env={}, env_file=REPO / ".env.example")
    assert (s.database_url, s.redis_url, s.anthropic_api_key, s.frontier_enabled) == (None, None, None, False)
    for name in ("database_url", "redis_url"):
        with pytest.raises(SystemExit, match=f"{name.upper()} is not set"):
            s.need(name)


def test_environment_wins_over_the_file(tmp_path: Path):
    file = tmp_path / ".env"
    file.write_text("REDIS_URL=redis://file/0\nVLM_MODEL=from-file\nLEASE_S=12.5\nMAX_ATTEMPTS=7\n")
    s = Settings.load(env={"REDIS_URL": "redis://env/0"}, env_file=file)
    assert (s.need("redis_url"), s.vlm_model, s.lease_s, s.max_attempts) == ("redis://env/0", "from-file", 12.5, 7)


def test_a_password_with_a_dollar_sign_is_left_alone(tmp_path: Path):
    (tmp_path / ".env").write_text("DATABASE_URL='postgresql://u:a${HOME}b@h/d'\n")
    assert Settings.load(env={}, env_file=tmp_path / ".env").database_url == "postgresql://u:a${HOME}b@h/d"


@pytest.mark.parametrize("text, value", [("true", True), ("YES", True), ("1", True), ("off", False), ("False", False), ("", False)])
def test_switches(text, value):
    assert Settings.load(env={"FRONTIER_ENABLED": text}, env_file=None).frontier_enabled is value


@pytest.mark.parametrize("name", ["FRONTIER_ENABLED", "LEASE_S", "MAX_ATTEMPTS", "VLM_MIN_CONF"])
def test_wrong_value_names_the_variable_but_not_the_value(name):
    with pytest.raises(SystemExit) as e:
        Settings.load(env={name: SECRET}, env_file=None)
    assert name in str(e.value) and SECRET not in str(e.value)


@pytest.mark.parametrize("env", [
    {"VLM_MIN_CONF": "1.5"}, {"VLM_MIN_CONF": "nan"}, {"FRONTIER_MIN_CONF": "-0.1"}, {"LEASE_S": "0"}, {"LEASE_S": "inf"},
    {"MAX_ATTEMPTS": "0"}, {"VLM_TIMEOUT_S": "nan"},
])  # fmt: skip
def test_values_that_make_no_sense(env):
    with pytest.raises(SystemExit, match=next(iter(env))):
        Settings.load(env=env, env_file=None)


def test_printed_settings_show_no_secret():
    env = {"DATABASE_URL": f"postgresql://u:{SECRET}@h/d", "REDIS_URL": f"redis://:{SECRET}@h/0", "ANTHROPIC_API_KEY": SECRET,
           "VLM_URL": f"http://u:{SECRET}@h"}  # fmt: skip
    s = Settings.load(env=env, env_file=None)
    assert SECRET not in repr(s) and SECRET not in str(s) and s.anthropic_api_key == SECRET


def test_git_ignores_env_but_not_the_example():
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    ignored = lambda name: subprocess.run(["git", "check-ignore", "-q", name], cwd=REPO).returncode == 0
    assert ignored(".env") and ignored(".env.local") and not ignored(".env.example")
