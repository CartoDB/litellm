import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

import sync_watchdog as watchdog  # noqa: E402

WORKFLOW: Final = Path(__file__).parents[1] / "workflows" / "carto-upstream-sync-main.yml"
JOBS: Final = yaml.safe_load(WORKFLOW.read_text())["jobs"]
JOB: Final = JOBS["notify-slack"]
STEP: Final = next(step for step in JOB["steps"] if step.get("id") == "slack")
CHANNELS: Final = tuple(JOB["env"]["SLACK_CHANNELS"].split())

FAKE_CURL: Final = """#!/usr/bin/env bash
for arg in "$@"; do
  if [[ "$arg" == @* ]]; then cp "${arg#@}" "$PAYLOAD_COPY"; fi
done
echo '{"ok": true, "ts": "1.2"}'
"""
FAKE_GH: Final = "#!/usr/bin/env bash\nexit 0\n"


def install_fakes(tmp_path: Path, **tools: str) -> None:
    for tool, body in tools.items():
        path = tmp_path / tool
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)


def run_step(tmp_path: Path, mergeable: str, **extra_env: str) -> subprocess.CompletedProcess[str]:
    script: Final = (
        STEP["run"]
        .replace("${{ github.repository }}", "CartoDB/litellm")
        .replace("${{ github.run_id }}", "1")
        .replace("${{ secrets.SLACK_KEY }}", "xoxb-test")
    )
    env: Final = {
        **os.environ,
        **JOB["env"],
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "PAYLOAD_COPY": str(tmp_path / "payload.json"),
        "HAS_NEW_RELEASE": "true",
        "NEW_VERSION": "v1.111.1",
        "CURRENT_VERSION": "1.110.1",
        "CURRENT_VERSION_TAG": "v1.110.1",
        "NEEDS_SYNC": "true",
        "COMMITS_BEHIND": "10",
        "PR_EXISTS": "false",
        "EXISTING_PR_URL": "",
        "EXISTING_PR_VERSION": "",
        "NEW_PR_URL": "https://github.com/CartoDB/litellm/pull/158",
        "NEW_PR_NUMBER": "158",
        "NEW_PR_MERGEABLE": mergeable,
        **{
            name: "success"
            for name in ("RESULT_CHECK_RELEASE", "RESULT_SYNC_MAIN", "RESULT_CHECK_CARTO", "RESULT_CREATE_PR")
        },
        **extra_env,
    }
    return subprocess.run(["bash", "-c", script], env=env, check=False, capture_output=True, text=True)


def step_two_payload(tmp_path: Path, mergeable: str) -> str:
    install_fakes(tmp_path, curl=FAKE_CURL, gh=FAKE_GH)
    assert run_step(tmp_path, mergeable).returncode == 0
    return (tmp_path / "payload.json").read_text()


def test_new_conflicting_pr_does_not_claim_tests_are_running(tmp_path: Path) -> None:
    payload: Final = step_two_payload(tmp_path, "CONFLICTING")
    assert "Tests running" not in payload
    assert "conflict resolver" in payload


@pytest.mark.parametrize("mergeable", ["MERGEABLE", "UNKNOWN"])
def test_new_pr_without_known_conflicts_says_tests_are_running(tmp_path: Path, mergeable: str) -> None:
    assert "Tests running" in step_two_payload(tmp_path, mergeable)


FAKE_CHANNEL_CURL: Final = """#!/usr/bin/env bash
for arg in "$@"; do
  if [[ "$arg" == @* ]]; then channel=$(jq -r .channel "${arg#@}"); fi
done
echo "$channel" >> "$CURL_LOG"
if [[ "$channel" == "$DOWN" ]]; then echo '{"ok": false, "error": "not_in_channel"}'; exit 0; fi
ts="TS_$channel"
echo "{\\"ok\\": true, \\"ts\\": \\"${!ts}\\"}"
"""
FAKE_COMMENT_GH: Final = '#!/usr/bin/env bash\nprintf \'%s\\n\' "${@: -1}" >> "$COMMENT_LOG"\n'
THREADS: Final = {channel: f"{index + 1}.5" for index, channel in enumerate(CHANNELS)}


def post_to_channels(tmp_path: Path, down: str = "") -> tuple[int, list[str], str]:
    install_fakes(tmp_path, curl=FAKE_CHANNEL_CURL, gh=FAKE_COMMENT_GH, sleep="#!/usr/bin/env bash\n")
    result: Final = run_step(
        tmp_path,
        "MERGEABLE",
        CURL_LOG=str(tmp_path / "curl.log"),
        COMMENT_LOG=str(tmp_path / "comments.log"),
        DOWN=down,
        **{f"TS_{channel}": ts for channel, ts in THREADS.items()},
    )
    comments: Final = tmp_path / "comments.log"
    comment: Final = comments.read_text() if comments.exists() else ""
    return result.returncode, (tmp_path / "curl.log").read_text().split(), comment


def test_every_channel_gets_the_post_and_a_thread_marker_the_watchdog_reads(tmp_path: Path) -> None:
    returncode, posts, comment = post_to_channels(tmp_path)
    assert returncode == 0
    assert posts == list(CHANNELS)
    assert {channel: watchdog.thread_ts([comment], CHANNELS, channel) for channel in CHANNELS} == THREADS


@pytest.mark.parametrize("down", CHANNELS)
def test_a_failing_channel_does_not_stop_the_others_and_fails_the_step(tmp_path: Path, down: str) -> None:
    returncode, posts, comment = post_to_channels(tmp_path, down)
    assert returncode != 0
    assert posts.count(down) == 3
    assert {channel: watchdog.thread_ts([comment], CHANNELS, channel) for channel in CHANNELS} == {
        channel: None if channel == down else ts for channel, ts in THREADS.items()
    }


FAKE_PR_GH: Final = """#!/usr/bin/env bash
case "$1 $2" in
  "pr view") printf '%s\\n' "$FAKE_MERGEABLE" ;;
  "workflow run") ;;
  *) exit 9 ;;
esac
"""


def test_the_pr_step_hands_its_mergeable_status_to_the_slack_step(tmp_path: Path) -> None:
    install_fakes(tmp_path, gh=FAKE_PR_GH, sleep="#!/usr/bin/env bash\n")
    create_pr: Final = JOBS["create-sync-pr"]
    step: Final = next(step for step in create_pr["steps"] if step.get("id") == "conflicts")
    script: Final = (
        step["run"]
        .replace("${{ steps.create-pr.outputs.pr-url }}", "https://github.com/CartoDB/litellm/pull/158")
        .replace("${{ github.repository }}", "CartoDB/litellm")
    )
    env: Final = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "FAKE_MERGEABLE": "CONFLICTING",
    }
    subprocess.run(["bash", "-c", script], env=env, check=True, capture_output=True)
    assert "mergeable=CONFLICTING" in (tmp_path / "out").read_text().splitlines()
    assert create_pr["outputs"]["mergeable"] == "${{ steps.conflicts.outputs.mergeable }}"
    assert STEP["env"]["NEW_PR_MERGEABLE"] == "${{ needs.create-sync-pr.outputs.mergeable }}"
