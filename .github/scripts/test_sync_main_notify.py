import os
import stat
import subprocess
from pathlib import Path
from typing import Final

import pytest
import yaml

WORKFLOW: Final = Path(__file__).parents[1] / "workflows" / "carto-upstream-sync-main.yml"
JOBS: Final = yaml.safe_load(WORKFLOW.read_text())["jobs"]
JOB: Final = JOBS["notify-slack"]
STEP: Final = next(step for step in JOB["steps"] if step.get("id") == "slack")

FAKE_CURL: Final = """#!/usr/bin/env bash
for arg in "$@"; do
  if [[ "$arg" == @* ]]; then cp "${arg#@}" "$PAYLOAD_COPY"; fi
done
echo '{"ok": true, "ts": "1.2"}'
"""
FAKE_GH: Final = "#!/usr/bin/env bash\nexit 0\n"


def step_two_payload(tmp_path: Path, mergeable: str) -> str:
    for tool, body in (("curl", FAKE_CURL), ("gh", FAKE_GH)):
        path = tmp_path / tool
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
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
    }
    subprocess.run(["bash", "-c", script], env=env, check=True, capture_output=True)
    return (tmp_path / "payload.json").read_text()


def test_new_conflicting_pr_does_not_claim_tests_are_running(tmp_path: Path) -> None:
    payload: Final = step_two_payload(tmp_path, "CONFLICTING")
    assert "Tests running" not in payload
    assert "conflict resolver" in payload


@pytest.mark.parametrize("mergeable", ["MERGEABLE", "UNKNOWN"])
def test_new_pr_without_known_conflicts_says_tests_are_running(tmp_path: Path, mergeable: str) -> None:
    assert "Tests running" in step_two_payload(tmp_path, mergeable)


FAKE_PR_GH: Final = """#!/usr/bin/env bash
case "$1 $2" in
  "pr view") printf '%s\\n' "$FAKE_MERGEABLE" ;;
  "workflow run") ;;
  *) exit 9 ;;
esac
"""


def test_the_pr_step_hands_its_mergeable_status_to_the_slack_step(tmp_path: Path) -> None:
    for tool, body in (("gh", FAKE_PR_GH), ("sleep", "#!/usr/bin/env bash\n")):
        path = tmp_path / tool
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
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
