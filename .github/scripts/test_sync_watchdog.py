import json
import os
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

import sync_watchdog as watchdog  # noqa: E402

WORKFLOWS: Final = Path(__file__).parents[1] / "workflows"
REPO: Final = "CartoDB/litellm"
RESOLVER: Final = "CARTO Upstream Sync - Conflict Resolver"
RESOLVE_JOB: Final = "Claude Code Conflict Resolution"
FORK: Final = "C1"
CADENCE: Final = "C2"
CHANNELS: Final = (FORK, CADENCE)
THREAD: Final = "1796041255.327189"
CADENCE_THREAD: Final = "1796050000.000100"
# GitHub-owned annotation texts, copied from job 141844740875 (run 46417738041, a timeout) and
# job 116214772697 (run 38671265632, a person's cancel) on 2026-11-30
TIMEOUT: Final = "The job has exceeded the maximum execution time of 1h30m0s"
PERSON_CANCEL: Final = "The run was canceled by @mateo-di."
SYNC_PR: Final = {"number": 158, "head": {"ref": "upstream-sync/v1.111.1", "repo": {"full_name": REPO}}}
FORK_ONLY_SYNC_PR: Final = {"number": 157, "head": {"ref": "upstream-sync/v1.110.1", "repo": {"full_name": REPO}}}
FEATURE_PR: Final = {"number": 160, "head": {"ref": "sc-581310/sync-watchdog-alerts", "repo": {"full_name": REPO}}}
FORK_SYNC_PR: Final = {
    "number": 161,
    "head": {"ref": "upstream-sync/v1.111.1", "repo": {"full_name": "someone/litellm"}},
}


def run_json(
    run_id: int = 1,
    name: str = RESOLVER,
    conclusion: str | None = "failure",
    attempt: int = 1,
    branch: str = "carto/main",
    head_repo: str = REPO,
) -> dict[str, object]:
    return {
        "id": run_id,
        "name": name,
        "status": "completed",
        "conclusion": conclusion,
        "run_attempt": attempt,
        "head_branch": branch,
        "head_repository": {"full_name": head_repo},
        "html_url": f"https://github.com/{REPO}/actions/runs/{run_id}",
    }


def job_json(conclusion: str | None) -> dict[str, object]:
    return {"id": 11, "name": RESOLVE_JOB, "conclusion": conclusion}


@dataclass
class FakeGitHub:
    responses: Mapping[str, object]
    failing_posts: Mapping[str, str] = field(default_factory=dict)
    posts: list[str] = field(default_factory=list)

    def get(self, path: str) -> object:
        return self.responses[path]

    def post(self, path: str) -> str | None:
        self.posts.append(path)
        return self.failing_posts.get(path)


@dataclass
class FakeSlack:
    thread_error: str | None = None
    channel_error: str | None = None
    down: str = ""
    posts: list[tuple[str, str, str | None, bool]] = field(default_factory=list)

    def post(self, channel: str, text: str, thread_ts: str | None, broadcast: bool) -> str | None:
        self.posts.append((channel, text, thread_ts, broadcast))
        if channel == self.down:
            return "not_in_channel"
        return self.thread_error if thread_ts else self.channel_error

    def threads(self) -> list[tuple[str, str | None]]:
        return [(channel, thread) for channel, _, thread, _ in self.posts]

    def texts(self) -> set[str]:
        return {text for _, text, _, _ in self.posts}

    def broadcasts(self) -> set[bool]:
        return {broadcast for _, _, _, broadcast in self.posts}


def api(
    run: Mapping[str, object],
    jobs: Sequence[Mapping[str, object]],
    annotation: str = "",
    pulls: Sequence[Mapping[str, object]] = (FORK_SYNC_PR, FEATURE_PR, SYNC_PR),
) -> dict[str, object]:
    return {
        f"repos/{REPO}/actions/runs/{run['id']}": run,
        f"repos/{REPO}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100": {"jobs": jobs},
        f"repos/{REPO}/pulls?state=open&base=carto/main&per_page=100": list(pulls),
        f"repos/{REPO}/issues/158/comments?per_page=100": [
            {"user": {"login": "someone"}, "body": "<!-- SLACK_THREAD_TS:1111.2222 -->"},
            {"user": {"login": "github-actions[bot]"}, "body": "Resolver started"},
            {
                "user": {"login": "github-actions[bot]"},
                "body": f"<!-- SLACK_THREAD_TS:{THREAD} --><!-- SLACK_THREAD_TS_{CADENCE}:{CADENCE_THREAD} -->",
            },
        ],
        f"repos/{REPO}/issues/157/comments?per_page=100": [
            {"user": {"login": "github-actions[bot]"}, "body": f"<!-- SLACK_THREAD_TS:{THREAD} -->"},
        ],
        f"repos/{REPO}/issues/161/comments?per_page=100": [
            {"user": {"login": "github-actions[bot]"}, "body": "<!-- SLACK_THREAD_TS:3333.4444 -->"},
        ],
        **{
            f"repos/{REPO}/check-runs/{job['id']}/annotations?per_page=100": [{"message": annotation}]
            if annotation
            else []
            for job in jobs
        },
    }


def judge(
    responses: Mapping[str, object], failing_posts: Mapping[str, str] | None = None
) -> tuple[FakeGitHub, FakeSlack]:
    github: Final = FakeGitHub(responses, failing_posts or {})
    slack: Final = FakeSlack()
    watchdog.handle(github, slack, CHANNELS, REPO, 1)
    return github, slack


RERUN: Final = f"repos/{REPO}/actions/runs/1/rerun"


@pytest.mark.parametrize("attempt", [1, 2])
def test_failure_with_budget_left_is_rerun_and_noted_in_each_channels_pr_thread(attempt: int) -> None:
    github, slack = judge(api(run_json(attempt=attempt), [job_json("failure")]))
    assert github.posts == [RERUN]
    assert slack.threads() == [(FORK, THREAD), (CADENCE, CADENCE_THREAD)]
    assert slack.broadcasts() == {False}
    [text] = slack.texts()
    assert f"`{RESOLVE_JOB}`" in text
    assert f"attempt {attempt + 1} of 3" in text
    assert "needs a human" not in text


def test_third_failed_attempt_alerts_a_human_in_the_channel_without_rerunning() -> None:
    github, slack = judge(api(run_json(attempt=3), [job_json("failure")]))
    assert github.posts == []
    assert slack.threads() == [(FORK, THREAD), (CADENCE, CADENCE_THREAD)]
    assert slack.broadcasts() == {True}
    [text] = slack.texts()
    assert "needs a human" in text
    assert f"https://github.com/{REPO}/actions/runs/1" in text
    assert f"`{RESOLVE_JOB}`" in text


def test_startup_failure_alerts_a_human_on_the_first_attempt() -> None:
    github, slack = judge(api(run_json(conclusion="startup_failure"), []))
    assert github.posts == []
    assert slack.broadcasts() == {True}
    [text] = slack.texts()
    assert "needs a human" in text


@pytest.mark.parametrize(
    ("job_conclusion", "annotation", "retried"),
    [
        ("cancelled", TIMEOUT, True),
        ("cancelled", PERSON_CANCEL, False),
        ("cancelled", "", False),
        ("failure", "", False),
    ],
    ids=[
        "timeout-is-a-failure",
        "person-cancel-is-left-alone",
        "concurrency-cancel-is-left-alone",
        "cancel-after-a-job-failed-is-left-alone",
    ],
)
def test_cancelled_runs_count_as_failures_only_when_a_job_timed_out(
    job_conclusion: str, annotation: str, retried: bool
) -> None:
    github, slack = judge(api(run_json(conclusion="cancelled"), [job_json(job_conclusion)], annotation))
    if not retried:
        assert (github.posts, slack.posts) == ([], [])
        return
    assert github.posts == [RERUN]
    [text] = slack.texts()
    assert f"`{RESOLVE_JOB}` (timed out)" in text


@pytest.mark.parametrize("conclusion", ["success", "skipped", "neutral"])
def test_runs_that_did_not_fail_get_no_action(conclusion: str) -> None:
    github, slack = judge(api(run_json(conclusion=conclusion), [job_json(conclusion)]))
    assert (github.posts, slack.posts) == ([], [])


@pytest.mark.parametrize(
    ("branch", "head_repo"),
    [("sc-581310/sync-watchdog-alerts", REPO), ("upstream-sync/v1.111.1", "someone/litellm")],
    ids=["development-branch", "fork-named-like-a-sync-branch"],
)
def test_runs_outside_the_sync_pipeline_are_ignored(branch: str, head_repo: str) -> None:
    github, slack = judge(api(run_json(branch=branch, head_repo=head_repo), [job_json("failure")]))
    assert (github.posts, slack.posts) == ([], [])


@pytest.mark.parametrize(
    ("name", "pulls"),
    [("CARTO - Upstream Sync", (SYNC_PR,)), (RESOLVER, ())],
    ids=["main-sync-is-not-about-the-open-pr", "no-open-sync-pr"],
)
def test_notices_without_a_sync_pr_thread_go_to_the_channel(name: str, pulls: Sequence[Mapping[str, object]]) -> None:
    _, slack = judge(api(run_json(name=name), [job_json("failure")], pulls=pulls))
    assert slack.threads() == [(FORK, None), (CADENCE, None)]


def test_a_pr_with_only_a_fork_thread_gets_a_top_level_post_in_the_cadence_channel() -> None:
    _, slack = judge(api(run_json(), [job_json("failure")], pulls=(FORK_ONLY_SYNC_PR,)))
    assert slack.threads() == [(FORK, THREAD), (CADENCE, None)]


def test_a_rejected_rerun_alerts_a_human() -> None:
    github, slack = judge(api(run_json(), [job_json("failure")]), failing_posts={RERUN: "HTTP 403"})
    assert github.posts == [RERUN]
    assert slack.broadcasts() == {True}
    [text] = slack.texts()
    assert "needs a human" in text
    assert "HTTP 403" in text


# Slack documents no error for a thread_ts from another channel or a deleted thread, and integrations report
# invalid_thread_ts (docs.slack.dev/reference/methods/chat.postMessage, checked 2026-11-30)
def test_a_rejected_thread_reply_goes_to_the_channel_instead() -> None:
    slack: Final = FakeSlack(thread_error="invalid_thread_ts")
    _, error = watchdog.watch(FakeGitHub(api(run_json(), [job_json("failure")])), slack, CHANNELS, REPO, 1)
    assert slack.threads() == [(FORK, THREAD), (FORK, None), (CADENCE, CADENCE_THREAD), (CADENCE, None)]
    assert len(slack.texts()) == 1
    assert error is None


def test_a_slack_post_that_fails_fails_the_watchdog() -> None:
    slack: Final = FakeSlack(channel_error="channel_not_found")
    responses: Final = api(run_json(name="CARTO - Upstream Sync"), [job_json("failure")])
    _, error = watchdog.watch(FakeGitHub(responses), slack, CHANNELS, REPO, 1)
    assert error is not None
    assert "channel_not_found" in error


@pytest.mark.parametrize(("down", "up", "up_thread"), [(FORK, CADENCE, CADENCE_THREAD), (CADENCE, FORK, THREAD)])
def test_a_failing_channel_does_not_stop_the_other_and_fails_the_watchdog(down: str, up: str, up_thread: str) -> None:
    slack: Final = FakeSlack(down=down)
    _, error = watchdog.watch(FakeGitHub(api(run_json(), [job_json("failure")])), slack, CHANNELS, REPO, 1)
    assert (up, up_thread) in slack.threads()
    assert error is not None
    assert f"not_in_channel in {down}" in error
    assert up not in error


def test_no_configured_channel_fails_the_watchdog_instead_of_passing_silently() -> None:
    github: Final = FakeGitHub(api(run_json(), [job_json("failure")]))
    _, error = watchdog.watch(github, FakeSlack(), (), REPO, 1)
    assert github.posts == [RERUN]
    assert error is not None


def test_a_watchdog_crash_still_alerts_a_human_in_every_channel() -> None:
    slack: Final = FakeSlack()
    _, error = watchdog.watch(FakeGitHub({}), slack, CHANNELS, REPO, 1)
    assert slack.threads() == [(FORK, None), (CADENCE, None)]
    assert slack.broadcasts() == {True}
    [text] = slack.texts()
    assert "needs a human" in text
    assert f"https://github.com/{REPO}/actions/runs/1" in text
    assert error is not None


FAKE_GH: Final = """#!/usr/bin/env bash
if [[ "$2" == "-X" ]]; then
  echo "$4" >> "$POST_LOG"
  exit 0
fi
python3 -c 'import json, os, sys; print(json.dumps(json.load(open(os.environ["FAKE_API"]))[sys.argv[1]]))' "$2"
"""


@pytest.mark.parametrize("dry_run", [True, False])
def test_cli_writes_only_outside_dry_run_and_fails_without_a_slack_key(tmp_path: Path, dry_run: bool) -> None:
    gh: Final = tmp_path / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "api.json").write_text(json.dumps(api(run_json(), [job_json("failure")])))
    env: Final = {
        **{name: value for name, value in os.environ.items() if name != "GITHUB_STEP_SUMMARY"},
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE_API": str(tmp_path / "api.json"),
        "POST_LOG": str(tmp_path / "posts"),
        "SLACK_KEY": "",
        "SLACK_CHANNELS": f"{FORK} {CADENCE}",
    }
    script: Final = str(Path(__file__).parent / "sync_watchdog.py")
    args: Final = [sys.executable, script, "--repo", REPO, "--run-id", "1", *(["--dry-run"] if dry_run else [])]
    result: Final = subprocess.run(args, env=env, capture_output=True, text=True, check=False)
    posts: Final = (tmp_path / "posts").read_text().split() if (tmp_path / "posts").exists() else []
    assert posts == ([] if dry_run else [RERUN])
    assert "rerun as attempt 2 of 3" in result.stdout
    assert f"thread {THREAD} in {FORK}" in result.stdout
    assert f"thread {CADENCE_THREAD} in {CADENCE}" in result.stdout
    assert result.returncode == (0 if dry_run else 1)
    assert ("SLACK_KEY" in result.stdout) is not dry_run


def test_watchdog_triggers_on_every_pipeline_workflow_and_they_all_exist() -> None:
    on: Final = yaml.safe_load((WORKFLOWS / "carto-upstream-sync-watchdog.yml").read_text())[True]
    names: Final = frozenset(yaml.safe_load(path.read_text()).get("name") for path in WORKFLOWS.glob("*.y*ml"))
    assert frozenset(on["workflow_run"]["workflows"]) == watchdog.PIPELINE
    assert watchdog.PIPELINE <= names
