#!/usr/bin/env python3
"""Retry a failed upstream-sync pipeline run within a fixed budget and tell Slack what happened.

A run that failed or timed out is rerun until it has used MAX_ATTEMPTS, then a human is alerted. GitHub
cancels a job that hits its timeout, so a timeout ends as `cancelled` just like a human cancel, and only
the job's annotation tells them apart
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol, cast

PIPELINE: Final = frozenset(
    {
        "CARTO - Upstream Sync",
        "CARTO Upstream Sync - Conflict Resolver",
        "CARTO Upstream Sync - CI Fixer",
        "CARTO Upstream Sync - Ready Checker",
        "CARTO Upstream Sync - Customizations Analyzer",
    }
)
MAIN_SYNC: Final = "CARTO - Upstream Sync"
DEFAULT_BRANCH: Final = "carto/main"
SYNC_BRANCH_PREFIX: Final = "upstream-sync/"
MAX_ATTEMPTS: Final = 3
TIMEOUT_ANNOTATION: Final = "has exceeded the maximum execution time"
THREAD_MARKER: Final = re.compile(r"SLACK_THREAD_TS:([0-9.]+)")


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    name: str
    conclusion: str | None


@dataclass(frozen=True, slots=True)
class Run:
    id: int
    workflow_id: int
    name: str
    status: str
    conclusion: str | None
    attempt: int
    head_branch: str
    head_repo: str
    created_at: datetime
    url: str


@dataclass(frozen=True, slots=True)
class Ignore:
    reason: str


@dataclass(frozen=True, slots=True)
class Retry:
    failure: str


@dataclass(frozen=True, slots=True)
class Superseded:
    failure: str


@dataclass(frozen=True, slots=True)
class NeedsHuman:
    problem: str


Decision = Ignore | Retry | Superseded | NeedsHuman


@dataclass(frozen=True, slots=True)
class Message:
    text: str
    broadcast: bool


class GitHub(Protocol):
    def get(self, path: str) -> object: ...

    def post(self, path: str) -> str | None: ...


class Slack(Protocol):
    def post(self, text: str, thread_ts: str | None, broadcast: bool) -> str | None: ...


def _fields(data: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], data)


def _items(data: object) -> list[Mapping[str, object]]:
    return cast(list[Mapping[str, object]], data)


def parse_run(data: object) -> Run:
    fields: Final = _fields(data)
    return Run(
        id=cast(int, fields["id"]),
        workflow_id=cast(int, fields["workflow_id"]),
        name=cast(str, fields["name"]),
        status=cast(str, fields["status"]),
        conclusion=cast(str | None, fields["conclusion"]),
        attempt=cast(int, fields["run_attempt"]),
        head_branch=cast(str | None, fields["head_branch"]) or "",
        head_repo=cast(str, _fields(fields["head_repository"] or {}).get("full_name", "")),
        created_at=datetime.fromisoformat(cast(str, fields["created_at"])),
        url=cast(str, fields["html_url"]),
    )


def parse_job(data: object) -> Job:
    fields: Final = _fields(data)
    return Job(
        id=cast(int, fields["id"]),
        name=cast(str, fields["name"]),
        conclusion=cast(str | None, fields["conclusion"]),
    )


def in_scope(run: Run, repo: str) -> bool:
    on_sync_branch: Final = run.head_branch == DEFAULT_BRANCH or run.head_branch.startswith(SYNC_BRANCH_PREFIX)
    return run.name in PIPELINE and on_sync_branch and run.head_repo == repo


def _failing_job(job: Job, timed_out: frozenset[int]) -> str | None:
    if job.id in timed_out:
        return f"`{job.name}` (timed out)"
    return f"`{job.name}`" if job.conclusion in ("failure", "timed_out") else None


def decide(run: Run, jobs: Sequence[Job], timed_out: frozenset[int], superseded: bool) -> Decision:
    if run.conclusion == "startup_failure":
        return NeedsHuman("could not start (startup_failure), and a rerun would run the same workflow file")
    failing: Final = tuple(label for job in jobs if (label := _failing_job(job, timed_out)))
    if run.conclusion == "cancelled" and not failing:
        return Ignore("cancelled by a person or a concurrency group")
    if run.conclusion not in ("failure", "timed_out", "cancelled"):
        return Ignore(f"conclusion {run.conclusion}")
    failure: Final = f"failed in {', '.join(failing)}" if failing else "failed"
    if superseded:
        return Superseded(failure)
    if run.attempt < MAX_ATTEMPTS:
        return Retry(failure)
    return NeedsHuman(f"{failure} on attempt {run.attempt} of {MAX_ATTEMPTS}, so the retry budget is spent")


def message(run: Run, decision: Decision) -> Message | None:
    link: Final = f"<{run.url}|{run.name}>"
    attempt: Final = f"attempt {run.attempt} of {MAX_ATTEMPTS}"
    match decision:
        case Retry(failure):
            return Message(
                f":repeat: {link} {failure} on {attempt}. The sync watchdog is rerunning it as attempt "
                f"{run.attempt + 1} of {MAX_ATTEMPTS}.",
                broadcast=False,
            )
        case Superseded(failure):
            return Message(
                f":information_source: {link} {failure} on {attempt}. A newer run of this workflow already "
                "started, so the sync watchdog does not retry this one.",
                broadcast=False,
            )
        case NeedsHuman(problem):
            return Message(f":rotating_light: *The sync pipeline needs a human.* {link} {problem}.", broadcast=True)
        case Ignore():
            return None


def _timed_out(github: GitHub, repo: str, jobs: Sequence[Job]) -> frozenset[int]:
    cancelled: Final = tuple(job.id for job in jobs if job.conclusion == "cancelled")
    return frozenset(
        job_id
        for job_id in cancelled
        if any(
            TIMEOUT_ANNOTATION in cast(str, note["message"])
            for note in _items(github.get(f"repos/{repo}/check-runs/{job_id}/annotations"))
        )
    )


def _superseded(github: GitHub, repo: str, run: Run) -> bool:
    listing: Final = _fields(github.get(f"repos/{repo}/actions/workflows/{run.workflow_id}/runs?per_page=20"))
    others: Final = (parse_run(item) for item in _items(listing["workflow_runs"]))
    return any(in_scope(other, repo) and other.created_at > run.created_at for other in others)


def _is_sync_pr(pull: Mapping[str, object]) -> bool:
    return cast(str, _fields(pull["head"])["ref"]).startswith(SYNC_BRANCH_PREFIX)


def _thread_ts(github: GitHub, repo: str) -> str | None:
    pulls: Final = _items(github.get(f"repos/{repo}/pulls?state=open&base={DEFAULT_BRANCH}&per_page=100"))
    number: Final = next((cast(int, pull["number"]) for pull in pulls if _is_sync_pr(pull)), None)
    if number is None:
        return None
    comments: Final = _items(github.get(f"repos/{repo}/issues/{number}/comments?per_page=100"))
    markers: Final = (THREAD_MARKER.search(cast(str, comment["body"])) for comment in comments)
    return next((marker.group(1) for marker in markers if marker), None)


def _jobs(github: GitHub, repo: str, run: Run) -> tuple[Job, ...]:
    listing: Final = _fields(github.get(f"repos/{repo}/actions/runs/{run.id}/attempts/{run.attempt}/jobs?per_page=100"))
    return tuple(parse_job(item) for item in _items(listing["jobs"]))


def _apply(github: GitHub, repo: str, run: Run, decision: Decision) -> Decision:
    if not isinstance(decision, Retry):
        return decision
    error: Final = github.post(f"repos/{repo}/actions/runs/{run.id}/rerun")
    if error is None:
        return decision
    return NeedsHuman(
        f"{decision.failure} on attempt {run.attempt} of {MAX_ATTEMPTS}, and the sync watchdog's rerun request "
        f"failed with {error}"
    )


def handle(github: GitHub, slack: Slack, repo: str, run_id: int) -> tuple[Run, Decision, str | None]:
    run: Final = parse_run(github.get(f"repos/{repo}/actions/runs/{run_id}"))
    if not in_scope(run, repo):
        where: Final = f"{run.head_repo}:{run.head_branch or 'no branch'}"
        return run, Ignore(f"{run.name} on {where} is not a sync pipeline run"), None
    jobs: Final = _jobs(github, repo, run)
    final: Final = _apply(
        github, repo, run, decide(run, jobs, _timed_out(github, repo, jobs), _superseded(github, repo, run))
    )
    note: Final = message(run, final)
    if note is None:
        return run, final, None
    thread: Final = None if run.name == MAIN_SYNC else _thread_ts(github, repo)
    return run, final, slack.post(note.text, thread, note.broadcast)


@dataclass(frozen=True, slots=True)
class GhCli:
    def get(self, path: str) -> object:
        result: Final = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True)
        return cast(object, json.loads(result.stdout))

    def post(self, path: str) -> str | None:
        result: Final = subprocess.run(["gh", "api", "-X", "POST", path], capture_output=True, text=True)
        return None if result.returncode == 0 else result.stderr.strip() or f"gh exit code {result.returncode}"


@dataclass(frozen=True, slots=True)
class SlackWeb:
    token: str
    channel: str

    def post(self, text: str, thread_ts: str | None, broadcast: bool) -> str | None:
        thread: Final = {"thread_ts": thread_ts, "reply_broadcast": broadcast} if thread_ts else {}
        payload: Final = {"channel": self.channel, "text": text, "unfurl_links": False, **thread}
        request: Final = urllib.request.Request(
            "https://slack.com/api/chat.postMessage",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json; charset=utf-8"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body: Final = _fields(json.load(response))
        return None if body.get("ok") is True else str(body.get("error", "unknown error"))


@dataclass(frozen=True, slots=True)
class LogOnlySlack:
    channel: str
    reason: str

    def post(self, text: str, thread_ts: str | None, broadcast: bool) -> str | None:
        where: Final = f"thread {thread_ts} in {self.channel}" if thread_ts else self.channel
        print(f"[{self.reason}] would post to {where} (broadcast={broadcast}): {text}")
        return None


@dataclass(frozen=True, slots=True)
class DryRunGitHub:
    inner: GitHub

    def get(self, path: str) -> object:
        return self.inner.get(path)

    def post(self, path: str) -> str | None:
        print(f"[dry-run] would POST {path}")
        return None


def summary(run: Run, decision: Decision) -> str:
    head: Final = f"{run.name} run {run.id} attempt {run.attempt} ({run.status}, {run.conclusion}): "
    match decision:
        case Ignore(reason):
            return f"{head}no action, {reason}"
        case Retry(failure):
            return f"{head}{failure}, rerun as attempt {run.attempt + 1} of {MAX_ATTEMPTS}"
        case Superseded(failure):
            return f"{head}{failure}, not retried because a newer run exists"
        case NeedsHuman(problem):
            return f"{head}needs a human, {problem}"


def main(argv: Sequence[str]) -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args: Final = parser.parse_args(argv)
    repo: Final = cast(str, args.repo)
    dry_run: Final = cast(bool, args.dry_run)
    channel: Final = os.environ.get("SLACK_CHANNEL", "")
    token: Final = os.environ.get("SLACK_KEY", "")
    github: Final = DryRunGitHub(GhCli()) if dry_run else GhCli()
    slack: Final = (
        LogOnlySlack(channel, "dry-run")
        if dry_run
        else SlackWeb(token, channel)
        if token
        else LogOnlySlack(channel, "SLACK_KEY not configured")
    )
    run, decision, error = handle(github, slack, repo, cast(int, args.run_id))
    line: Final = summary(run, decision)
    print(line)
    summary_path: Final = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary_file:
            summary_file.write(f"- {line}\n")
    if error:
        print(f"::error::Slack post for run {run.id} failed with {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
