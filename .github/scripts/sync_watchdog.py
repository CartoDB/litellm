"""Retry a failed upstream-sync pipeline run within a fixed budget and tell Slack what happened.

A run that failed or timed out is rerun until it has used MAX_ATTEMPTS, then a human is alerted. GitHub
cancels a job that hits its timeout, so a timeout ends as `cancelled` just like a human cancel, and only
the job's annotation tells them apart
"""

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
THREAD_MARKER: Final = "SLACK_THREAD_TS"
MARKER_AUTHOR: Final = "github-actions[bot]"
NEEDS_HUMAN: Final = ":rotating_light: *The sync pipeline needs a human.*"


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    name: str
    conclusion: str | None


@dataclass(frozen=True, slots=True)
class Run:
    id: int
    name: str
    status: str
    conclusion: str | None
    attempt: int
    head_branch: str
    head_repo: str
    url: str


@dataclass(frozen=True, slots=True)
class Ignore:
    reason: str


@dataclass(frozen=True, slots=True)
class Retry:
    failure: str


@dataclass(frozen=True, slots=True)
class NeedsHuman:
    problem: str


Decision = Ignore | Retry | NeedsHuman


@dataclass(frozen=True, slots=True)
class Message:
    text: str
    broadcast: bool


class GitHub(Protocol):
    def get(self, path: str) -> object: ...

    def post(self, path: str) -> str | None: ...


class Slack(Protocol):
    def post(self, channel: str, text: str, thread_ts: str | None, broadcast: bool) -> str | None: ...


def _fields(data: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], data)


def _items(data: object) -> list[Mapping[str, object]]:
    return cast(list[Mapping[str, object]], data)


def _repo_name(data: object) -> str:
    return cast(str, _fields(data or {}).get("full_name", ""))


def parse_run(data: object) -> Run:
    fields: Final = _fields(data)
    return Run(
        id=cast(int, fields["id"]),
        name=cast(str, fields["name"]),
        status=cast(str, fields["status"]),
        conclusion=cast(str | None, fields["conclusion"]),
        attempt=cast(int, fields["run_attempt"]),
        head_branch=cast(str | None, fields["head_branch"]) or "",
        head_repo=_repo_name(fields["head_repository"]),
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


def decide(run: Run, jobs: Sequence[Job], timed_out: frozenset[int]) -> Decision:
    if run.conclusion == "startup_failure":
        return NeedsHuman("could not start (startup_failure), and a rerun would run the same workflow file")
    failing: Final = tuple(label for job in jobs if (label := _failing_job(job, timed_out)))
    if run.conclusion == "cancelled" and not timed_out:
        return Ignore("cancelled by a person or a concurrency group")
    if run.conclusion not in ("failure", "timed_out", "cancelled"):
        return Ignore(f"conclusion {run.conclusion}")
    failure: Final = f"failed in {', '.join(failing)}" if failing else "failed"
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
        case NeedsHuman(problem):
            return Message(f"{NEEDS_HUMAN} {link} {problem}.", broadcast=True)
        case Ignore():
            return None


def _timed_out(github: GitHub, repo: str, jobs: Sequence[Job]) -> frozenset[int]:
    return frozenset(
        job.id
        for job in jobs
        if job.conclusion == "cancelled"
        and any(
            TIMEOUT_ANNOTATION in cast(str, note["message"])
            for note in _items(github.get(f"repos/{repo}/check-runs/{job.id}/annotations?per_page=100"))
        )
    )


def _is_sync_pr(pull: Mapping[str, object], repo: str) -> bool:
    head: Final = _fields(pull["head"])
    return cast(str, head["ref"]).startswith(SYNC_BRANCH_PREFIX) and _repo_name(head["repo"]) == repo


def _marker_comments(github: GitHub, repo: str) -> tuple[str, ...]:
    pulls: Final = _items(github.get(f"repos/{repo}/pulls?state=open&base={DEFAULT_BRANCH}&per_page=100"))
    number: Final = next((cast(int, pull["number"]) for pull in pulls if _is_sync_pr(pull, repo)), None)
    if number is None:
        return ()
    comments: Final = _items(github.get(f"repos/{repo}/issues/{number}/comments?per_page=100"))
    return tuple(
        cast(str, note["body"]) for note in comments if _fields(note["user"] or {}).get("login") == MARKER_AUTHOR
    )


def thread_ts(bodies: Sequence[str], channels: Sequence[str], channel: str) -> str | None:
    name: Final = THREAD_MARKER if channel == channels[0] else f"{THREAD_MARKER}_{channel}"
    markers: Final = (re.search(rf"{name}:([0-9.]+)", body) for body in bodies)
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


def handle(
    github: GitHub, slack: Slack, channels: Sequence[str], repo: str, run_id: int
) -> tuple[Run, Decision, str | None]:
    run: Final = parse_run(github.get(f"repos/{repo}/actions/runs/{run_id}"))
    if not in_scope(run, repo):
        where: Final = f"{run.head_repo}:{run.head_branch or 'no branch'}"
        return run, Ignore(f"{run.name} on {where} is not a sync pipeline run"), None
    jobs: Final = _jobs(github, repo, run)
    final: Final = _apply(github, repo, run, decide(run, jobs, _timed_out(github, repo, jobs)))
    note: Final = message(run, final)
    if note is None:
        return run, final, None
    bodies: Final = () if run.name == MAIN_SYNC else _marker_comments(github, repo)
    return run, final, _post_everywhere(slack, channels, note, bodies)


def _post(slack: Slack, channel: str, note: Message, thread: str | None) -> str | None:
    error: Final = slack.post(channel, note.text, thread, note.broadcast)
    if error is None or thread is None:
        return error
    print(f"::warning::{channel} rejected the reply in thread {thread} with {error}, so it goes to the channel instead")
    return slack.post(channel, note.text, None, note.broadcast)


def _post_everywhere(slack: Slack, channels: Sequence[str], note: Message, bodies: Sequence[str]) -> str | None:
    if not channels:
        return "no Slack channel is configured"
    errors: Final = tuple(
        f"{error} in {channel}"
        for channel in channels
        if (error := _post(slack, channel, note, thread_ts(bodies, channels, channel)))
    )
    return ", ".join(errors) or None


def watch(github: GitHub, slack: Slack, channels: Sequence[str], repo: str, run_id: int) -> tuple[str, str | None]:
    try:
        run, decision, error = handle(github, slack, channels, repo, run_id)
    except Exception as crash:  # noqa: BLE001  # a crash must still reach a human, whatever raised it
        link: Final = f"<https://github.com/{repo}/actions/runs/{run_id}|run {run_id}>"
        alert: Final = f"{NEEDS_HUMAN} The sync watchdog could not judge {link} ({type(crash).__name__})."
        alert_error: Final = _post_everywhere(slack, channels, Message(alert, broadcast=True), ())
        return f"could not judge run {run_id}, {type(crash).__name__}: {crash}", alert_error or "the watchdog crashed"
    return summary(run, decision), None if error is None else f"Slack post failed with {error}"


@dataclass(frozen=True, slots=True)
class GhCli:
    def get(self, path: str) -> object:
        result: Final = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True)
        return cast(object, json.loads(result.stdout))

    def post(self, path: str) -> str | None:
        result: Final = subprocess.run(["gh", "api", "-X", "POST", path], check=False, capture_output=True, text=True)
        return None if result.returncode == 0 else result.stderr.strip() or f"gh exit code {result.returncode}"


@dataclass(frozen=True, slots=True)
class SlackWeb:
    token: str

    def post(self, channel: str, text: str, thread_ts: str | None, broadcast: bool) -> str | None:
        thread: Final = {"thread_ts": thread_ts, "reply_broadcast": broadcast} if thread_ts else {}
        payload: Final = {"channel": channel, "text": text, "unfurl_links": False, **thread}
        request: Final = urllib.request.Request(
            "https://slack.com/api/chat.postMessage",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json; charset=utf-8"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body: Final = _fields(json.load(response))
        except (OSError, ValueError, http.client.HTTPException) as error:
            return f"{type(error).__name__}: {error}"
        return None if body.get("ok") is True else str(body.get("error", "unknown error"))


@dataclass(frozen=True, slots=True)
class LogOnlySlack:
    reason: str
    fails: bool

    def post(self, channel: str, text: str, thread_ts: str | None, broadcast: bool) -> str | None:
        where: Final = f"thread {thread_ts} in {channel}" if thread_ts else channel
        print(f"[{self.reason}] would post to {where} (broadcast={broadcast}): {text}")
        return self.reason if self.fails else None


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
    channels: Final = tuple(os.environ.get("SLACK_CHANNELS", "").split())
    token: Final = os.environ.get("SLACK_KEY", "")
    github: Final = DryRunGitHub(GhCli()) if dry_run else GhCli()
    slack: Final = (
        LogOnlySlack("dry-run", fails=False)
        if dry_run
        else SlackWeb(token)
        if token
        else LogOnlySlack("SLACK_KEY is not configured", fails=True)
    )
    line, error = watch(github, slack, channels, repo, cast(int, args.run_id))
    print(line)
    summary_path: Final = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary_file:
            summary_file.write(f"- {line}\n")
    if error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
