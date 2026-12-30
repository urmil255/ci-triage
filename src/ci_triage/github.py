"""Thin GitHub REST client: only the endpoints this project needs."""

from __future__ import annotations

import os
import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

API_URL = "https://api.github.com"


class GitHubError(RuntimeError):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status  # 0 when GitHub never answered

    @property
    def transient(self) -> bool:
        """GitHub's side failed, so other requests may still work."""
        return self.status == 0 or self.status >= 500


class GitHub:
    def __init__(self, token: Optional[str] = None, *, client: Optional[httpx.Client] = None, pause: float = 0.0):
        token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-triage",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        # httpx drops the Authorization header when a redirect goes to another
        # host, so the token is not sent to the log storage URL.
        self.http = client or httpx.Client(base_url=API_URL, headers=headers, timeout=60.0, follow_redirects=True)
        self.pause = pause
        self._default_branches: dict[str, str] = {}

    def _request(self, method: str, path: str, *, tries: int = 3, **kwargs: Any) -> httpx.Response:
        response = None
        for attempt in range(3):
            try:
                response = self.http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                # Only GETs: a write may have gone through before the connection dropped.
                if method == "GET" and attempt < tries - 1:
                    time.sleep(2**attempt)
                    continue
                raise GitHubError(f"{method} {path} -> {type(exc).__name__}: {exc}") from exc
            if response.status_code in (403, 429) and response.headers.get("x-ratelimit-remaining") == "0":
                reset = int(response.headers.get("x-ratelimit-reset", "0"))
                time.sleep(max(1, min(900, reset - int(time.time()) + 1)))
                continue
            if response.status_code >= 500 and attempt < tries - 1:
                time.sleep(2**attempt)
                continue
            break
        if self.pause:
            time.sleep(self.pause)
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._request(method, path, **kwargs)
        if response.status_code >= 400:
            raise GitHubError(f"{method} {path} -> {response.status_code}: {response.text[:300]}", response.status_code)
        return response.json()

    def list_runs(self, repo: str, *, page: int = 1, per_page: int = 100, status: Optional[str] = None) -> list[dict]:
        params: dict[str, Any] = {"page": page, "per_page": per_page}
        if status:
            params["status"] = status
        return self._json("GET", f"/repos/{repo}/actions/runs", params=params).get("workflow_runs", [])

    def get_run(self, repo: str, run_id: int | str) -> dict:
        return self._json("GET", f"/repos/{repo}/actions/runs/{run_id}")

    def get_job(self, repo: str, job_id: int | str) -> dict:
        return self._json("GET", f"/repos/{repo}/actions/jobs/{job_id}")

    def attempt_jobs(self, repo: str, run_id: int | str, attempt: int) -> list[dict]:
        # On runs with very many jobs GitHub times out (502 after ~10 s) building
        # a page of 100, every time, so don't retry that: ask for smaller pages.
        try:
            return self._attempt_jobs(repo, run_id, attempt, per_page=100, tries=1)
        except GitHubError as exc:
            if not exc.transient:
                raise
            return self._attempt_jobs(repo, run_id, attempt, per_page=30, tries=3)

    def _attempt_jobs(self, repo: str, run_id: int | str, attempt: int, *, per_page: int, tries: int) -> list[dict]:
        jobs: list[dict] = []
        page = 1
        while True:
            data = self._json(
                "GET",
                f"/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs",
                params={"per_page": per_page, "page": page},
                tries=tries,
            )
            batch = data.get("jobs", [])
            jobs.extend(batch)
            if len(batch) < per_page:
                return jobs
            page += 1

    def job_log(self, repo: str, job_id: int | str) -> Optional[str]:
        """Plain-text job log, or None if it has expired or is not visible."""
        response = self._request("GET", f"/repos/{repo}/actions/jobs/{job_id}/logs")
        if response.status_code in (404, 410):
            return None
        if response.status_code >= 400:
            raise GitHubError(f"job log {job_id} -> {response.status_code}: {response.text[:300]}", response.status_code)
        return response.text

    def default_branch(self, repo: str) -> str:
        if repo not in self._default_branches:
            self._default_branches[repo] = self._json("GET", f"/repos/{repo}").get("default_branch") or "main"
        return self._default_branches[repo]

    def pr_base(self, repo: str, run: dict) -> str:
        """The branch a run's pull request targets, or "" if it can't be found."""
        for pr in run.get("pull_requests") or []:
            if (pr.get("base") or {}).get("ref"):
                return pr["base"]["ref"]
        owner = ((run.get("head_repository") or {}).get("owner") or {}).get("login")
        if not owner or not run.get("head_branch"):
            return ""
        params = {"head": f"{owner}:{run['head_branch']}", "state": "all", "per_page": 1}
        pulls = self._json("GET", f"/repos/{repo}/pulls", params=params)
        return pulls[0]["base"]["ref"] if pulls else ""

    def compare_files(self, repo: str, base: str, head: str) -> list[str]:
        """Files changed on `head` since it left `base` (GitHub lists at most 300)."""
        data = self._json("GET", f"/repos/{repo}/compare/{quote(base, safe='')}...{head}")
        return [f["filename"] for f in data.get("files") or []]

    def commit_files(self, repo: str, sha: str) -> list[str]:
        return [f["filename"] for f in self._json("GET", f"/repos/{repo}/commits/{sha}").get("files") or []]

    def failed_runs_before(self, repo: str, workflow_id: int | str, created_at: str, *, limit: int = 30) -> list[dict]:
        """Failed runs of one workflow that started earlier, newest first."""
        params = {"status": "failure", "created": f"<{created_at}", "per_page": limit}
        path = f"/repos/{repo}/actions/workflows/{workflow_id}/runs"
        return self._json("GET", path, params=params).get("workflow_runs", [])

    def prs_for_commit(self, repo: str, sha: str) -> list[int]:
        data = self._json("GET", f"/repos/{repo}/commits/{sha}/pulls")
        return [pr["number"] for pr in data if pr.get("state") == "open"]

    def upsert_comment(self, repo: str, number: int, body: str, marker: str) -> str:
        """Edit our earlier comment on the PR if there is one, so reruns don't spam."""
        existing = None
        page = 1
        while True:
            comments = self._json(
                "GET", f"/repos/{repo}/issues/{number}/comments", params={"per_page": 100, "page": page}
            )
            for comment in comments:
                if marker in (comment.get("body") or ""):
                    existing = comment
            if len(comments) < 100:
                break
            page += 1
        if existing:
            data = self._json("PATCH", f"/repos/{repo}/issues/comments/{existing['id']}", json={"body": body})
        else:
            data = self._json("POST", f"/repos/{repo}/issues/{number}/comments", json={"body": body})
        return data.get("html_url", "")
