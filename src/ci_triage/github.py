"""Thin GitHub REST client: only the endpoints this project needs."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import httpx

API_URL = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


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

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        response = None
        for attempt in range(3):
            response = self.http.request(method, path, **kwargs)
            if response.status_code in (403, 429) and response.headers.get("x-ratelimit-remaining") == "0":
                reset = int(response.headers.get("x-ratelimit-reset", "0"))
                time.sleep(max(1, min(900, reset - int(time.time()) + 1)))
                continue
            if response.status_code >= 500 and attempt < 2:
                time.sleep(2**attempt)
                continue
            break
        if self.pause:
            time.sleep(self.pause)
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._request(method, path, **kwargs)
        if response.status_code >= 400:
            raise GitHubError(f"{method} {path} -> {response.status_code}: {response.text[:300]}")
        return response.json()

    def list_runs(self, repo: str, *, page: int = 1, per_page: int = 100, status: Optional[str] = None) -> list[dict]:
        params: dict[str, Any] = {"page": page, "per_page": per_page}
        if status:
            params["status"] = status
        return self._json("GET", f"/repos/{repo}/actions/runs", params=params).get("workflow_runs", [])

    def get_run(self, repo: str, run_id: int | str) -> dict:
        return self._json("GET", f"/repos/{repo}/actions/runs/{run_id}")

    def attempt_jobs(self, repo: str, run_id: int | str, attempt: int) -> list[dict]:
        jobs: list[dict] = []
        page = 1
        while True:
            data = self._json(
                "GET",
                f"/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs",
                params={"per_page": 100, "page": page},
            )
            batch = data.get("jobs", [])
            jobs.extend(batch)
            if len(batch) < 100:
                return jobs
            page += 1

    def job_log(self, repo: str, job_id: int | str) -> Optional[str]:
        """Plain-text job log, or None if it has expired or is not visible."""
        response = self._request("GET", f"/repos/{repo}/actions/jobs/{job_id}/logs")
        if response.status_code in (404, 410):
            return None
        if response.status_code >= 400:
            raise GitHubError(f"job log {job_id} -> {response.status_code}: {response.text[:300]}")
        return response.text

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
