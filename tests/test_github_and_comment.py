import json

import httpx
import pytest

from ci_triage.comment import MARKER, render_comment
from ci_triage.github import GitHub, GitHubError
from ci_triage.result import TriageResult
from ci_triage.schema import Triage


def make_gh(handler):
    client = httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(handler))
    return GitHub(token="test", client=client)


def test_upsert_comment_edits_existing_comment():
    sent = []

    def handler(request):
        if request.method == "GET" and request.url.path == "/repos/o/r/issues/5/comments":
            return httpx.Response(200, json=[{"id": 1, "body": "lgtm"}, {"id": 2, "body": f"{MARKER}\nold"}])
        if request.method == "PATCH" and request.url.path == "/repos/o/r/issues/comments/2":
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"html_url": "https://github.com/o/r/pull/5#issuecomment-2"})
        return httpx.Response(404)

    url = make_gh(handler).upsert_comment("o/r", 5, f"{MARKER}\nnew", MARKER)
    assert url.endswith("issuecomment-2")
    assert sent == [{"body": f"{MARKER}\nnew"}]


def test_upsert_comment_creates_when_missing():
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path == "/repos/o/r/issues/7/comments":
            return httpx.Response(201, json={"html_url": "https://github.com/o/r/pull/7#issuecomment-9"})
        return httpx.Response(404)

    assert make_gh(handler).upsert_comment("o/r", 7, "body", MARKER).endswith("issuecomment-9")


def test_job_log_follows_redirect_and_handles_expired():
    def handler(request):
        if request.url.path == "/repos/o/r/actions/jobs/1/logs":
            return httpx.Response(302, headers={"Location": "https://logs.example.com/1.txt"})
        if request.url.host == "logs.example.com":
            return httpx.Response(200, text="line 1\nline 2")
        if request.url.path == "/repos/o/r/actions/jobs/2/logs":
            return httpx.Response(410)
        return httpx.Response(404)

    client = httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(handler),
                          follow_redirects=True)
    gh = GitHub(token="test", client=client)
    assert gh.job_log("o/r", 1) == "line 1\nline 2"
    assert gh.job_log("o/r", 2) is None


def test_attempt_jobs_paginates():
    def handler(request):
        page = int(request.url.params["page"])
        count = 100 if page == 1 else 3
        return httpx.Response(200, json={"jobs": [{"id": page * 1000 + i} for i in range(count)]})

    assert len(make_gh(handler).attempt_jobs("o/r", 1, 1)) == 103


def test_comment_escapes_model_text():
    triage = Triage(
        category="flaky",
        confidence=0.72,
        error_signature="timeout | in `test_upload`",
        summary="Ping @admin and see [this](https://evil.example) <script>",
        suggested_action="Rerun.",
        failing_test="tests/test_upload.py::test_big",
    )
    body = render_comment(
        [
            {"job_name": "test (3.12)", "job_url": "https://github.com/o/r/actions/runs/1/job/2",
             "result": TriageResult(triage=triage, latency_ms=10)},
            {"job_name": "e2e", "job_url": "", "result": TriageResult(triage=None, latency_ms=10, error="timeout")},
        ],
        model="qwen3.5:4b",
        run_url="https://github.com/o/r/actions/runs/1",
    )
    assert body.startswith(MARKER)
    assert "🔁 Flaky" in body and "72%" in body
    assert "@admin" not in body
    assert "[this](https://evil.example)" not in body  # brackets escaped, so no link renders
    assert "\\[this\\]" in body
    assert "<script>" not in body
    assert "timeout \\| in 'test_upload'" in body
    assert "⚠️ Not classified" in body


def test_attempt_jobs_uses_smaller_pages_when_github_times_out():
    sizes = []

    def handler(request):
        size, page = int(request.url.params["per_page"]), int(request.url.params["page"])
        sizes.append(size)
        if size == 100:
            return httpx.Response(502, json={"message": "Server Error"})
        return httpx.Response(200, json={"jobs": [{"id": i} for i in range(40)][(page - 1) * size : page * size]})

    assert len(make_gh(handler).attempt_jobs("o/r", 1, 2)) == 40
    assert sizes == [100, 30, 30]


def test_network_errors_retry_reads_but_not_writes(monkeypatch):
    monkeypatch.setattr("ci_triage.github.time.sleep", lambda _s: None)
    calls = []

    def handler(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("slow", request=request)

    gh = make_gh(handler)
    with pytest.raises(GitHubError) as caught:
        gh.get_run("o/r", 1)
    assert caught.value.transient and calls == ["GET"] * 3
    calls.clear()
    with pytest.raises(GitHubError):
        gh._json("POST", "/repos/o/r/issues/1/comments", json={})
    assert calls == ["POST"]
