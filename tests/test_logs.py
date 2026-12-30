import pytest

from ci_triage.logs import clean_lines, drop_script_echo, extract_failure, find_failing_test, first_error_line, is_error_line, redact


def gh_log(lines):
    return "\n".join(f"2026-12-20T10:00:{i % 60:02d}.0000000Z {line}" for i, line in enumerate(lines))


def test_clean_lines_strips_timestamps_and_ansi():
    raw = "\ufeff2026-12-20T10:00:00.1234567Z \x1b[31mFAILED\x1b[0m tests/a.py::test_x"
    assert clean_lines(raw) == ["FAILED tests/a.py::test_x"]


def test_extract_keeps_the_failure_and_drops_install_noise():
    lines = (
        ["##[group]Run npm ci", "npm ci", "##[endgroup]"]
        + [f"added package number {i}" for i in range(500)]
        + ["##[group]Run pytest -q", "pytest -q", "##[endgroup]"]
        + [f"tests/test_{i}.py PASSED" for i in range(300)]
        + [
            "E       assert 25.0 == 22.5",
            "tests/test_cart.py:42: AssertionError",
            "FAILED tests/test_cart.py::test_total - assert 25.0 == 22.5",
            "##[error]Process completed with exit code 1.",
        ]
    )
    excerpt = extract_failure(gh_log(lines))
    assert "AssertionError" in excerpt.text
    assert "added package number 10" not in excerpt.text
    assert "[error] Process completed" in excerpt.text
    assert "##[endgroup]" not in excerpt.text
    assert excerpt.step == "Run pytest -q"
    assert excerpt.total_lines == len(lines)


def test_extract_fits_the_budget():
    lines = []
    for block in range(60):
        lines += [f"filler {block}-{i} " + "x" * 80 for i in range(40)]
        lines.append(f"ERROR something broke in block {block}")
    excerpt = extract_failure(gh_log(lines), max_chars=2000)
    assert len(excerpt.text) <= 2000
    assert excerpt.truncated
    assert "block 59" in excerpt.text  # the end of the log survives


def test_extract_handles_empty_log():
    excerpt = extract_failure("")
    assert excerpt.text == ""
    assert excerpt.step == ""


def test_find_failing_test_formats():
    assert find_failing_test("FAILED tests/test_cart.py::test_total - assert 1 == 2") == "tests/test_cart.py::test_total"
    assert find_failing_test("--- FAIL: TestWorkerPool_DrainsQueue (2.00s)") == "TestWorkerPool_DrainsQueue"
    assert find_failing_test("CartTest > totalWithCoupon() FAILED") == "CartTest > totalWithCoupon()"
    maven = "[ERROR] com.acme.CartTest.total -- Time elapsed: 0.02 s <<< FAILURE!"
    assert find_failing_test(maven) == "com.acme.CartTest.total"
    assert find_failing_test("  ● Console\n  ● Cart › applies coupon") == "Cart › applies coupon"
    assert find_failing_test("nothing here") == ""


def test_first_error_line_skips_generic_exit():
    text = "[error] Process completed with exit code 1.\nE       assert 25.0 == 22.5"
    assert first_error_line(text) == "E       assert 25.0 == 22.5"
    assert first_error_line("[error] Process completed with exit code 2.") == "[error] Process completed with exit code 2."


def test_redact_masks_tokens():
    text = (
        "push with ghp_" + "a" * 36 + "\n"
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456\n"
        "DB password=hunter2 user=admin\n"
        "aws AKIAABCDEFGHIJKLMNOP"
    )
    out = redact(text)
    assert "ghp_" not in out
    assert "abcdefghijklmnop" not in out
    assert "hunter2" not in out and "password=[REDACTED]" in out
    assert "AKIA" not in out
    assert "user=admin" in out


def test_script_echo_is_not_mistaken_for_an_error():
    lines = [
        "##[group]Run ./check.sh",
        '\x1b[36;1mif ! ./check.sh; then echo "::error::check failed"; exit 1; fi\x1b[0m',
        "shell: /usr/bin/bash -e {0}",
        "##[endgroup]",
        "\x1b[36;1mERROR: coloured tool output\x1b[0m",
        "##[error]Process completed with exit code 1.",
    ]
    excerpt = extract_failure(gh_log(lines))
    assert "check failed" not in excerpt.text
    assert first_error_line(excerpt.text) == "ERROR: coloured tool output"
    assert excerpt.step == "Run ./check.sh"
    assert excerpt.total_lines == len(lines)


def test_drop_script_echo_keeps_colour_outside_run_headers():
    raw = gh_log(["##[group]Fetching", "\x1b[36;1mERROR: real output\x1b[0m", "##[endgroup]"])
    assert drop_script_echo(raw) == raw


@pytest.mark.parametrize(
    "line",
    [
        "test error::internal_error ... ok",
        "test bad_config::fatal: ... ignored",
        "        PASS [   0.007s] (12/99) uv-auth tests::ERROR",
        "--- PASS: TestERROR (0.00s)",
        "tests/test_a.py::test_x[ValueError: bad] PASSED [ 10%]",
        "2026-12-24T17:16:17.882767Z TRACE error: no such file",
        "DEBUG fatal: probing optional path",
    ],
)
def test_passing_and_debug_lines_are_not_errors(line):
    assert not is_error_line(line)


@pytest.mark.parametrize(
    "line",
    [
        "Run mypy for providers..................................Failed",
        "test error::internal_error ... FAILED",
        "tests/test_a.py::test_x FAILED [ 10%]",
        "##[error]Process completed with exit code 1.",
        "[ERROR] /src/Debug.java:[3,36] cannot find symbol",
    ],
)
def test_failures_are_errors(line):
    assert is_error_line(line)


def test_failed_hook_reaches_the_excerpt():
    noise = [f"2026-12-24T17:16:17.{i:06d}Z TRACE Failed to read hook {i}: error: missing" for i in range(400)]
    passed = [f"check {i}........Passed" for i in range(100)]
    raw = "\n".join([*passed, "Run mypy.........Failed", "- hook id: mypy", *noise, "##[error]Process completed with exit code 1."])
    excerpt = extract_failure(raw)
    assert "Run mypy.........Failed" in excerpt.text
    assert excerpt.error_lines[0] == "Run mypy.........Failed"


def test_expected_errors_in_passing_tests_do_not_hide_the_failure():
    noise = []
    for i in range(200):
        noise += [f"2026-12-23 20:58:{i % 60:02d},992 ERROR [io.app.Handler] request {i} failed as the test expects", *["at x"] * 30]
    raw = "\n".join(
        [*noise[:3000], "[ERROR] org.x.FooTest.bar -- Time elapsed: 0.1 s <<< FAILURE!", "expected: <1> but was: <0>",
         *noise[3000:], *["[INFO] done"] * 60]
    )
    excerpt = extract_failure(raw)
    assert "org.x.FooTest.bar" in excerpt.text and "expected: <1> but was: <0>" in excerpt.text
    assert len(excerpt.text) <= 12_000
