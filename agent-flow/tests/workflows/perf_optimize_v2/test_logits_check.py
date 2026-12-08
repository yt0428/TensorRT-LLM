# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.gates.logits_check."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agent_flow.workflows.perf_optimize_v2.gates.logits_check import (
    DEFAULT_LONG_PROMPTS,
    DEFAULT_MEDIUM_PROMPTS,
    DEFAULT_PROMPTS,
    DEFAULT_SHORT_PROMPTS,
    LogitsSample,
    collect_openai_logprobs,
    compute_topk_kl_divergence,
    evaluate_logits_check,
    load_logits_samples,
    main,
    save_logits_samples,
)


def test_zero_torch_dependency() -> None:
    code = (
        "import sys; "
        "import agent_flow.workflows.perf_optimize_v2.gates.logits_check; "
        "assert 'torch' not in sys.modules, 'logits_check must not import torch'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_identical_distributions_zero_kl() -> None:
    dist = {" Paris": -0.05, " Lyon": -3.4, " Marseille": -4.8, " Nice": -5.9, " Lille": -6.5}
    metrics = compute_topk_kl_divergence(dist, dist)
    assert metrics.valid is True
    assert metrics.forward_kl == pytest.approx(0.0, abs=1e-12)
    assert metrics.reverse_kl == pytest.approx(0.0, abs=1e-12)
    assert metrics.symmetric_kl == pytest.approx(0.0, abs=1e-12)
    assert metrics.max_abs_diff == pytest.approx(0.0, abs=1e-12)
    assert metrics.top1_match is True
    assert metrics.exact_top1_match is True
    assert metrics.control_top1 == " Paris"
    assert metrics.candidate_top1 == " Paris"


def test_analytical_kl_exact_formula() -> None:
    # P = (0.75, 0.25), Q = (0.5, 0.5)
    ctrl = {"A": math.log(0.75), "B": math.log(0.25)}
    cand = {"A": math.log(0.50), "B": math.log(0.50)}
    metrics = compute_topk_kl_divergence(ctrl, cand)

    expected_fwd = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
    expected_rev = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    expected_sym = 0.5 * (expected_fwd + expected_rev)

    assert metrics.forward_kl == pytest.approx(expected_fwd, rel=1e-9, abs=1e-12)
    assert metrics.reverse_kl == pytest.approx(expected_rev, rel=1e-9, abs=1e-12)
    assert metrics.symmetric_kl == pytest.approx(expected_sym, rel=1e-9, abs=1e-12)
    assert metrics.max_abs_diff == pytest.approx(abs(math.log(0.25) - math.log(0.5)), rel=1e-9)


def test_minor_quantization_drift_passes() -> None:
    control = [
        LogitsSample(
            prompt_id=f"p{i}",
            tokens=(" Paris",),
            top_logprobs=({" Paris": -0.08, " France": -3.1, " Lyon": -4.2, " Rome": -5.5},),
        )
        for i in range(10)
    ]
    candidate = [
        LogitsSample(
            prompt_id=f"p{i}",
            tokens=(" Paris",),
            top_logprobs=({" Paris": -0.10, " France": -3.02, " Lyon": -4.15, " Rome": -5.60},),
        )
        for i in range(10)
    ]
    result = evaluate_logits_check(
        control,
        candidate,
        max_mean_kl=0.05,
        max_p99_kl=0.20,
        min_top1_match_rate=0.95,
    )
    assert result.passed is True
    assert result.mean_kl < 0.005
    assert result.max_kl < 0.01
    assert result.top1_match_rate == pytest.approx(1.0)
    assert len(result.per_prompt) == 10
    assert result.reason.startswith("PASS:")


def test_disjoint_wrong_tokens_and_uniform_control_intercepted() -> None:
    """Even if control is uniform, completely disjoint candidate top-k MUST produce huge KL."""
    ctrl = {"A": -0.693147, "B": -0.693147}
    cand = {"X": -0.02, "Y": -4.5}
    metrics = compute_topk_kl_divergence(ctrl, cand, floor_logprob=-30.0)
    assert metrics.valid is True
    assert metrics.forward_kl > 20.0
    assert metrics.symmetric_kl > 20.0
    assert metrics.top1_match is False

    res = evaluate_logits_check(
        [LogitsSample("p0", ("A",), (ctrl,))],
        [LogitsSample("p0", ("X",), (cand,))],
    )
    assert res.passed is False
    assert res.mean_kl > 20.0
    assert res.top1_match_rate == 0.0
    assert "FAIL:" in res.reason


@pytest.mark.parametrize(
    "bad_cand",
    [
        {" Paris": float("nan"), " Lyon": -3.0},
        {" Paris": float("inf"), " Lyon": -3.0},
        {" Paris": float("-inf"), " Lyon": -3.0},
        {},
    ],
)
def test_numerical_collapse_nan_inf_empty_rejected(bad_cand: dict[str, float]) -> None:
    ctrl = {" Paris": -0.05, " Lyon": -3.4}
    step = compute_topk_kl_divergence(ctrl, bad_cand)
    assert step.valid is False
    assert math.isinf(step.forward_kl)
    assert step.top1_match is False

    res = evaluate_logits_check(
        [LogitsSample("p0", (" Paris",), (ctrl,))],
        [LogitsSample("p0", (" Paris",), (bad_cand,))],
    )
    assert res.passed is False
    assert math.isinf(res.mean_kl)
    # JSON serialization remains strictly valid (no raw NaN/Infinity).
    encoded = json.dumps(res.to_dict(), allow_nan=False)
    assert '"passed": false' in encoded


def test_wrong_argmax_token_flip_and_tie_margin_behavior() -> None:
    # Close probabilities but argmax flips from A to B.
    ctrl = {"A": -0.65, "B": -0.75}
    cand = {"B": -0.65, "A": -0.75}

    strict = compute_topk_kl_divergence(ctrl, cand, tie_margin=0.0)
    assert strict.exact_top1_match is False
    assert strict.top1_match is False

    lenient = compute_topk_kl_divergence(ctrl, cand, tie_margin=0.15)
    assert lenient.exact_top1_match is False
    assert lenient.top1_match is True

    # Under default strict policy (min_top1_match_rate=0.95), flipped token fails.
    res = evaluate_logits_check(
        [LogitsSample("p0", ("A",), (ctrl,))],
        [LogitsSample("p0", ("B",), (cand,))],
    )
    assert res.passed is False
    assert "top1_match_rate" in res.reason


def test_p99_tail_kl_catches_single_corrupted_prompt() -> None:
    good = {"A": -0.05, "B": -3.2}
    bad = {"A": -1.8, "B": -0.2}
    controls = [LogitsSample(f"p{i}", ("A",), (good,)) for i in range(20)]
    candidates = [LogitsSample(f"p{i}", ("A",), (good,)) for i in range(19)] + [
        LogitsSample("p19", ("B",), (bad,))
    ]
    res = evaluate_logits_check(
        controls,
        candidates,
        max_mean_kl=0.5,  # generous mean_kl so p99_kl is the decisive guard
        max_p99_kl=0.20,
        min_top1_match_rate=0.90,
    )
    assert res.passed is False
    assert "p99_kl" in res.reason


def test_collect_openai_logprobs_local_mock_http_and_cli(tmp_path: Path) -> None:
    """Test live HTTP collection against a local mock OpenAI /v1/completions server."""
    mode = {"corrupt": False}

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = str(req_body.get("prompt", ""))
            if mode["corrupt"]:
                top = {" BROKEN": -0.01, " GARBAGE": -5.0}
                tok = " BROKEN"
            elif "France" in prompt:
                top = {" Paris": -0.04, " Lyon": -3.8, " Nice": -5.1}
                tok = " Paris"
            else:
                top = {" Au": -0.06, " Ag": -3.2, " Fe": -4.5}
                tok = " Au"

            resp = {
                "id": "cmpl-mock",
                "object": "text_completion",
                "model": req_body.get("model"),
                "choices": [
                    {
                        "text": tok,
                        "index": 0,
                        "logprobs": {
                            "tokens": [tok],
                            "token_logprobs": [top[tok]],
                            "top_logprobs": [top],
                        },
                    }
                ],
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        prompts = {
            "short_france": "The capital of France is",
            "short_gold": "The chemical symbol for gold is",
        }
        control = collect_openai_logprobs(
            base_url,
            "mistral-large-4",
            prompts,
            top_logprobs=3,
            max_tokens=1,
        )
        assert len(control) == 2
        assert control[0].prompt_id == "short_france"
        assert control[0].tokens == (" Paris",)
        assert " Paris" in control[0].top_logprobs[0]

        # Save + reload round-trip
        ctrl_path = tmp_path / "control.json"
        save_logits_samples(ctrl_path, control)
        reloaded = load_logits_samples(ctrl_path)
        assert reloaded == control

        # CLI record-control + pass check + corrupted fail check
        prompts_file = tmp_path / "prompts.json"
        prompts_file.write_text(json.dumps(prompts), encoding="utf-8")
        cli_ctrl = tmp_path / "cli_control.json"
        rc_rec = main(
            [
                "--base-url",
                base_url,
                "--model",
                "mistral-large-4",
                "--out-dir",
                str(tmp_path / "out_rec"),
                "--prompts-file",
                str(prompts_file),
                "--record-control",
                str(cli_ctrl),
            ]
        )
        assert rc_rec == 0
        assert cli_ctrl.is_file()

        rc_pass = main(
            [
                "--base-url",
                base_url,
                "--model",
                "mistral-large-4",
                "--out-dir",
                str(tmp_path / "out_pass"),
                "--prompts-file",
                str(prompts_file),
                "--control",
                str(cli_ctrl),
            ]
        )
        assert rc_pass == 0
        report_pass = json.loads(
            (tmp_path / "out_pass" / "l1_logits_check.json").read_text(encoding="utf-8")
        )
        assert report_pass["passed"] is True
        assert report_pass["mean_kl"] == 0.0

        # Flip mock server into corrupted mode -> CLI returns 1 and marks passed=False.
        mode["corrupt"] = True
        rc_fail = main(
            [
                "--base-url",
                base_url,
                "--model",
                "mistral-large-4",
                "--out-dir",
                str(tmp_path / "out_fail"),
                "--prompts-file",
                str(prompts_file),
                "--control",
                str(cli_ctrl),
            ]
        )
        assert rc_fail == 1
        report_fail = json.loads(
            (tmp_path / "out_fail" / "l1_logits_check.json").read_text(encoding="utf-8")
        )
        assert report_fail["passed"] is False
    finally:
        server.shutdown()
        server.server_close()

    # Verify default prompt suite covers short / medium / long tiers.
    assert len(DEFAULT_SHORT_PROMPTS) >= 4
    assert len(DEFAULT_MEDIUM_PROMPTS) >= 2
    assert len(DEFAULT_LONG_PROMPTS) >= 2
    assert len(DEFAULT_PROMPTS) == (
        len(DEFAULT_SHORT_PROMPTS) + len(DEFAULT_MEDIUM_PROMPTS) + len(DEFAULT_LONG_PROMPTS)
    )
