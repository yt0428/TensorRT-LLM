# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for perf_optimize_v2.gates.hygiene."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from agent_flow.workflows.perf_optimize_v2.gates.hygiene import (
    check_upstream_drift,
    find_sibling_kernel_patterns,
    run_static_hygiene_gate,
)


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Engineer")
    _git(repo, "config", "user.email", "test@nvidia.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "tensorrt_llm" / "ops").mkdir(parents=True)
    (repo / "tensorrt_llm" / "core").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "tensorrt_llm" / "ops" / "base_op.py").write_text(
        "import os\n\nLEGACY_FLAG = os.getenv('LEGACY_EXISTING_FLAG', '0')\n\ndef existing_op(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "tensorrt_llm" / "core" / "scheduler.py").write_text(
        "def schedule(batch):\n    return batch\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-s", "-m", "initial commit")
    return repo


def test_clean_candidate_passes_all_hygiene_checks(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/clean")

    overlay = tmp_path / "candidate_overlay.yaml"
    overlay.write_text("env:\n  TRTLLM_FAST_NORM: '1'\n", encoding="utf-8")

    (repo / "tensorrt_llm" / "ops" / "fast_norm.py").write_text(
        "import os\n\n"
        "def _scale_factor(x: float) -> float:\n"
        "    return x * 2.0\n\n"
        "class FastNorm:\n"
        "    def __init__(self) -> None:\n"
        "        self.enabled = os.getenv('TRTLLM_FAST_NORM', '0') == '1'\n\n"
        "    def forward(self, x: float) -> float:\n"
        "        return _scale_factor(x) if self.enabled else x\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_fast_norm.py").write_text(
        "def test_fast_norm_behavior(tmp_path) -> None:\n"
        "    out = tmp_path / 'out.json'\n"
        "    out.write_text('{\"ok\": true}')\n"
        "    assert 'ok' in out.read_text()\n"
        "    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/fast_norm.py", "tests/test_fast_norm.py")
    _git(repo, "commit", "-s", "-m", "[None][perf] add fast norm")

    report = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=("tensorrt_llm/ops/", "tests/"),
        approval_required_paths=("tensorrt_llm/core/",),
        denied_paths=("secrets/",),
        overlay_path=overlay,
    )
    assert report.passed is True
    assert report.auto_land_allowed is True
    assert report.approval_required_paths == ()
    assert report.violations == ()
    assert report.metrics["added_test_functions"] == 1
    assert report.metrics["test_per_op_ratio"] <= 3.0


def test_gate0_upstream_drift_detects_conflict_risk(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/drift")
    (repo / "tensorrt_llm" / "ops" / "base_op.py").write_text(
        "import os\n\nLEGACY_FLAG = os.getenv('LEGACY_EXISTING_FLAG', '0')\n\ndef existing_op(x):\n    return x + 2\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/base_op.py")
    _git(repo, "commit", "-s", "-m", "candidate edits base_op")

    # Advance main on the same file to create upstream drift.
    _git(repo, "checkout", "main")
    (repo / "tensorrt_llm" / "ops" / "base_op.py").write_text(
        "import os\n\nLEGACY_FLAG = os.getenv('LEGACY_EXISTING_FLAG', '0')\n\ndef existing_op(x):\n    return x + 99\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/base_op.py")
    _git(repo, "commit", "-s", "-m", "upstream edits base_op")
    _git(repo, "checkout", "cand/drift")

    drift = check_upstream_drift(repo, "main")
    assert drift.ahead_commits_on_base == 1
    assert drift.has_conflict_risk is True
    assert drift.conflict_risk_paths == ("tensorrt_llm/ops/base_op.py",)

    report_warn = run_static_hygiene_gate(repo, base_ref="main", fail_on_drift=False)
    assert report_warn.passed is True
    assert any(
        v.rule == "upstream_drift" and v.severity == "warning" for v in report_warn.violations
    )

    report_fail = run_static_hygiene_gate(repo, base_ref="main", fail_on_drift=True)
    assert report_fail.passed is False
    assert any(v.rule == "upstream_drift" and v.severity == "error" for v in report_fail.violations)


def test_code_boundaries_denied_and_approval_required(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/boundary")

    # Touch approval-required shared core path only -> requires Gate H2, NOT auto-land.
    (repo / "tensorrt_llm" / "core" / "scheduler.py").write_text(
        "def schedule(batch):\n    return list(batch)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/core/scheduler.py")
    _git(repo, "commit", "-s", "-m", "touch shared core")

    report = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=("tensorrt_llm/ops/",),
        approval_required_paths=("tensorrt_llm/core/",),
        denied_paths=("cpp/third_party/",),
    )
    assert report.passed is True
    assert report.requires_human_approval is True
    assert report.auto_land_allowed is False
    assert report.approval_required_paths == ("tensorrt_llm/core/scheduler.py",)
    assert any(v.rule == "boundary_approval_required" for v in report.violations)

    # Touch denied path -> hard blocked.
    (repo / "cpp" / "third_party").mkdir(parents=True)
    (repo / "cpp" / "third_party" / "hack.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, "add", "cpp/third_party/hack.py")
    _git(repo, "commit", "-s", "-m", "touch denied path")

    report_denied = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=("tensorrt_llm/ops/",),
        approval_required_paths=("tensorrt_llm/core/",),
        denied_paths=("cpp/third_party/",),
    )
    assert report_denied.passed is False
    assert any(
        v.rule == "boundary_denied" and v.path == "cpp/third_party/hack.py"
        for v in report_denied.violations
    )


def test_env_discipline_hot_path_unregistered_and_temp_toggles(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/env")

    # Modify base_op.py without touching the existing LEGACY_EXISTING_FLAG line;
    # add hot-path env read + unregistered env read + temp toggle.
    (repo / "tensorrt_llm" / "ops" / "base_op.py").write_text(
        "import os\n"
        "from os import getenv as g\n\n"
        "LEGACY_FLAG = os.getenv('LEGACY_EXISTING_FLAG', '0')\n"
        "NEW_UNREG = g('UNREGISTERED_KNOB', '0')\n"
        "TEMP_SWITCH = os.environ.get('TRTLLM_TMP_AB_PATH', '0')\n\n"
        "def forward(x):\n"
        "    if 'TRTLLM_REG_FLAG' in os.environ:\n"
        "        return x * 2\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/base_op.py")
    _git(repo, "commit", "-s", "-m", "bad env usage")

    report = run_static_hygiene_gate(
        repo,
        base_ref="main",
        registered_env_vars={"TRTLLM_REG_FLAG", "TRTLLM_TMP_AB_PATH"},
        forbid_temp_toggles=True,
    )
    assert report.passed is False
    rules = {v.rule for v in report.violations}
    assert "env_in_hot_path" in rules
    assert "unregistered_env_var" in rules
    assert "forbidden_temp_toggle" in rules
    # Existing unmodified LEGACY_EXISTING_FLAG must NOT be flagged.
    assert not any("LEGACY_EXISTING_FLAG" in v.detail for v in report.violations)


def test_ast_dead_code_detection_and_allowlists(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/deadcode")

    (repo / "tensorrt_llm" / "ops" / "dead_mod.py").write_text(
        "def register(fn):\n"
        "    return fn\n\n"
        "def _unused_helper(x):\n"
        "    return x + 1\n\n"
        "def _self_recursive_only(n):\n"
        "    return _self_recursive_only(n - 1) if n > 0 else 0\n\n"
        "@register\n"
        "def _registered_hook():\n"
        "    return 42\n\n"
        "def public_entry(x):\n"
        "    def local_unused():\n"
        "        return 99\n"
        "    return x * 2\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/dead_mod.py")
    _git(repo, "commit", "-s", "-m", "add dead code samples")

    report = run_static_hygiene_gate(repo, base_ref="main")
    assert report.passed is False
    dead_details = [v.detail for v in report.violations if v.rule == "dead_code"]
    assert any("'_unused_helper'" in d for d in dead_details)
    assert any("'_self_recursive_only'" in d for d in dead_details)
    assert any("'public_entry.local_unused'" in d for d in dead_details)
    assert not any("'_registered_hook'" in d for d in dead_details)
    assert not any("'public_entry'" in d for d in dead_details)


def test_dead_code_cross_file_and_dunder_all_and_standalone_dir(tmp_path: Path) -> None:
    # Non-git directory scan with cross-file private helper reference and __all__ export.
    pkg = tmp_path / "tensorrt_llm" / "ops"
    pkg.mkdir(parents=True)
    (pkg / "helpers.py").write_text(
        "__all__ = ['_exported_private']\n\n"
        "def _exported_private():\n"
        "    return 1\n\n"
        "def _cross_file_helper(x):\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    (pkg / "caller.py").write_text(
        "from .helpers import _cross_file_helper\n\n"
        "def run(x):\n"
        "    return _cross_file_helper(x)\n",
        encoding="utf-8",
    )
    report = run_static_hygiene_gate(
        tmp_path,
        touched_paths=["tensorrt_llm/ops/helpers.py", "tensorrt_llm/ops/caller.py"],
        auto_allowed_paths=("tensorrt_llm/ops/",),
    )
    assert report.passed is True
    assert report.violations == ()


def test_anti_d27_fake_unit_tests_and_test_bloat_ratio(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/d27")

    (repo / "tensorrt_llm" / "ops" / "single_op.py").write_text(
        "def my_op(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_single_op.py").write_text(
        "import inspect\n"
        "import re\n"
        "from pathlib import Path\n\n"
        "def test_d27_read_text():\n"
        "    src = Path('tensorrt_llm/ops/single_op.py').read_text()\n"
        "    assert 'def my_op' in src\n\n"
        "def test_d27_open_regex():\n"
        "    with open('tensorrt_llm/ops/single_op.py') as fh:\n"
        "        body = fh.read()\n"
        "    matched = re.search(r'return x \\+ 1', body)\n"
        "    assert matched is not None\n\n"
        "def test_d27_inspect_source():\n"
        "    src = inspect.getsource(test_d27_open_regex)\n"
        "    assert 're.search' in src\n\n"
        "def test_real_one():\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_real_two():\n"
        "    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/single_op.py", "tests/test_single_op.py")
    _git(repo, "commit", "-s", "-m", "add d27 fake tests")

    report = run_static_hygiene_gate(repo, base_ref="main", max_test_per_op=3.0)
    assert report.passed is False
    d27_viols = [v for v in report.violations if v.rule == "anti_d27_source_assertion"]
    assert len(d27_viols) == 3
    bloat_viols = [v for v in report.violations if v.rule == "test_bloat_ratio"]
    assert len(bloat_viols) == 1
    assert report.metrics["added_test_functions"] == 5
    assert report.metrics["added_ops_or_modules"] == 1
    assert report.metrics["test_per_op_ratio"] == 5.0


def test_commit_hygiene_signoff_coauthor_symlink_placeholder_and_debug(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/dirty-commit")

    # Add placeholder, symlink, and hardcoded scratch debug comment.
    (repo / ".mcp.json").write_text("{}\n", encoding="utf-8")
    os.symlink("base_op.py", repo / "tensorrt_llm" / "ops" / "link_op.py")
    (repo / "tensorrt_llm" / "ops" / "debug_op.py").write_text(
        "# DEBUG: inspect /home/scratch.alice/worktrees/foo\n"
        "def run_debug(x):\n"
        "    breakpoint()\n"
        "    return x\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".mcp.json", "tensorrt_llm/ops/link_op.py", "tensorrt_llm/ops/debug_op.py")
    # Deliberately omit -s and include Co-authored-by.
    _git(
        repo,
        "commit",
        "-m",
        "dirty commit\n\nCo-authored-by: Bot <bot@example.com>",
    )

    report = run_static_hygiene_gate(repo, base_ref="main")
    assert report.passed is False
    rules = {v.rule for v in report.violations}
    assert "commit_missing_signoff" in rules
    assert "commit_co_authored_by" in rules
    assert "sandbox_placeholder_file" in rules
    assert "added_symlink" in rules or "commit_added_symlink" in rules
    assert "hardcoded_debug_comment" in rules


def test_find_sibling_kernel_patterns(tmp_path: Path) -> None:
    kdir = tmp_path / "cpp" / "kernels"
    kdir.mkdir(parents=True)
    (kdir / "moe_fp8.cu").write_text(
        "__global__ void moe_fp8() {\n    __syncthreads();\n}\n",
        encoding="utf-8",
    )
    (kdir / "moe_fp4.cu").write_text(
        "__global__ void moe_fp4() {\n    __syncthreads();\n    atomicAdd(ptr, 1);\n}\n",
        encoding="utf-8",
    )
    (kdir / "moe_bf16.cu").write_text(
        "__global__ void moe_bf16() {\n    return;\n}\n",
        encoding="utf-8",
    )

    matches = find_sibling_kernel_patterns(
        tmp_path,
        pattern_hints=[r"__syncthreads", r"atomicAdd"],
        exclude_files=["cpp/kernels/moe_fp8.cu"],
    )
    assert len(matches) == 2
    assert all(m.path == "cpp/kernels/moe_fp4.cu" for m in matches)
    assert {m.pattern for m in matches} == {r"__syncthreads", r"atomicAdd"}
