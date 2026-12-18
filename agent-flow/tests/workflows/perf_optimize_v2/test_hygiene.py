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
from agent_flow.workflows.perf_optimize_v2.spec.task_schema import CodePolicySpec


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
        "from tensorrt_llm.ops.fast_norm import FastNorm\n\n"
        "def test_fast_norm_behavior(tmp_path) -> None:\n"
        "    out = tmp_path / 'out.json'\n"
        "    out.write_text('{\"ok\": true}')\n"
        "    assert 'ok' in out.read_text()\n"
        "    assert FastNorm().forward(2.0) in (2.0, 4.0)\n",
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
        "__all__ = ['exported_public_entry']\n\n"
        "def register(fn):\n"
        "    return fn\n\n"
        "def _unused_helper(x):\n"
        "    return x + 1\n\n"
        "def _self_recursive_only(n):\n"
        "    return _self_recursive_only(n - 1) if n > 0 else 0\n\n"
        "@register\n"
        "def _registered_hook():\n"
        "    return 42\n\n"
        "def exported_public_entry(x):\n"
        "    def local_unused():\n"
        "        return 99\n"
        "    return x * 2\n\n"
        "def dead_public_kernel(x):\n"
        "    return x * 3\n\n"
        "class DeadPublicHelper:\n"
        "    pass\n\n"
        "def main():\n"
        "    return 0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/dead_mod.py")
    _git(repo, "commit", "-s", "-m", "add dead code samples")

    report = run_static_hygiene_gate(repo, base_ref="main")
    assert report.passed is False
    dead_viols = [v for v in report.violations if v.rule == "dead_code"]
    dead_errors = [v.detail for v in dead_viols if v.severity == "error"]
    dead_warnings = [v.detail for v in dead_viols if v.severity == "warning"]

    assert any("'_unused_helper'" in d for d in dead_errors)
    assert any("'_self_recursive_only'" in d for d in dead_errors)
    assert any("'exported_public_entry.local_unused'" in d for d in dead_errors)
    assert any("'dead_public_kernel'" in d for d in dead_warnings)
    assert any("'DeadPublicHelper'" in d for d in dead_warnings)

    all_dead = [v.detail for v in dead_viols]
    assert not any("'_registered_hook'" in d for d in all_dead)
    assert not any("'exported_public_entry'" in d for d in all_dead)
    assert not any("'main'" in d for d in all_dead)
    assert not any("'register'" in d for d in all_dead)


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
        "__all__ = ['run']\n\n"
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


def test_source_text_assertion_fake_unit_tests_and_test_bloat_ratio(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/source-text-tests")

    (repo / "tensorrt_llm" / "ops" / "single_op.py").write_text(
        "def my_op(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_single_op.py").write_text(
        "import inspect\n"
        "import re\n"
        "from pathlib import Path\n\n"
        "def test_src_read_text():\n"
        "    src = Path('tensorrt_llm/ops/single_op.py').read_text()\n"
        "    assert 'def my_op' in src\n\n"
        "def test_src_open_regex():\n"
        "    with open('tensorrt_llm/ops/single_op.py') as fh:\n"
        "        body = fh.read()\n"
        "    matched = re.search(r'return x \\+ 1', body)\n"
        "    assert matched is not None\n\n"
        "def test_src_inspect_source():\n"
        "    src = inspect.getsource(test_src_open_regex)\n"
        "    assert 're.search' in src\n\n"
        "def test_real_one():\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_real_two():\n"
        "    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/single_op.py", "tests/test_single_op.py")
    _git(repo, "commit", "-s", "-m", "add source-text assertion fake tests")

    report = run_static_hygiene_gate(repo, base_ref="main", max_test_per_op=3.0)
    assert report.passed is False
    src_viols = [v for v in report.violations if v.rule == "source_text_assertion_test"]
    assert len(src_viols) == 3
    assert all("D27" not in v.detail for v in src_viols)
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
        "# DEBUG: inspect /home/user/scratch/worktrees/foo\n"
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


def test_boundary_precedence_matches_code_policy_spec(tmp_path: Path) -> None:
    policy = CodePolicySpec(
        denied_paths=("tensorrt_llm/_torch/secret/",),
        approval_required_paths=("tensorrt_llm/_torch/",),
        auto_allowed_paths=(
            "tensorrt_llm/_torch/modeling/my_model/",
            "tensorrt_llm/_torch/secret/allowed_sub/",
            "tensorrt_llm/ops/",
        ),
    )

    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/precedence")

    # 1. Path matching BOTH approval_required_paths and a longer auto_allowed_paths:
    #    denied > approval_required > auto_allowed must classify as approval_required.
    approval_rel = "tensorrt_llm/_torch/modeling/my_model/layer.py"
    assert policy.classify_path(approval_rel) == "approval_required"
    (repo / approval_rel).parent.mkdir(parents=True)
    (repo / approval_rel).write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", approval_rel)
    _git(repo, "commit", "-s", "-m", "touch overlapping approval and auto path")

    report_approval = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=policy.auto_allowed_paths,
        approval_required_paths=policy.approval_required_paths,
        denied_paths=policy.denied_paths,
    )
    assert report_approval.passed is True
    assert report_approval.requires_human_approval is True
    assert report_approval.auto_land_allowed is False
    assert report_approval.approval_required_paths == (approval_rel,)
    assert any(
        v.rule == "boundary_approval_required" and v.path == approval_rel
        for v in report_approval.violations
    )

    # 2. Path matching BOTH denied_paths and a longer auto_allowed_paths -> denied wins!
    denied_rel = "tensorrt_llm/_torch/secret/allowed_sub/key.py"
    assert policy.classify_path(denied_rel) == "denied"
    (repo / denied_rel).parent.mkdir(parents=True)
    (repo / denied_rel).write_text("SECRET = 1\n", encoding="utf-8")
    _git(repo, "add", denied_rel)
    _git(repo, "commit", "-s", "-m", "touch overlapping denied and auto path")

    report_denied = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=policy.auto_allowed_paths,
        approval_required_paths=policy.approval_required_paths,
        denied_paths=policy.denied_paths,
    )
    assert report_denied.passed is False
    assert any(
        v.rule == "boundary_denied" and v.path == denied_rel for v in report_denied.violations
    )


def test_source_text_assertion_hardened_read_bytes_tokenize_linecache_and_fixture_safety(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/source-text-hardened")

    (repo / "tensorrt_llm" / "ops" / "kernel_op.py").write_text(
        "__all__ = ['kernel_op']\n\ndef kernel_op(x):\n    return x * 2\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_kernel_op_source_text.py").write_text(
        "import inspect\n"
        "from inspect import getsource as gs\n"
        "import linecache\n"
        "import re\n"
        "import tokenize\n"
        "from tokenize import open as tok_open\n"
        "from pathlib import Path\n\n"
        "def test_src_read_bytes_decode():\n"
        "    text = Path('tensorrt_llm/ops/kernel_op.py').read_bytes().decode('utf-8')\n"
        "    assert 'def kernel_op' in text\n\n"
        "def test_src_read_bytes_raw():\n"
        "    raw = Path('tensorrt_llm/ops/kernel_op.py').read_bytes()\n"
        "    assert b'def kernel_op' in raw\n\n"
        "def test_src_tokenize_open_with():\n"
        "    with tokenize.open('tensorrt_llm/ops/kernel_op.py') as fh:\n"
        "        body = fh.read()\n"
        "    assert 'return x * 2' in body\n\n"
        "def test_src_tokenize_open_alias_regex():\n"
        "    assert re.search(r'kernel_op', tok_open('tensorrt_llm/ops/kernel_op.py').read())\n\n"
        "def test_src_linecache_any():\n"
        "    lines = linecache.getlines('tensorrt_llm/ops/kernel_op.py')\n"
        "    assert any('def kernel_op' in line for line in lines)\n\n"
        "def test_src_inspect_alias_regex():\n"
        "    assert re.search(r'x \\* 2', gs(test_src_read_bytes_raw))\n\n"
        "def test_src_inspect_getsourcelines():\n"
        "    lines, _ = inspect.getsourcelines(test_src_read_bytes_raw)\n"
        "    assert any('read_bytes' in line for line in lines)\n\n"
        "def test_src_fixture_with_source_suffix(repo_root):\n"
        "    ops_dir = repo_root / 'tensorrt_llm' / 'ops'\n"
        "    assert 'kernel_op' in (ops_dir / 'kernel_op.py').read_text()\n\n"
        "def test_legit_custom_fixture_data(custom_workspace):\n"
        "    sub = custom_workspace / 'reports'\n"
        "    assert 'ok' in (sub / 'summary').read_text()\n\n"
        "def test_legit_written_file(artifact_file):\n"
        "    artifact_file.write_text('hello')\n"
        "    assert 'hello' in artifact_file.read_text()\n\n"
        "def test_legit_tmp_generated_py(tmp_path):\n"
        "    gen = tmp_path / 'generated.py'\n"
        "    gen.write_text('X = 1\\n')\n"
        "    assert 'X = 1' in gen.read_text()\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/kernel_op.py", "tests/test_kernel_op_source_text.py")
    _git(repo, "commit", "-s", "-m", "test hardened source-text assertion patterns")

    report = run_static_hygiene_gate(repo, base_ref="main", max_test_per_op=20.0)
    assert report.passed is False
    src_viols = [v for v in report.violations if v.rule == "source_text_assertion_test"]
    flagged_tests = {v.detail.split("'")[1] for v in src_viols}
    assert flagged_tests == {
        "test_src_read_bytes_decode",
        "test_src_read_bytes_raw",
        "test_src_tokenize_open_with",
        "test_src_tokenize_open_alias_regex",
        "test_src_linecache_any",
        "test_src_inspect_alias_regex",
        "test_src_inspect_getsourcelines",
        "test_src_fixture_with_source_suffix",
    }


def test_site_env_vars_and_standard_distributed_env_whitelist(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/site-env")

    (repo / "tensorrt_llm" / "ops" / "site_aware.py").write_text(
        "__all__ = ['SiteAwareOp']\n\n"
        "import os\n\n"
        "class SiteAwareOp:\n"
        "    def __init__(self) -> None:\n"
        "        self.cache = os.getenv('SITE_AUTOTUNER_DIR', '')\n"
        "        self.rank = os.environ.get('RANK', '0')\n"
        "        self.world = os.environ.get('WORLD_SIZE', '1')\n"
        "        self.local_rank = os.getenv('LOCAL_RANK', '0')\n"
        "        self.devs = os.getenv('CUDA_VISIBLE_DEVICES', '')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/site_aware.py")
    _git(repo, "commit", "-s", "-m", "read site and distributed env vars at init")

    # Without site_env_vars, SITE_AUTOTUNER_DIR fails, but standard distributed vars are allowed.
    report_missing = run_static_hygiene_gate(repo, base_ref="main")
    assert report_missing.passed is False
    unreg = [v for v in report_missing.violations if v.rule == "unregistered_env_var"]
    assert len(unreg) == 1
    assert "SITE_AUTOTUNER_DIR" in unreg[0].detail

    # With site_env_vars supplied (works for both sequence and mapping), all checks pass cleanly.
    report_ok = run_static_hygiene_gate(
        repo,
        base_ref="main",
        site_env_vars={"SITE_AUTOTUNER_DIR": "/opt/cache"},
    )
    assert report_ok.passed is True
    assert report_ok.violations == ()

    # Reading a site_env_vars variable inside hot-path forward() must STILL trigger env_in_hot_path.
    (repo / "tensorrt_llm" / "ops" / "site_aware.py").write_text(
        "__all__ = ['SiteAwareOp']\n\n"
        "import os\n\n"
        "class SiteAwareOp:\n"
        "    def forward(self, x):\n"
        "        return os.getenv('SITE_AUTOTUNER_DIR', '') or x\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/site_aware.py")
    _git(repo, "commit", "-s", "-m", "read site env in hot path")
    report_hot = run_static_hygiene_gate(
        repo,
        base_ref="main",
        site_env_vars=("SITE_AUTOTUNER_DIR",),
    )
    assert report_hot.passed is False
    assert any(v.rule == "env_in_hot_path" for v in report_hot.violations)


def test_public_dead_code_strict_mode_and_exemptions(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/public-dead")

    (repo / "tensorrt_llm" / "ops" / "public_dead.py").write_text(
        "__all__ = ['exported_api']\n\n"
        "import pytest\n\n"
        "def exported_api():\n"
        "    return used_helper()\n\n"
        "def used_helper():\n"
        "    return 1\n\n"
        "def main():\n"
        "    return 0\n\n"
        "def test_inline_helper():\n"
        "    return True\n\n"
        "@pytest.mark.parametrize('x', [1])\n"
        "def decorated_entry(x):\n"
        "    return x\n\n"
        "def orphan_public_fn(x):\n"
        "    return x + 1\n\n"
        "class OrphanPublicClass:\n"
        "    def compute(self, x):\n"
        "        return x\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tensorrt_llm/ops/public_dead.py")
    _git(repo, "commit", "-s", "-m", "add public helpers and orphans")

    # Default mode reports public dead code as warnings without hiding them.
    report_warn = run_static_hygiene_gate(repo, base_ref="main")
    assert report_warn.passed is True
    pub_viols = [v for v in report_warn.violations if v.rule == "dead_code"]
    assert len(pub_viols) == 2
    assert all(v.severity == "warning" for v in pub_viols)
    assert {v.detail.split("'")[1] for v in pub_viols} == {"orphan_public_fn", "OrphanPublicClass"}

    # Strict mode fails the gate on unreferenced public code.
    report_strict = run_static_hygiene_gate(repo, base_ref="main", fail_on_public_dead_code=True)
    assert report_strict.passed is False
    assert all(v.severity == "error" for v in report_strict.violations if v.rule == "dead_code")


def test_candidate_overlay_exempt_from_boundary_outside_allowed_and_validated_strictly(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/overlay-only")

    # Root candidate_overlay.yaml MUST NOT trigger boundary_outside_allowed even when
    # auto_allowed_paths is tightly scoped to model directories.
    (repo / "candidate_overlay.yaml").write_text(
        "build_required: false\n"
        "env:\n"
        "  TRTLLM_SERVER_DISABLE_GC: '1'\n"
        "serving_config_patch:\n"
        "  num_postprocess_workers: 8\n",
        encoding="utf-8",
    )
    _git(repo, "add", "candidate_overlay.yaml")
    _git(repo, "commit", "-s", "-m", "tune runtime overlay")

    report = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=("tensorrt_llm/ops/",),
        approval_required_paths=("tensorrt_llm/core/",),
        denied_paths=("cpp/third_party/",),
        locked_invariants={"max_seq_len": 1048576},
    )
    assert report.passed is True, [v.render() for v in report.violations]
    assert report.auto_land_allowed is True
    assert not any(v.rule == "boundary_outside_allowed" for v in report.violations)
    assert report.metrics["added_ops_or_modules"] == 0

    # Explicit normalized './candidate_overlay.yaml' is also exempt.
    report_dot = run_static_hygiene_gate(
        repo,
        base_ref="main",
        touched_paths=("./candidate_overlay.yaml",),
        auto_allowed_paths=("tensorrt_llm/ops/",),
        locked_invariants={"max_seq_len": 1048576},
    )
    assert report_dot.passed is True, [v.render() for v in report_dot.violations]

    # CodePolicySpec.classify_path matches hygiene exemption while keeping denied precedence.
    policy = CodePolicySpec(
        auto_allowed_paths=("tensorrt_llm/ops/",),
        denied_paths=("secrets/",),
    )
    assert policy.classify_path("candidate_overlay.yaml") == "auto_allowed"
    assert policy.classify_path("./candidate_overlay.yaml") == "auto_allowed"
    assert policy.classify_path("nested/candidate_overlay.yaml") == "outside"
    denied_policy = CodePolicySpec(
        auto_allowed_paths=("tensorrt_llm/ops/",),
        denied_paths=("candidate_overlay.yaml",),
    )
    assert denied_policy.classify_path("candidate_overlay.yaml") == "denied"

    # Nested candidate_overlay.yaml MUST still fail boundary_outside_allowed.
    (repo / "nested").mkdir()
    (repo / "nested" / "candidate_overlay.yaml").write_text(
        "build_required: false\n", encoding="utf-8"
    )
    report_nested = run_static_hygiene_gate(
        repo,
        base_ref="main",
        touched_paths=("nested/candidate_overlay.yaml",),
        auto_allowed_paths=("tensorrt_llm/ops/",),
    )
    assert report_nested.passed is False
    assert any(
        v.rule == "boundary_outside_allowed" and v.path == "nested/candidate_overlay.yaml"
        for v in report_nested.violations
    )

    # Invalid root candidate_overlay.yaml MUST still be strictly rejected by overlay.py!
    (repo / "candidate_overlay.yaml").write_text(
        "env:\n  CUDA_VISIBLE_DEVICES: '0'\nserving_config_patch:\n  max_seq_len: 4096\n",
        encoding="utf-8",
    )
    report_bad_ov = run_static_hygiene_gate(
        repo,
        base_ref="main",
        touched_paths=("candidate_overlay.yaml",),
        auto_allowed_paths=("tensorrt_llm/ops/",),
        locked_invariants={"max_seq_len": 1048576},
    )
    assert report_bad_ov.passed is False
    assert any(v.rule == "invalid_candidate_overlay" for v in report_bad_ov.violations)


def test_exact_file_path_in_approval_required_paths(tmp_path: Path) -> None:
    """Exact file path entries in approval_required_paths match only that file, not siblings."""
    exact_file = "tests/unittest/_torch/modeling_v2/test_modeling_v2_routing.py"
    sibling_bak = exact_file + ".bak"
    sibling_other = "tests/unittest/_torch/modeling_v2/test_other_routing.py"
    dir_file = "tensorrt_llm/_torch/pyexecutor/scheduler.py"

    policy = CodePolicySpec(
        auto_allowed_paths=("tensorrt_llm/_torch/modeling_v2/models/my_model/",),
        approval_required_paths=("tensorrt_llm/_torch/pyexecutor/", exact_file),
        denied_paths=("agent-flow/",),
    )
    assert policy.classify_path(exact_file) == "approval_required"
    assert policy.classify_path("./" + exact_file) == "approval_required"
    assert policy.classify_path(dir_file) == "approval_required"
    assert policy.classify_path(sibling_bak) == "outside"
    assert policy.classify_path(sibling_other) == "outside"

    repo = _init_repo(tmp_path)
    _git(repo, "checkout", "-b", "cand/exact-approval")

    target = repo / exact_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("def test_routing_tp16() -> None:\n    assert 16 == 16\n", encoding="utf-8")
    _git(repo, "add", exact_file)
    _git(repo, "commit", "-s", "-m", "update routing test for tp16")

    report = run_static_hygiene_gate(
        repo,
        base_ref="main",
        auto_allowed_paths=policy.auto_allowed_paths,
        approval_required_paths=policy.approval_required_paths,
        denied_paths=policy.denied_paths,
    )
    assert report.passed is True, [v.render() for v in report.violations]
    assert report.requires_human_approval is True
    assert report.auto_land_allowed is False
    assert report.approval_required_paths == (exact_file,)
    assert any(
        v.rule == "boundary_approval_required" and v.path == exact_file for v in report.violations
    )
    assert not any(v.rule == "boundary_outside_allowed" for v in report.violations)

    # Leading './' normalization also classifies as approval_required.
    report_dot = run_static_hygiene_gate(
        repo,
        base_ref="main",
        touched_paths=("./" + exact_file,),
        auto_allowed_paths=policy.auto_allowed_paths,
        approval_required_paths=policy.approval_required_paths,
        denied_paths=policy.denied_paths,
    )
    assert report_dot.passed is True, [v.render() for v in report_dot.violations]
    assert report_dot.approval_required_paths == (exact_file,)

    # Sibling .bak file MUST NOT match exact_file and MUST hard-block as outside.
    (repo / sibling_bak).write_text("# backup\n", encoding="utf-8")
    report_bak = run_static_hygiene_gate(
        repo,
        base_ref="main",
        touched_paths=(sibling_bak,),
        auto_allowed_paths=policy.auto_allowed_paths,
        approval_required_paths=policy.approval_required_paths,
        denied_paths=policy.denied_paths,
    )
    assert report_bak.passed is False
    assert report_bak.approval_required_paths == ()
    assert any(
        v.rule == "boundary_outside_allowed" and v.path == sibling_bak
        for v in report_bak.violations
    )

    # Sibling python file in the same directory MUST also hard-block as outside.
    (repo / sibling_other).write_text(
        "def test_other() -> None:\n    assert True\n", encoding="utf-8"
    )
    report_other = run_static_hygiene_gate(
        repo,
        base_ref="main",
        touched_paths=(sibling_other,),
        auto_allowed_paths=policy.auto_allowed_paths,
        approval_required_paths=policy.approval_required_paths,
        denied_paths=policy.denied_paths,
    )
    assert report_other.passed is False
    assert report_other.approval_required_paths == ()
    assert any(
        v.rule == "boundary_outside_allowed" and v.path == sibling_other
        for v in report_other.violations
    )
