"""Stage 3A/3B v2_research CLI: Engineering Diagnostics & Guarded Runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ua_dsg_ctta.v2 import (
    build_machine_readable_arm_manifest,
    collect_reproducibility_manifest,
    load_v2_config,
    run_v2_gpu_preflight,
    run_v2_suite,
)
from ua_dsg_ctta.v2.runner_v2 import DEFAULT_V2_CONFIG_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="UA-DSG-CTTA v2_research CLI (Stage 3A diagnostics / Stage 3B guarded)")
    parser.add_argument("--config", type=str, default=str(DEFAULT_V2_CONFIG_PATH), help="Path to v2_research.yaml")
    parser.add_argument("--print-manifest", action="store_true", help="Print reconciled 9+2 arm manifest JSON")
    parser.add_argument("--print-hashes", action="store_true", help="Print Stage 3A SHA-256 reproducibility hashes JSON")
    parser.add_argument("--print-install-cmd", action="store_true", help="Print exact pinned pip install command from requirements_v2.txt")
    parser.add_argument("--preflight", action="store_true", help="Run Stage 3A pre-Stage-3B runtime & 9-checkpoint VRAM preflight")
    parser.add_argument("--preflight-out", type=str, default=None, help="Optional directory to write preflight_report.json")
    parser.add_argument("--skip-hf-datasets", action="store_true", help="Skip HuggingFace dataset checks during offline/CPU preflight")
    parser.add_argument("--skip-vram-lifecycle", action="store_true", help="Skip model/VRAM lifecycle simulation during local preflight")
    parser.add_argument("--require-cuda", action="store_true", help="Fail closed if CUDA is unavailable or T4 budget is exceeded")
    parser.add_argument("--require-t4-budget", action="store_true", help="Fail closed if peak VRAM exceeds conservative 16-GB T4 budget")
    parser.add_argument("--dry-run", action="store_true", help="Execute full Stage 3B pipeline end-to-end on synthetic dry-run fixture")
    parser.add_argument("--unlock-stage3b", action="store_true", help="Explicitly unlock Stage 3B execution (DO NOT use in Stage 3A)")
    args = parser.parse_args()

    if args.print_install_cmd:
        req_p = Path(__file__).resolve().parents[1] / "requirements_v2.txt"
        print(f"python -m pip install -r {req_p}")
        return

    cfg = load_v2_config(args.config)
    if args.print_manifest:
        print(json.dumps(build_machine_readable_arm_manifest(cfg), indent=2))
        return
    if args.print_hashes:
        print(json.dumps(collect_reproducibility_manifest(cfg, config_path=args.config), indent=2))
        return
    if args.preflight:
        out = run_v2_gpu_preflight(
            config_path=args.config,
            output_dir_override=args.preflight_out,
            run_hf_dataset_checks=not args.skip_hf_datasets,
            run_vram_lifecycle=not args.skip_vram_lifecycle,
            require_cuda=bool(args.require_cuda),
            require_t4_budget=bool(args.require_t4_budget),
        )
        print(json.dumps(out, indent=2, default=str))
        if out.get("overall_status") == "failed_over_t4_budget":
            raise SystemExit(1)
        return

    res = run_v2_suite(
        allow_stage3b_execution=bool(args.unlock_stage3b),
        dry_run=bool(args.dry_run),
        config_path=args.config,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
