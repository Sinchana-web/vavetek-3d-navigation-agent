#!/usr/bin/env python3
"""Command-line entry point for the VAVETEK 3D Navigation AI Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.orchestrator import NavigationAgent
from tools.schema_validator import validate_result_schema


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VAVETEK 3D Navigation AI Agent CLI"
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="datasets/case_a.json",
        help="Path to initial scene JSON file (default: datasets/case_a.json)",
    )
    parser.add_argument(
        "--request",
        type=str,
        default="Find three routes and recommend the shortest.",
        help="Natural-language navigation request",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional output path to save result JSON (e.g. results/case_a.json)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all JSON scenes in datasets/ and write outputs into results/",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive multi-turn navigation session",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="",
        help="Path to session state JSON for persistent multi-turn runs",
    )
    parser.add_argument(
        "--reset-session",
        action="store_true",
        help="Reset the session state before executing the request",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Force offline deterministic request parser without external LLM calls",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    session_path = args.session or ("session.json" if args.interactive else None)
    agent = NavigationAgent(
        log_dir="logs",
        session_file=session_path,
        force_deterministic=args.deterministic,
    )

    if args.all:
        datasets_dir = Path("datasets")
        scene_files = sorted(datasets_dir.glob("*.json"))
        if not scene_files:
            print("No scene JSON files found in datasets/", file=sys.stderr)
            return 1
        all_valid = True
        for scene_file in scene_files:
            out_file = Path("results") / f"result_{scene_file.stem}.json"
            res = agent.run_scene_file(
                scene_path=scene_file,
                request_text=args.request,
                output_path=out_file,
                reset_session=True,
            )
            chk = validate_result_schema(res)
            all_valid = all_valid and chk.valid
            print(
                f"[{scene_file.name}] status={res['status']} routes={len(res['routes'])} "
                f"attempts={res['attempts']}/{res['max_attempts']} schema_valid={chk.valid} -> {out_file}"
            )
        return 0 if all_valid else 2

    if args.interactive:
        print(f"Interactive session started (session={session_path}). Type 'exit' to quit.")
        first_turn = args.reset_session
        while True:
            try:
                user_req = input("\nRequest> ").strip()
            except EOFError:
                break
            if not user_req or user_req.lower() in ("exit", "quit"):
                break
            res = agent.run_request(
                request_text=user_req,
                default_scene_path=args.scene,
                output_path=args.output or None,
                reset_session=first_turn,
            )
            first_turn = False
            print(json.dumps(res, indent=2))
        return 0

    out_path = args.output or str(Path("results") / f"result_{Path(args.scene).stem}.json")
    if session_path:
        result = agent.run_request(
            request_text=args.request,
            default_scene_path=args.scene,
            output_path=out_path,
            reset_session=args.reset_session,
        )
    else:
        result = agent.run_scene_file(
            scene_path=args.scene,
            request_text=args.request,
            output_path=out_path,
            reset_session=True,
        )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
