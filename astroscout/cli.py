"""Local command line entry points."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

LOG = logging.getLogger("astroscout")
METHODS = ("threshold", "psf", "zogy")


def _pair(command: argparse.ArgumentParser) -> None:
    command.add_argument("science", type=Path)
    command.add_argument("reference", type=Path)
    command.add_argument("--threshold", type=float, default=5.0)
    command.add_argument("--output", type=Path, required=True)


def _agent_tools(result: Any, gaia: bool) -> tuple[Any, ...]:
    from dataclasses import replace
    from .agent import _alternate_evidence, builtin_tools
    from .pipeline import run_pipeline

    cached = None
    method = "psf" if result.metadata.get("method") == "zogy" else "zogy"

    def run_alternate(_: Any, candidate: Any) -> dict[str, Any]:
        nonlocal cached
        if cached is None:
            cached = run_pipeline(Path(result.metadata["science_path"]), Path(result.metadata["reference_path"]),
                                  method=method, threshold=4.5)
        return _alternate_evidence(cached, candidate, method)

    tools = tuple(replace(tool, execute=run_alternate) if tool.name == "alternate_subtraction" else tool
                  for tool in builtin_tools())
    if gaia:
        from .catalogs import gaia_tool
        tools += (gaia_tool(),)
    return tools


def _detect(args: argparse.Namespace) -> None:
    from .agent import analyze_candidate
    from .astrometry import read_solution
    from .pipeline import prepare_pair, run_prepared
    from .reports import export_run, write_json

    if args.output.is_dir() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose a new or empty report directory: {args.output}")
    pair = prepare_pair(args.science, args.reference,
                        science_wcs=read_solution(args.science_wcs) if args.science_wcs else None,
                        reference_wcs=read_solution(args.reference_wcs) if args.reference_wcs else None)
    result = run_prepared(pair, method=args.method, threshold=args.threshold)
    tools = _agent_tools(result, args.gaia)
    if args.followup:
        from .followup import followup_tool
        tools += (followup_tool(result, args.followup, args.reference, args.threshold),)
    states = [analyze_candidate(result, item, args.agent, args.budget, tools=tools)
              for item in result.candidates[:args.review_limit]] if args.agent != "none" else []
    output = export_run(result, args.output, states)
    if args.checkpoint:
        from .learning import infer_full
        model_input = result if args.method == "threshold" else run_prepared(pair, method="threshold")
        predictions = infer_full(model_input, args.checkpoint)
        payload: dict[str, Any] = {"predictions": predictions, "checkpoint": args.checkpoint}
        write_json(output / "model_predictions.json", payload)
    print(f"{len(result.candidates)} candidates. Products: {output.resolve()}")


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(prog="astroscout", description=__doc__)
    cli.add_argument("--verbose", action="store_true")
    subs = cli.add_subparsers(dest="command", required=True)
    detect = subs.add_parser("detect", help="Search registered FITS quadrants for positive transients")
    _pair(detect)
    detect.add_argument("--method", choices=METHODS, default="zogy")
    detect.add_argument("--agent", choices=("none", "fixed", "random", "adaptive"), default="none")
    detect.add_argument("--budget", type=int, default=6)
    detect.add_argument("--review-limit", type=int, default=5)
    detect.add_argument("--followup", type=Path, help="Later same-filter science exposure for stationary-source verification")
    detect.add_argument("--gaia", action="store_true", help="Allow network queries to Gaia DR3 while reviewing")
    detect.add_argument("--checkpoint", type=Path)
    detect.add_argument("--science-wcs", type=Path)
    detect.add_argument("--reference-wcs", type=Path)
    solve = subs.add_parser("solve", help="Run a locally installed Astrometry.net solver")
    solve.add_argument("image", type=Path)
    solve.add_argument("--output", type=Path, required=True)
    solve.add_argument("--executable", default="solve-field")
    solve.add_argument("--index-config", type=Path)

    bench = subs.add_parser("benchmark", help="Run the linked real-image and injection experiments")
    _pair(bench)
    bench.add_argument("--truth", type=Path, help="JSON list of verified names, ra, dec")
    bench.add_argument("--samples", type=int, default=70)
    bench.add_argument("--seed", type=int, default=31)
    bench.add_argument("--checkpoint", type=Path, action="append", default=[])
    bench.add_argument("--config", type=Path, help="JSON experiment options, overriding command line defaults")

    args = cli.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        if args.command == "detect":
            if args.review_limit < 0 or args.budget < 0:
                cli.error("Review limit and budget must be nonnegative")
            _detect(args)
        elif args.command == "benchmark":
            from .benchmark import load_truth, run_benchmark
            config = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
            unknown = config.keys() - {"samples", "seed", "threshold"}
            if unknown:
                cli.error(f"Unknown benchmark configuration fields {sorted(unknown)}")
            known = load_truth(args.truth) if args.truth else None
            run_benchmark(args.science, args.reference, args.output, known=known, checkpoints=tuple(args.checkpoint),
                          samples=config.get("samples", args.samples), seed=config.get("seed", args.seed),
                          threshold=config.get("threshold", args.threshold))
            print(f"Benchmark: {(args.output / 'benchmark.json').resolve()}")
        elif args.command == "solve":
            from .astrometry import solve_field
            solve_field(args.image, args.output, executable=args.executable, index_config=args.index_config)
            print(args.output / f"{args.image.stem}.wcs")
    except (OSError, ValueError, RuntimeError) as exc:
        if args.verbose:
            LOG.exception("Command failed")
        else:
            LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
