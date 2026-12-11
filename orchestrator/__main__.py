"""
orchestrator/__main__.py → command line to drive the pipeline (run from the repository folder)

    python -m orchestrator start --key adult.csv                    → start a run on s3://raw-data/adult.csv
    python -m orchestrator list                                     → all runs and their status
    python -m orchestrator show <run_id>                            → one run: decisions and gate result
    python -m orchestrator approve <run_id> --by "Fatima Zahra"     → approve, Agent Release then runs
    python -m orchestrator reject <run_id> --by "Fatima Zahra" --comment "why"
"""

import argparse                                    # → reads the words typed after "python -m orchestrator"
import json
import sys

from orchestrator.service import answer_approval, get_run, list_runs, start_run


def print_run(run: dict) -> None:
    """→ A readable summary of one run: status, decision log, gate result."""
    state = run["state"]
    print(f"\n{run['run_id']}  status: {state.get('status')}")
    for d in state.get("decisions", []):
        print(f"  {d['at']}  {d['agent']:<13} {d['decision']}  ({d['reason']})")
    gate = state.get("gate_decision")
    if gate:
        print(f"  quality gate: {gate['decision']}  failed: {gate['failed_rules']}  warnings: {gate['warnings']}")
    if state.get("status") == "waiting_approval":
        print(f'  → waiting for approval: python -m orchestrator approve {run["run_id"]} --by "<your name>"')


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # → print accents and arrows safely, even in a Windows or CI terminal that isn't UTF-8
    parser = argparse.ArgumentParser(prog="python -m orchestrator", description="Drive the MLOps pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    start = commands.add_parser("start", help="start a run on a file of the raw-data bucket")
    start.add_argument("--key", required=True, help="file name in the bucket, e.g. adult.csv")
    start.add_argument("--bucket", default="raw-data")
    start.add_argument("--by", default="manual", help="who or what started the run")
    start.add_argument("--run-id", default=None, help="optional run id (used by the web interface)")

    commands.add_parser("list", help="list every run")
    show = commands.add_parser("show", help="show one run")
    show.add_argument("run_id")
    show.add_argument("--json", action="store_true", help="print the full shared state as JSON")

    for name in ("approve", "reject"):
        answer = commands.add_parser(name, help=f"{name} a run that waits for approval")
        answer.add_argument("run_id")
        answer.add_argument("--by", required=True, help="your name, recorded in the decision log")
        answer.add_argument("--comment", default="")

    args = parser.parse_args()
    if args.command == "start":
        run = start_run({"bucket": args.bucket, "key": args.key, "triggered_by": args.by}, run_id=args.run_id)
        print_run(run)
        if run["state"].get("status") in ("failed", "rejected"):
            sys.exit(1)                            # → non-zero exit: GitHub Actions marks the job as failed
    elif args.command == "list":
        for run in list_runs():
            s = run["state"]
            print(f"{run['run_id']}  {s.get('status'):<17} started {s.get('started_at')}  "
                  f"s3://{s['trigger'].get('bucket')}/{s['trigger'].get('key')}")
    elif args.command == "show":
        run = get_run(args.run_id)
        if run is None:
            sys.exit(f"no run named {args.run_id}")
        if args.json:
            print(json.dumps(run["state"], indent=2))   # → everything, e.g. to paste in the report
        else:
            print_run(run)
    else:                                          # → approve or reject
        try:
            run = answer_approval(args.run_id, args.command == "approve", args.by, args.comment)
        except ValueError as err:
            sys.exit(str(err))
        print_run(run)


if __name__ == "__main__":
    main()
