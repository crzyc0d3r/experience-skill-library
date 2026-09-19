#!/usr/bin/env python3
"""Command line entry point.

    python cli.py pipeline              # the full four-stage experiment
    python cli.py pipeline --save bank.json
    python cli.py inspect bank.json     # print a saved library
    python cli.py retrieve bank.json "put a clean mug on the shelf"
    python cli.py demo                  # one episode, with and without skills
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.policy import Behaviours, rollout  # noqa: E402
from envs.household import generate_tasks  # noqa: E402
from experiments.run_pipeline import format_report, run  # noqa: E402
from skillbank.evolve import behaviours_from_context  # noqa: E402
from skillbank.retrieval import SkillRetriever  # noqa: E402
from skillbank.schema import SkillBank  # noqa: E402


def cmd_pipeline(args: argparse.Namespace) -> int:
    result = run(
        n_train=args.train,
        n_validation=args.validation,
        seed=args.seed,
        retrieval_mode=args.mode,
        rounds=args.rounds,
    )
    print(format_report(result))
    if args.save:
        result.bank.save(args.save)
        print(f"\nlibrary written to {args.save}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    bank = SkillBank.load(args.bank)
    counts = bank.counts()
    print(f"{args.bank}: {counts['total']} entries "
          f"({counts['general']} general, {counts['task_specific']} task-specific, "
          f"{counts['mistakes']} lessons)\n")
    print("GENERAL SKILLS")
    for skill in bank.general_skills:
        print(f"  {skill.as_prompt_text()}")
    for category, skills in sorted(bank.task_specific_skills.items()):
        print(f"\nTASK-SPECIFIC [{category}]")
        for skill in skills:
            print(f"  {skill.as_prompt_text()}")
    if bank.common_mistakes:
        print("\nLESSONS FROM FAILURE")
        for mistake in bank.common_mistakes:
            print(f"  {mistake.as_prompt_text()}")
    if args.json:
        print("\n" + json.dumps(bank.to_json(), indent=2))
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    bank = SkillBank.load(args.bank)
    retriever = SkillRetriever(bank, mode=args.mode, top_k=args.top_k)
    context = retriever.retrieve(args.task)
    print(f"task:     {args.task}")
    print(f"category: {context.category or 'unknown'}   mode: {context.mode}\n")
    print(context.as_prompt_text() or "(nothing retrieved)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    task = generate_tasks(args.index + 1, seed=args.seed)[args.index]
    print(f"task: {task.description}")
    print(f"      (the {task.target_object} is actually at the {task.start_location}; "
          f"budget {task.max_steps} steps)\n")

    naive = rollout(task, Behaviours())
    print(f"--- without skills: {'SUCCESS' if naive.success else 'FAILURE'} "
          f"in {naive.steps} steps ({naive.wasted_steps} wasted)"
          f"{'' if naive.success else f' [{naive.failure_signature}]'}")
    for action, observation in naive.transitions[: args.show]:
        print(f"    {action:<28} {observation}")
    if len(naive.transitions) > args.show:
        print(f"    ... {len(naive.transitions) - args.show} more")

    result = run(n_train=args.train, n_validation=10, seed=args.seed)
    retriever = SkillRetriever(result.bank, mode="template")
    context = retriever.retrieve(task.description, category=task.category)
    skilled = rollout(task, behaviours_from_context(context.skills))
    print(f"\n--- with {len(context.skills)} retrieved skills: "
          f"{'SUCCESS' if skilled.success else 'FAILURE'} in {skilled.steps} steps "
          f"({skilled.wasted_steps} wasted)")
    for action, observation in skilled.transitions[: args.show]:
        print(f"    {action:<28} {observation}")
    if len(skilled.transitions) > args.show:
        print(f"    ... {len(skilled.transitions) - args.show} more")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pipeline", help="run the full four-stage experiment")
    p.add_argument("--train", type=int, default=120)
    p.add_argument("--validation", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--mode", choices=("template", "lexical"), default="template")
    p.add_argument("--save", help="write the resulting library to this path")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("inspect", help="print a saved library")
    p.add_argument("bank")
    p.add_argument("--json", action="store_true", help="also dump raw JSON")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("retrieve", help="show what would be injected for a task")
    p.add_argument("bank")
    p.add_argument("task")
    p.add_argument("--mode", choices=("template", "lexical"), default="lexical")
    p.add_argument("--top-k", type=int, default=4)
    p.set_defaults(func=cmd_retrieve)

    p = sub.add_parser("demo", help="one episode, with and without skills")
    p.add_argument("--index", type=int, default=0, help="which generated task to run")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train", type=int, default=60)
    p.add_argument("--show", type=int, default=10, help="transitions to print")
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
