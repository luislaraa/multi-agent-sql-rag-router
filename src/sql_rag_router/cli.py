"""Command line interface: `sqlrag {seed,ask,chat,graph,eval}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PROJECT_ROOT, Settings


def _print_turn(res, show_debug: bool = True) -> None:
    if show_debug:
        print(f"  [route: {res.route} - {res.route_reason}]")
        for q in res.blocked_sql:
            print(f"  [guardrail blocked: {q}]")
        if res.sources:
            print(f"  [sources: {', '.join(res.sources)}]")
    if res.answer:
        print(f"\nassistant> {res.answer}\n")


def _ask_approval(payload: dict) -> dict:
    print("\n*** Human approval required ***")
    for refund in payload.get("refunds", []):
        print(
            f"  refund {refund.get('amount_eur')} EUR on order {refund.get('order_id')}"
            f" - reason: {refund.get('reason')}"
        )
    answer = input("Approve? [y/N] ").strip().lower()
    note = "" if answer == "y" else input("Optional note for the agent: ").strip()
    return {"approved": answer == "y", "reviewer": "cli-supervisor", "note": note}


def _handle(assistant, res, thread_id: str, auto_approve: bool | None = None):
    while res.pending_approval:
        if auto_approve is None:
            decision = _ask_approval(res.pending_approval)
        else:
            decision = {"approved": auto_approve, "reviewer": "cli-flag"}
        res = assistant.resume(thread_id, decision)
    _print_turn(res)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sqlrag", description=__doc__)
    parser.add_argument(
        "--provider",
        choices=["gemini", "anthropic", "offline"],
        help="LLM provider (default: $LLM_PROVIDER or gemini)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed", help="(Re)create the synthetic sales database")
    seed.add_argument("--db", type=Path)

    ask = sub.add_parser("ask", help="Ask a single question")
    ask.add_argument("question")
    ask.add_argument("--approve", action="store_true", help="auto-approve refund requests")
    ask.add_argument("--reject", action="store_true", help="auto-reject refund requests")

    sub.add_parser("chat", help="Interactive chat with conversation memory")

    graph = sub.add_parser("graph", help="Print the graph as Mermaid")
    graph.add_argument("--out", type=Path, help="also write it to this file")

    ev = sub.add_parser("eval", help="Run the evaluation set")
    ev.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "eval" / "questions.jsonl")
    ev.add_argument("--out", type=Path)

    args = parser.parse_args(argv)

    if args.command == "seed":
        from .seed import build_database

        path = build_database(args.db or Settings.from_env().db_path)
        print(f"Synthetic sales database written to {path}")
        return 0

    if args.command == "eval":
        from .evaluation import run

        run(args.provider, args.dataset, args.out)
        return 0

    from .app import Assistant
    from .llm import MissingCredentialsError

    settings = Settings.from_env(provider=args.provider)
    try:
        assistant = Assistant(settings)
    except MissingCredentialsError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if args.command == "graph":
        text = assistant.mermaid()
        print(text)
        if args.out:
            args.out.write_text(f"```mermaid\n{text}```\n" if args.out.suffix == ".md" else text)
        return 0

    if args.command == "ask":
        thread = assistant.new_thread()
        auto = True if args.approve else False if args.reject else None
        _handle(assistant, assistant.ask(args.question, thread), thread, auto)
        return 0

    thread = assistant.new_thread()
    print(
        f"Quokka Gadgets assistant ({settings.provider}: {settings.model_id}), "
        f"thread {thread}. Type 'exit' to quit, 'new' for a new conversation."
    )
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question.lower() == "new":
            thread = assistant.new_thread()
            print(f"(new thread {thread})")
            continue
        if question:
            _handle(assistant, assistant.ask(question, thread), thread)


if __name__ == "__main__":
    raise SystemExit(main())
