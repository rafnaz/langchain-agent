"""Run the agent from the terminal: python main.py"""
from agent import build_agent


def main() -> None:
    try:
        executor = build_agent(verbose=True)
    except RuntimeError as error:
        raise SystemExit(str(error))

    print("Ask me anything. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            result = executor.invoke({"input": question})
            print(f"\nAgent: {result['output']}")
        except Exception as error:
            print(f"\nRequest failed: {error}")


if __name__ == "__main__":
    main()
