"""Run a fixed Python snippet in a temporary Daytona sandbox."""

import os

from daytona import Daytona, DaytonaConfig


def main() -> None:
    api_key = os.environ.get("DAYTONA_API_KEY")
    if not api_key:
        raise SystemExit("Set DAYTONA_API_KEY before running the Daytona smoke test.")

    client = Daytona(DaytonaConfig(api_key=api_key))
    sandbox = client.v0.create()
    try:
        response = sandbox.process.code_run('print("Hello World")', timeout=30)
        if response.exit_code != 0 or response.result.strip() != "Hello World":
            raise SystemExit(f"Daytona smoke test failed (exit code {response.exit_code}).")
    finally:
        sandbox.delete(timeout=60, wait=True)

    print(response.result.strip())


if __name__ == "__main__":
    main()
