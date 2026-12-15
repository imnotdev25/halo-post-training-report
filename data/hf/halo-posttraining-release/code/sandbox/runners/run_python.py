"""Python solution runner: stdin JSON -> solve(value) -> stdout JSON.

Usage: python3 run_python.py /path/to/solution.py < input.json
"""

import importlib.util
import json
import sys


def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def main():
    solve = load_solution(sys.argv[1])
    value = json.load(sys.stdin)
    sys.stdout.write(json.dumps(solve(value), separators=(",", ":")))


if __name__ == "__main__":
    main()
