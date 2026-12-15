"""SQLite solution runner.

stdin JSON: {"rows": [[c0, c1, ...], ...]} (text cells, padded with nulls).
The solution script is executed; the harness then reads `SELECT * FROM result`
and prints rows as a JSON array of arrays (values stringified).

Usage: python3 run_sql.py /path/to/solution.sql < input.json
"""

import json
import sqlite3
import sys


def main():
    solution_path = sys.argv[1]
    payload = json.load(sys.stdin)
    rows = payload.get("rows")
    if not isinstance(rows, list) or not all(isinstance(r, list) for r in rows):
        sys.stderr.write("input must be an object with a list of row lists")
        sys.exit(3)
    width = 8
    connection = sqlite3.connect(":memory:")
    columns = ", ".join("c%d TEXT" % i for i in range(width))
    connection.execute("CREATE TABLE input (%s)" % columns)
    for row in rows:
        padded = list(row) + [None] * (width - len(row))
        connection.execute(
            "INSERT INTO input VALUES (%s)" % ", ".join("?" * width), padded)
    with open(solution_path, "r", encoding="utf-8") as handle:
        script = handle.read()
    connection.executescript(script)
    cursor = connection.execute("SELECT * FROM result")
    out = [[("" if cell is None else str(cell)) for cell in row] for row in cursor]
    sys.stdout.write(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
