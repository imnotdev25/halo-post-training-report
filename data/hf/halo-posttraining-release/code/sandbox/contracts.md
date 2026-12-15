# Solution contracts per language

Every task prompt must fully state its language contract. All solutions are
pure: no file, network, clock, or random access; no global mutable state
between cases (the runner may reuse a built binary but re-invokes it per case).

## Python

- Standard library only, single file.
- Top-level `def solve(value):` taking one JSON-compatible value, returning a
  JSON-compatible value.
- Booleans never count as integers (guard with `isinstance(x, bool)`).

## JavaScript (Node)

- Node built-ins only, single file, no npm dependencies.
- Must define `function solve(value)` and end with
  `module.exports = { solve };`
- `value` is the parsed JSON input; the return value is JSON-serialized with
  `JSON.stringify`. Returning `undefined` is a failure.

## Go

- Single file `main.go`, standard library only, no external modules.
- A complete program: read all of stdin as one JSON value, print the JSON
  result of `solve` on stdout. Recommended skeleton (also given in the task
  prompt):

      package main

      import (
          "encoding/json"
          "fmt"
          "io"
          "os"
      )

      func solve(value any) (any, error) {
          // ...
      }

      func main() {
          raw, err := io.ReadAll(os.Stdin)
          if err != nil { panic(err) }
          var value any
          if err := json.Unmarshal(raw, &value); err != nil { panic(err) }
          out, err := solve(value)
          if err != nil { panic(err) }
          enc := json.NewEncoder(os.Stdout)
          enc.SetEscapeHTML(false)
          if err := enc.Encode(out); err != nil { panic(err) }
      }

- Errors: return them from `solve`; a panic or non-zero exit is a case failure.
- JSON numbers unmarshal to `float64`; the grader compares parsed JSON, so
  return numbers in whatever numeric form is exact for the case.

## Rust

- Standard library only, no external crates.
- The file contains ONLY `use` lines, helper items, and
  `fn solve(value: &Value) -> Value` — no `fn main`, no `mod` declarations.
- The harness prepends its `jsonval` module (JSON parse/serialize preserving
  integer-ness) and a `main` that reads stdin, parses, calls `solve`, prints.
- `Value` variants: `Null, Bool(bool), Int(i64), Float(f64), Str(String),
  Arr(Vec<Value>), Obj(Vec<(String, Value)>)` (object keys keep insertion
  order; the grader compares parsed JSON).

## SQL (SQLite)

- The solution is a single SQL script, SQLite dialect, no PRAGMA changes to
  connection settings.
- Input table: the harness always creates `input(c0 TEXT, c1 TEXT, ... c7
  TEXT)` — exactly eight text columns — inserting each case row padded with
  SQL NULLs beyond its length. Input row values are text.
- The solution must end by making a `result` relation available: either
  `CREATE TABLE result AS SELECT ...` or `CREATE VIEW result AS SELECT ...`.
  The final SELECT must be deterministic: include an explicit `ORDER BY`.
- Comparison: harness runs `SELECT * FROM result` and compares each cell to
  the expected value as text (`CAST` in the solution when numbers matter).
- The script must be read-only with respect to `input` and may create
  intermediate tables/views with names other than `result`.

## Case format (all languages)

`cases`: 4-8 objects `{kind: functional|invariant, input, expected}` with at
least two of each kind. `input` and `expected` are JSON-compatible values.
Comparison is canonical JSON equality (`json.dumps(sort_keys=True)` of the
parsed values), so expected values are exact literals.
