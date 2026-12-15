"""Hand-authored exemplar coding tasks for javascript/go/rust/sql.

These smoke-test every sandbox toolchain path and double as format
references for the scale-up authoring agents.
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "corpus2" / "examples"

JS = {
    "id": "grpo-js-x01",
    "language": "javascript",
    "source_id": "vibe-scaleup-original",
    "prompt": (
        "Harborlight Ferries, a fictional ferry operator, validates ticket requests from kiosks. "
        "A request is a JSON object with route (one of 'H1', 'H2', 'M3'), passengers (an integer "
        "from 1 to 9 inclusive), and hour (an integer from 0 to 23 inclusive; booleans are not "
        "integers). Base fares: H1 costs 8, H2 costs 12, M3 costs 6, per passenger. Night requests "
        "(hour at least 22 or before 5) add a flat 4 to the total. Write a Node solution file that "
        "defines function solve(value) and ends with module.exports = { solve };. For a valid "
        "request return {\"accepted\": true, \"total\": <fare sum>}. If the input is not an object "
        "(null, arrays, and primitives do not count), return {\"accepted\": false, \"error\": "
        "\"input must be an object\"}; if route, passengers, or hour is invalid, return accepted "
        "false with error 'invalid route', 'invalid passengers', or 'invalid hour' respectively, "
        "checking fields in that order. Use Node built-ins only; no file, network, or clock access."
    ),
    "reference": """const FARES = { H1: 8, H2: 12, M3: 6 };

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function solve(value) {
  if (!isObject(value)) {
    return { accepted: false, error: "input must be an object" };
  }
  if (!Object.prototype.hasOwnProperty.call(FARES, value.route)) {
    return { accepted: false, error: "invalid route" };
  }
  if (!Number.isInteger(value.passengers) ||
      value.passengers < 1 || value.passengers > 9) {
    return { accepted: false, error: "invalid passengers" };
  }
  if (!Number.isInteger(value.hour) || value.hour < 0 || value.hour > 23) {
    return { accepted: false, error: "invalid hour" };
  }
  const night = value.hour >= 22 || value.hour < 5;
  const total = FARES[value.route] * value.passengers + (night ? 4 : 0);
  return { accepted: true, total };
}

module.exports = { solve };
""",
    "incomplete": """function solve(value) {
  const fares = { H1: 8, H2: 12, M3: 6 };
  const night = value.hour >= 22 || value.hour < 5;
  const total = fares[value.route] * value.passengers + (night ? 4 : 0);
  return { accepted: true, total };
}

module.exports = { solve };
""",
    "cases": [
        {"kind": "functional", "input": {"route": "H2", "passengers": 3, "hour": 10},
         "expected": {"accepted": True, "total": 36}},
        {"kind": "functional", "input": {"route": "M3", "passengers": 1, "hour": 23},
         "expected": {"accepted": True, "total": 10}},
        {"kind": "invariant", "input": "H1",
         "expected": {"accepted": False, "error": "input must be an object"}},
        {"kind": "invariant", "input": {"route": "X9", "passengers": 2, "hour": 10},
         "expected": {"accepted": False, "error": "invalid route"}},
        {"kind": "invariant", "input": {"route": "H1", "passengers": True, "hour": 10},
         "expected": {"accepted": False, "error": "invalid passengers"}},
        {"kind": "invariant", "input": {"route": "H1", "passengers": 2, "hour": 24},
         "expected": {"accepted": False, "error": "invalid hour"}},
    ],
}

GO = {
    "id": "grpo-go-x01",
    "language": "go",
    "source_id": "vibe-scaleup-original",
    "prompt": (
        "Sungen Power, a fictional solar operator, validates inverter telemetry. A reading is a "
        "JSON object with site (a string exactly 'S-' followed by three digits), watts (an integer "
        "from 0 to 5000 inclusive; fractional values are invalid), and ts (a UNIX timestamp in "
        "seconds, an integer from 0 to 4102444800 inclusive). Write a complete Go program (package "
        "main, standard library only) that reads one JSON value from stdin and prints the JSON "
        "result of solve on stdout, following the skeleton: func solve(value any) (any, error), "
        "with main reading all of stdin, unmarshalling, calling solve, and encoding the result "
        "with SetEscapeHTML(false). For a valid reading return {\"ok\": true, \"site\": <site>, "
        "\"band\": <band>} where band is 'low' for watts below 1500, 'nominal' for 1500 up to 3500, "
        "and 'high' for 3500 and above. If the input is not a JSON object, return {\"ok\": false, "
        "\"error\": \"input must be an object\"}; if site, watts, or ts is invalid, return ok false "
        "with error 'invalid site', 'invalid watts', or 'invalid ts' respectively, checking fields "
        "in that order. No file, network, or clock access. Remember encoding/json unmarshals "
        "numbers as float64; reject fractional values."
    ),
    "reference": """package main

import (
	"encoding/json"
	"io"
	"math"
	"os"
	"regexp"
)

var sitePattern = regexp.MustCompile(`^S-[0-9]{3}$`)

func asInt(v any) (int64, bool) {
	f, ok := v.(float64)
	if !ok || f != math.Trunc(f) {
		return 0, false
	}
	return int64(f), true
}

func solve(value any) (any, error) {
	obj, ok := value.(map[string]any)
	if !ok {
		return map[string]any{"ok": false, "error": "input must be an object"}, nil
	}
	site, _ := obj["site"].(string)
	if !sitePattern.MatchString(site) {
		return map[string]any{"ok": false, "error": "invalid site"}, nil
	}
	wattsFloat, ok := obj["watts"].(float64)
	if !ok || wattsFloat != math.Trunc(wattsFloat) || wattsFloat < 0 || wattsFloat > 5000 {
		return map[string]any{"ok": false, "error": "invalid watts"}, nil
	}
	ts, ok := asInt(obj["ts"])
	if !ok || ts < 0 || ts > 4102444800 {
		return map[string]any{"ok": false, "error": "invalid ts"}, nil
	}
	watts := int64(wattsFloat)
	band := "low"
	switch {
	case watts >= 3500:
		band = "high"
	case watts >= 1500:
		band = "nominal"
	}
	return map[string]any{"ok": true, "site": site, "band": band}, nil
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		panic(err)
	}
	out, err := solve(value)
	if err != nil {
		panic(err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(out); err != nil {
		panic(err)
	}
}
""",
    "incomplete": """package main

import (
	"encoding/json"
	"io"
	"os"
)

func solve(value any) (any, error) {
	obj := value.(map[string]any)
	watts := obj["watts"].(float64)
	band := "low"
	switch {
	case watts >= 3500:
		band = "high"
	case watts >= 1500:
		band = "nominal"
	}
	return map[string]any{"ok": true, "site": obj["site"], "band": band}, nil
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		panic(err)
	}
	out, err := solve(value)
	if err != nil {
		panic(err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(out); err != nil {
		panic(err)
	}
}
""",
    "cases": [
        {"kind": "functional", "input": {"site": "S-102", "watts": 2200, "ts": 1735689600},
         "expected": {"band": "nominal", "ok": True, "site": "S-102"}},
        {"kind": "functional", "input": {"site": "S-009", "watts": 4000, "ts": 1735689601},
         "expected": {"band": "high", "ok": True, "site": "S-009"}},
        {"kind": "invariant", "input": 7,
         "expected": {"error": "input must be an object", "ok": False}},
        {"kind": "invariant", "input": {"site": "s-102", "watts": 2200, "ts": 1735689600},
         "expected": {"error": "invalid site", "ok": False}},
        {"kind": "invariant", "input": {"site": "S-102", "watts": 2200.5, "ts": 1735689600},
         "expected": {"error": "invalid watts", "ok": False}},
        {"kind": "invariant", "input": {"site": "S-102", "watts": 2200, "ts": -1},
         "expected": {"error": "invalid ts", "ok": False}},
    ],
}

RUST = {
    "id": "grpo-rust-x01",
    "language": "rust",
    "source_id": "vibe-scaleup-original",
    "prompt": (
        "Marrowline Labs, a fictional biotech lab, validates sample accession requests. A request "
        "is a JSON object with id (a string exactly 'LR-' followed by five digits), volume_ml (a "
        "number from 0.1 to 50 inclusive), and repeats (an integer from 1 to 4 inclusive; booleans "
        "are not integers). Write a Rust solution file containing only use lines, helper items, "
        "and fn solve(value: &Value) -> Value — no fn main and no mod declarations; the harness "
        "provides the jsonval module (Value with Null, Bool(bool), Int(i64), Float(f64), "
        "Str(String), Arr(Vec<Value>), Obj(Vec<(String, Value)>) keeping key order) and a main "
        "that reads stdin, parses, calls solve, and prints jsonval::to_string of the result. The "
        "harness already puts `use jsonval::Value;` in scope. For a valid request return "
        "{\"accepted\": true, \"id\": <id>, \"total_ml\": <volume_ml times repeats, rounded to two "
        "decimals>}. If the input is not an object, return {\"accepted\": false, \"error\": "
        "\"input must be an object\"}; if id, volume_ml, or repeats is invalid, return accepted "
        "false with error 'invalid id', 'invalid volume', or 'invalid repeats' respectively, "
        "checking fields in that order. Standard library only; no file, network, or clock access."
    ),
    "reference": """fn solve(value: &Value) -> Value {
    fn err(message: &str) -> Value {
        Value::Obj(vec![
            ("accepted".to_string(), Value::Bool(false)),
            ("error".to_string(), Value::Str(message.to_string())),
        ])
    }
    let obj = match value {
        Value::Obj(pairs) => pairs,
        _ => return err("input must be an object"),
    };
    let find = |key: &str| obj.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let id = match find("id") {
        Some(Value::Str(s))
            if s.len() == 8
                && s.starts_with("LR-")
                && s[3..].chars().all(|c| c.is_ascii_digit()) =>
        {
            s.clone()
        }
        _ => return err("invalid id"),
    };
    let volume = match find("volume_ml") {
        Some(Value::Int(i)) if *i >= 1 && *i <= 50 => *i as f64,
        Some(Value::Float(f)) if *f >= 0.1 && *f <= 50.0 => *f,
        _ => return err("invalid volume"),
    };
    let repeats = match find("repeats") {
        Some(Value::Int(i)) if *i >= 1 && *i <= 4 => *i,
        _ => return err("invalid repeats"),
    };
    let total = (volume * repeats as f64 * 100.0).round() / 100.0;
    Value::Obj(vec![
        ("accepted".to_string(), Value::Bool(true)),
        ("id".to_string(), Value::Str(id)),
        ("total_ml".to_string(), Value::Float(total)),
    ])
}
""",
    "incomplete": """fn solve(value: &Value) -> Value {
    let obj = match value {
        Value::Obj(pairs) => pairs,
        _ => return Value::Null,
    };
    let find = |key: &str| obj.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let volume = match find("volume_ml") {
        Some(Value::Float(f)) => *f,
        Some(Value::Int(i)) => *i as f64,
        _ => 0.0,
    };
    let repeats = match find("repeats") {
        Some(Value::Int(i)) => *i,
        _ => 0,
    };
    Value::Obj(vec![
        ("accepted".to_string(), Value::Bool(true)),
        ("id".to_string(), find("id").cloned().unwrap_or(Value::Null)),
        (
            "total_ml".to_string(),
            Value::Float(volume * repeats as f64),
        ),
    ])
}
""",
    "cases": [
        {"kind": "functional", "input": {"id": "LR-00042", "volume_ml": 12.5, "repeats": 3},
         "expected": {"accepted": True, "id": "LR-00042", "total_ml": 37.5}},
        {"kind": "functional", "input": {"id": "LR-10007", "volume_ml": 2.25, "repeats": 2},
         "expected": {"accepted": True, "id": "LR-10007", "total_ml": 4.5}},
        {"kind": "invariant", "input": 5,
         "expected": {"accepted": False, "error": "input must be an object"}},
        {"kind": "invariant", "input": {"id": "lr-00042", "volume_ml": 12.5, "repeats": 3},
         "expected": {"accepted": False, "error": "invalid id"}},
        {"kind": "invariant", "input": {"id": "LR-00042", "volume_ml": True, "repeats": 3},
         "expected": {"accepted": False, "error": "invalid volume"}},
        {"kind": "invariant", "input": {"id": "LR-00042", "volume_ml": 12.5, "repeats": 5},
         "expected": {"accepted": False, "error": "invalid repeats"}},
    ],
}

SQL = {
    "id": "grpo-sql-x01",
    "language": "sql",
    "source_id": "vibe-scaleup-original",
    "prompt": (
        "Fenbrook Logistics, a fictional freight broker, reconciles shipment claims loaded as text "
        "rows into the table input(c0, c1, c2) where c0 is the shipment id (must be non-empty and "
        "unique; later rows repeating an id are invalid), c1 is the warehouse code, and c2 is the "
        "claimed quantity as text (valid only when it is a non-negative integer written in digits "
        "only, such as '10'; values like 'abc', '-4', or '12a' are invalid). Write a SQLite SQL "
        "script (SQLite dialect, no connection PRAGMAs) that ends by creating a relation named "
        "result with columns warehouse, total, invalid: for each warehouse appearing in the input, "
        "total is the sum of valid quantities as text and invalid is the count of invalid rows "
        "(duplicates, empty ids, or non-numeric quantities) as text, with rows ordered by "
        "warehouse. The final SELECT must include an explicit ORDER BY. Intermediate objects may "
        "use any names except result. Comparisons are text, so CAST numeric results to TEXT."
    ),
    "reference": """CREATE TABLE result AS
WITH flagged AS (
    SELECT c0 AS sid, c1 AS wh, c2 AS qty,
           ROW_NUMBER() OVER (PARTITION BY c0 ORDER BY c0) AS rn
    FROM input
),
validated AS (
    SELECT wh,
           CASE
               WHEN sid <> '' AND rn = 1
                    AND qty GLOB '[0-9]*'
                    AND qty NOT GLOB '*[^0-9]*'
               THEN CAST(qty AS INTEGER)
               ELSE 0
           END AS val,
           CASE
               WHEN sid <> '' AND rn = 1
                    AND qty GLOB '[0-9]*'
                    AND qty NOT GLOB '*[^0-9]*'
               THEN 0
               ELSE 1
           END AS bad
    FROM flagged
)
SELECT wh AS warehouse,
       CAST(SUM(val) AS TEXT) AS total,
       CAST(SUM(bad) AS TEXT) AS invalid
FROM validated
GROUP BY wh
ORDER BY wh;
""",
    "incomplete": """CREATE TABLE result AS
SELECT c1 AS warehouse,
       CAST(SUM(CAST(c2 AS INTEGER)) AS TEXT) AS total,
       CAST(0 AS TEXT) AS invalid
FROM input
GROUP BY c1
ORDER BY c1;
""",
    "cases": [
        {"kind": "functional", "input": {"rows": [
            ["s1", "east", "10"], ["s2", "east", "5"], ["s3", "west", "7"]]},
         "expected": [["east", "15", "0"], ["west", "7", "0"]]},
        {"kind": "functional", "input": {"rows": []},
         "expected": []},
        {"kind": "invariant", "input": {"rows": [
            ["s1", "east", "10"], ["s2", "east", "abc"]]},
         "expected": [["east", "10", "1"]]},
        {"kind": "invariant", "input": {"rows": [
            ["s1", "east", "10"], ["s1", "east", "10"]]},
         "expected": [["east", "10", "1"]]},
        {"kind": "invariant", "input": {"rows": [
            ["s1", "east", "-4"]]},
         "expected": [["east", "0", "1"]]},
    ],
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for row in (JS, GO, RUST, SQL):
        path = OUT / ("%s.jsonl" % row["language"])
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main()