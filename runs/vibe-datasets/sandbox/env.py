"""Sandboxed coding RL environment.

CodingRLEnv executes candidate solutions for coding tasks (JSONL rows with
reference/incomplete/cases) in isolated subprocesses and returns shaped
rewards. Supports python, javascript (node), go, rust, and sql (sqlite3).
Compiled languages are built once per solution and reused across cases.
"""

import json
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
RUNNERS = SANDBOX_DIR / "runners"
RUST_SUPPORT = (SANDBOX_DIR / "support" / "rust_json.rs").read_text()

LANGUAGES = {"python", "javascript", "go", "rust", "sql"}

SEATBELT_PROFILE = "(version 1)(allow default)(deny network*)"
RUN_TIMEOUT_SECONDS = 10
BUILD_TIMEOUT_SECONDS = {"go": 120, "rust": 180}
FUNCTIONAL_WEIGHT = 0.7
INVARIANT_WEIGHT = 0.3


def _limits(build=False):
    def apply():
        if build:
            resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
            resource.setrlimit(resource.RLIMIT_FSIZE, (512 << 20, 512 << 20))
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
            except (ValueError, OSError):
                pass
        else:
            resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
            resource.setrlimit(resource.RLIMIT_FSIZE, (4 << 20, 4 << 20))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
            except (ValueError, OSError):
                pass
    return apply


def _base_env(home):
    tmp = Path(home) / "tmp"
    tmp.mkdir(exist_ok=True)
    return {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "LANG": "C.UTF-8",
    }


def _run(cmd, cwd, env, stdin_text, timeout, build=False):
    seatbelt = shutil.which("sandbox-exec") is not None
    wrapped = ["sandbox-exec", "-p", SEATBELT_PROFILE] + cmd if seatbelt else cmd
    try:
        proc = subprocess.run(
            wrapped, cwd=cwd, env=env, input=stdin_text,
            capture_output=True, text=True, timeout=timeout,
            preexec_fn=_limits(build))
    except subprocess.TimeoutExpired:
        return None, "timeout after %ss" % timeout, seatbelt
    if proc.returncode != 0:
        return None, "exit %d: %s" % (
            proc.returncode, (proc.stderr or "").strip()[:500]), seatbelt
    return proc.stdout, None, seatbelt


def _canonical(text):
    return json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))


class PreparedSolution:
    """A solution staged in an isolated workdir; build once, run many cases."""

    def __init__(self, language, code):
        if language not in LANGUAGES:
            raise ValueError("unsupported language %r" % language)
        self.language = language
        self.workdir = Path(tempfile.mkdtemp(prefix="rlsol-"))
        self.env = _base_env(self.workdir)
        self.run_cmd, build = self._stage(code)
        if build is not None:
            build_cmd, build_timeout = build
            _, build_error, _ = _run(
                build_cmd, self.workdir, self.env, "", build_timeout, build=True)
            if build_error:
                raise RuntimeError("build failed: %s" % build_error)

    def _stage(self, code):
        language, workdir = self.language, self.workdir
        if language == "python":
            path = workdir / "solution.py"
            path.write_text(code)
            return [sys.executable, str(RUNNERS / "run_python.py"), str(path)], None
        if language == "javascript":
            path = workdir / "solution.js"
            path.write_text(code)
            return ["node", str(RUNNERS / "run_node_driver.js"), str(path)], None
        if language == "go":
            (workdir / "go.mod").write_text("module solution\n\ngo 1.27\n")
            (workdir / "main.go").write_text(code)
            self.env.update({
                "GOCACHE": str(workdir / "gocache"),
                "GOPATH": str(workdir / "gopath"),
                "GOTOOLCHAIN": "local",
            })
            return ["./app"], (["go", "build", "-o", "app", "."],
                               BUILD_TIMEOUT_SECONDS["go"])
        if language == "rust":
            wrapper = (
                "mod jsonval {\n" + RUST_SUPPORT + "\n}\n"
                "use jsonval::Value;\n\n" + code + "\n\n"
                "fn main() {\n"
                "    use std::io::Read;\n"
                "    let mut text = String::new();\n"
                "    std::io::stdin().read_to_string(&mut text).expect(\"read stdin\");\n"
                "    let value = jsonval::parse(&text).expect(\"invalid json input\");\n"
                "    let out = solve(&value);\n"
                "    println!(\"{}\", jsonval::to_string(&out));\n"
                "}\n"
            )
            (workdir / "combined.rs").write_text(wrapper)
            return (["./app"],
                    (["rustc", "--edition", "2021", "-O", "-o", "app", "combined.rs"],
                     BUILD_TIMEOUT_SECONDS["rust"]))
        if language == "sql":
            path = workdir / "solution.sql"
            path.write_text(code)
            return [sys.executable, str(RUNNERS / "run_sql.py"), str(path)], None
        raise ValueError("unsupported language %r" % language)

    def run_case(self, case_input, timeout=RUN_TIMEOUT_SECONDS):
        stdin_text = json.dumps(case_input, separators=(",", ":"))
        stdout, error, seatbelt = _run(
            self.run_cmd, self.workdir, self.env, stdin_text, timeout)
        if error:
            return None, error, seatbelt
        try:
            return _canonical(stdout), None, seatbelt
        except (json.JSONDecodeError, ValueError):
            return None, "output is not valid JSON: %r" % stdout[:200], seatbelt

    def close(self):
        shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def evaluate_solution(task, code, backend="local"):
    """Score a candidate against a task's cases. Build failures score 0.

    backend: "local" (sandbox-exec subprocesses, default) or "daytona"
    (cloud sandboxes via sandbox/backends.py; requires an authenticated
    Daytona CLI).
    """
    if backend == "daytona":
        from backends import DaytonaSolutionSession
        per_case = []
        try:
            session = DaytonaSolutionSession(task.get("language", "python"), code)
        except (RuntimeError, OSError) as exc:
            per_case = [{"kind": c["kind"], "passed": False, "error": str(exc)}
                        for c in task["cases"]]
            return _score(task, per_case)
        try:
            for case in task["cases"]:
                expected = json.dumps(
                    case["expected"], sort_keys=True, separators=(",", ":"))
                output, error = session.run_case(case["input"])
                try:
                    canonical = (None if error else _canonical(output))
                except (json.JSONDecodeError, ValueError, TypeError):
                    canonical, error = None, "output is not valid JSON"
                per_case.append({
                    "kind": case["kind"],
                    "passed": error is None and canonical == expected,
                    "error": error,
                })
        finally:
            session.close()
        return _score(task, per_case)

    per_case = []
    try:
        solution = PreparedSolution(task.get("language", "python"), code)
    except RuntimeError as exc:
        error = str(exc)
        per_case = [{"kind": c["kind"], "passed": False, "error": error}
                    for c in task["cases"]]
        return _score(task, per_case)
    try:
        for case in task["cases"]:
            expected = json.dumps(
                case["expected"], sort_keys=True, separators=(",", ":"))
            output, error, _ = solution.run_case(case["input"])
            per_case.append({
                "kind": case["kind"],
                "passed": error is None and output == expected,
                "error": error,
            })
    finally:
        solution.close()
    return _score(task, per_case)


def _score(task, per_case):
    functional = [c for c in per_case if c["kind"] == "functional"]
    invariants = [c for c in per_case if c["kind"] == "invariant"]
    f_rate = (sum(c["passed"] for c in functional) / len(functional)
              if functional else 0.0)
    i_rate = (sum(c["passed"] for c in invariants) / len(invariants)
              if invariants else 0.0)
    return {
        "reward": FUNCTIONAL_WEIGHT * f_rate + INVARIANT_WEIGHT * i_rate,
        "functional_pass_rate": f_rate,
        "invariant_pass_rate": i_rate,
        "per_case": per_case,
    }


class CodingRLEnv:
    """Task-scoped RL environment with GRPO group rollout support."""

    def __init__(self, tasks):
        self.tasks = {row["id"]: row for row in tasks}

    def reset(self, task_id):
        if task_id not in self.tasks:
            raise KeyError("unknown task %r" % task_id)
        task = self.tasks[task_id]
        return {
            "task_id": task_id,
            "language": task["language"],
            "prompt": task["prompt"],
            "cases": [{"kind": c["kind"], "input": c["input"]}
                      for c in task["cases"]],
        }

    def step(self, task_id, code):
        if task_id not in self.tasks:
            raise KeyError("unknown task %r" % task_id)
        result = evaluate_solution(self.tasks[task_id], code)
        result["task_id"] = task_id
        return result

    def run_group(self, task_id, codes):
        """Roll out a group of candidates; attach GRPO group advantages."""
        rewards = [self.step(task_id, code) for code in codes]
        mean = sum(r["reward"] for r in rewards) / len(rewards) if rewards else 0.0
        spread = (max(r["reward"] for r in rewards) - min(r["reward"] for r in rewards)
                  if rewards else 0.0)
        for result in rewards:
            result["advantage"] = result["reward"] - mean
        return {"task_id": task_id, "mean_reward": mean,
                "reward_spread": spread, "rollouts": rewards}


def load_tasks(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]
