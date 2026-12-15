"""Execution backends for the sandbox env.

LocalBackend (default): subprocesses under sandbox-exec (no network) with
rlimits, as implemented in env.py.

DaytonaBackend: executes solutions inside Daytona cloud sandboxes
(https://daytona.io). Activated when `--backend daytona` is passed AND the
Daytona CLI is authenticated (`daytona login` or DAYTONA_API_KEY). Each
solution gets a fresh sandbox from a language image; the staging directory
(including the harness runners) is copied in, the solution is built once and
then run per case via `daytona sandbox exec`, and the sandbox is deleted
afterwards. Case payloads are embedded via heredoc, since exec does not
forward local stdin.

Daytona images are imported on first use with `daytona image create`. The
mapping below uses official registry images; adjust if your org pins
different ones. Not exercised in this session: the local CLI is installed
but not authenticated, so the Daytona path is provided as an adapter and the
default backend remains local sandbox-exec.
"""

import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent

DAYTONA_IMAGES = {
    "python": "python:3.12-slim",
    "javascript": "node:22-slim",
    "go": "golang:1.27",
    "rust": "rust:1.83-slim",
    "sql": "python:3.12-slim",
}

_IMAGE_TAG = "vibe-rl-{language}"


def _cli(args, timeout=300, check=True):
    proc = subprocess.run(
        ["daytona", "--output", "json"] + args,
        capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError("daytona %s failed: %s" % (
            " ".join(args[:3]), (proc.stderr or proc.stdout)[:500]))
    return proc


def daytona_available():
    if shutil.which("daytona") is None:
        return False
    try:
        return _cli(["whoami"], timeout=30, check=False).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


class DaytonaSolutionSession:
    """One sandbox per solution: build once, run each case via exec."""

    def __init__(self, language, code):
        self.language = language
        self.image_tag = _IMAGE_TAG.format(language=language)
        self.workdir = Path(tempfile.mkdtemp(prefix="daytona-stage-"))
        self._stage(code)
        self._ensure_image()
        create = _cli(["sandbox", "create", "--image", self.image_tag, "--yes"],
                      timeout=600)
        self.sandbox_id = json.loads(create.stdout)["id"]
        try:
            _cli(["sandbox", "cp", "-r", str(self.workdir),
                  "%s:/work" % self.sandbox_id], timeout=300)
            build = self._build_command()
            if build:
                proc = _cli(["sandbox", "exec", self.sandbox_id, "--", "sh", "-c",
                             "cd /work && %s" % build], timeout=600, check=False)
                if proc.returncode != 0:
                    raise RuntimeError("daytona build failed: %s" % (
                        (proc.stderr or proc.stdout)[:500]))
        except Exception:
            self.close()
            raise

    def _ensure_image(self):
        listing = _cli(["image", "list"], timeout=60)
        try:
            payload = json.loads(listing.stdout or "{}")
            items = payload.get("items", []) if isinstance(payload, dict) else payload
            names = {item.get("name") for item in items if isinstance(item, dict)}
        except json.JSONDecodeError:
            names = set()
        if self.image_tag not in names:
            _cli(["image", "create", self.image_tag,
                  "--ref", DAYTONA_IMAGES[self.language], "--yes"], timeout=900)

    def _stage(self, code):
        work = self.workdir
        runners = work / "runners"
        shutil.copytree(SANDBOX_DIR / "runners", runners)
        if self.language == "python":
            (work / "solution.py").write_text(code)
        elif self.language == "javascript":
            (work / "solution.js").write_text(code)
        elif self.language == "go":
            (work / "go.mod").write_text("module solution\n\ngo 1.27\n")
            (work / "main.go").write_text(code)
        elif self.language == "rust":
            support = (SANDBOX_DIR / "support" / "rust_json.rs").read_text()
            wrapper = (
                "mod jsonval {\n" + support + "\n}\n"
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
            (work / "combined.rs").write_text(wrapper)
        elif self.language == "sql":
            (work / "solution.sql").write_text(code)
        else:
            raise ValueError("unsupported language %r" % self.language)

    def _build_command(self):
        if self.language == "go":
            return "go build -o app ."
        if self.language == "rust":
            return "rustc --edition 2021 -O -o app combined.rs"
        return None

    def _run_command(self):
        if self.language == "python":
            return "python3 runners/run_python.py solution.py"
        if self.language == "javascript":
            return "node runners/run_node_driver.js solution.js"
        if self.language == "go":
            return "./app"
        if self.language == "rust":
            return "./app"
        if self.language == "sql":
            return "python3 runners/run_sql.py solution.sql"
        raise ValueError(self.language)

    def run_case(self, case_input):
        payload = json.dumps(case_input, separators=(",", ":"))
        script = (
            "mkdir -p /work/cases && cat > /work/cases/in.json <<'VIBEEOF'\n"
            + payload + "\nVIBEEOF\n"
            "cd /work && " + self._run_command() + " < /work/cases/in.json"
        )
        proc = _cli(["sandbox", "exec", self.sandbox_id, "--", "sh", "-c", script],
                    timeout=300, check=False)
        if proc.returncode != 0:
            return None, "daytona exec failed: %s" % (proc.stderr or "")[:400]
        return proc.stdout, None

    def close(self):
        sandbox_id = getattr(self, "sandbox_id", None)
        if sandbox_id:
            _cli(["sandbox", "delete", sandbox_id, "--yes"],
                 timeout=120, check=False)
        shutil.rmtree(self.workdir, ignore_errors=True)
