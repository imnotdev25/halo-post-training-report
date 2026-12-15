"""Contracts and grading inputs for single-file fixes in small Python repositories."""

import ast
from pathlib import PurePosixPath


def entry_function(source):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) in (
            "__name__ == '__main__'", "'__main__' == __name__",
        ):
            return ""  # The repository's own JSON stdin/stdout driver.
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)
             and not node.name.startswith("_")]
    if "solve" in names:
        return "solve"
    if len(names) == 1:
        return names[0]
    raise ValueError("Ambiguous repository entry point")


def repository_contract(repo):
    files, editable, entry = repo["files"], repo["editable"], repo["entry"]
    if len(editable) != 1 or editable[0] not in files or entry not in files:
        raise ValueError("Expected one editable file and a repository entry point")
    for name, source in files.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or path.as_posix() != name
                or not isinstance(source, str) or path.suffix not in {".py", ".toml", ".json", ".md", ".txt"}):
            raise ValueError("Invalid repository fixture")
    if not entry.endswith(".py") or not editable[0].endswith(".py"):
        raise ValueError("The repository grader uses Python")
    return entry_function(files[entry])


def render_prompt(task):
    if not (repo := task.get("repo")):
        return task["prompt"]
    text = [task["prompt"], f"Return only the complete replacement for {repo['editable'][0]}."]
    for name, contents in sorted(repo["files"].items()):
        text.extend((f"File {name}", contents))
    return "\n\n".join(text)


# Run each input in a subprocess with a clean environment. Expected answers stay outside Daytona.
RUN_REPO = """import json, os, resource, subprocess, sys
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CPU, (10, 12))
resource.setrlimit(resource.RLIMIT_FSIZE, (262144, 262144))
resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))
payload = json.load(sys.stdin)
root = Path('/tmp/halo-repository')
for name, text in payload['files'].items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
entry = root / payload['entry']
command = [sys.executable, '-Es', str(entry)]
if payload['function']:
    loader = "import json,runpy,sys; "
    loader += "ns=runpy.run_path(sys.argv[1]); "
    loader += "json.dump(ns[sys.argv[2]](json.load(sys.stdin)),sys.stdout,allow_nan=False)"
    command = [sys.executable, '-Es', '-c', loader, str(entry), payload['function']]
results = []
for value in payload['inputs']:
    with open('/tmp/halo-repo-stdout', 'w+') as out:
        child = subprocess.run(command, input=json.dumps(value), stdout=out,
                               stderr=subprocess.DEVNULL, cwd=entry.parent, text=True,
                               env={'PATH': '/usr/bin:/bin'}, timeout=2)
        if child.returncode:
            sys.exit(2)
        out.seek(0)
        results.append(json.load(out))
with open('/tmp/results', 'w') as output:
    json.dump(results, output, allow_nan=False)
"""
