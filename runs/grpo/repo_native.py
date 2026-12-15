"""Build and execute a repository fixture's private JSON adapter inside Daytona."""

import json
import re
import shutil
import sys
from pathlib import Path


def prepare_repository(payload, root, env, build, assets):
    for name, content in payload["files"].items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    language = payload["language"]
    entry = root / payload["entry"]
    cwd = entry.parent
    driver = payload["driver"]
    if driver:
        suffix = {"python": ".py", "javascript": ".mjs", "typescript": ".ts", "go": ".go", "rust": ".rs"}
        entry = cwd / f"_halo_driver{suffix[language]}"
        entry.write_text(driver)
    if language == "python":
        return [sys.executable, "-Es", str(entry)], cwd
    if language == "javascript":
        return ["node", str(entry)], cwd
    if language == "typescript":
        compiled = root / "_halo_dist"
        compiled.mkdir()
        (compiled / "package.json").write_text(json.dumps({"type": "commonjs"}))
        build(["tsc", "--strict", "--target", "ES2022", "--module", "commonjs", "--noEmitOnError",
               "--rootDir", str(root), "--outDir", str(compiled), str(entry)], cwd, env, build=True)
        relative = entry.relative_to(root).with_suffix(".js")
        return ["node", str(compiled / relative)], cwd
    executable = str(root / "_halo_app")
    if language == "go":
        if driver:
            # Fixture libraries can use a named package. Compile their temporary copies with the driver.
            for path in cwd.glob("*.go"):
                text = path.read_text()
                path.write_text(re.sub(r"(?m)^package \w+\s*$", "package main\n", text, count=1))
        if not (root / "go.mod").exists():
            (root / "go.mod").write_text("module halo.fixture\n\ngo 1.20\n")
        files = sorted(str(path) for path in cwd.glob("*.go") if not path.name.endswith("_test.go"))
        # Go ignores filenames beginning with an underscore, so stage the private driver under a valid name.
        if driver:
            target = cwd / "halo_driver_main.go"
            if target.exists():
                raise ValueError("Repository uses the reserved Go adapter path")
            entry.rename(target)
            files[files.index(str(entry))] = str(target)
        build(["go", "build", "-p", "2", "-o", executable, *files], cwd, env, build=True)
    elif language == "rust":
        if driver:
            destination = cwd / "jsonval.rs"
            if destination.exists():
                raise ValueError("Repository uses the reserved Rust JSON helper path")
            shutil.copyfile(Path(assets) / "rust_json.rs", destination)
        build(["rustc", "--edition", "2021", "-o", executable, str(entry)], cwd, env, build=True)
    else:
        raise ValueError(f"Unsupported repository language {language}")
    return [executable], cwd
