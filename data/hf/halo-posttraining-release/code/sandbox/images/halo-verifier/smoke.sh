#!/bin/bash
set -euo pipefail
work=$(mktemp -d /tmp/halo-smoke.XXXXXX)
pg=/usr/lib/postgresql/15/bin
started=0
as_pg() { if [ "$(id -u)" = 0 ]; then runuser -u postgres -- "$@"; else "$@"; fi; }
cleanup() { if [ "$started" = 1 ]; then as_pg "$pg/pg_ctl" -D "$work/data" -m fast -w stop; fi; rm -rf "$work"; }
trap cleanup EXIT
cd "$work"
[ "$(node -e 'console.log(JSON.parse("{\"x\":7}").x)')" = 7 ]
printf '%s\n' 'const x: number = 7; console.log(x);' > probe.ts
tsc --strict --noEmitOnError probe.ts
[ "$(node probe.js)" = 7 ]
printf '%s\n' 'const x: number = "wrong";' > negative.ts
if tsc --strict --noEmitOnError negative.ts > ts.log 2>&1; then exit 1; fi
[ ! -e negative.js ] && grep -q TS2322 ts.log
[ "$(python3 -c 'import sqlite3; print(sqlite3.connect(":memory:").execute("select 7").fetchone()[0])')" = 7 ]
printf '%s\n' 'package main; import "fmt"; func main(){fmt.Println(7)}' > probe.go
[ "$(GOTOOLCHAIN=local GOPROXY=off GOSUMDB=off go run probe.go)" = 7 ]
printf '%s\n' 'fn main() { println!("{}", 7); }' > probe.rs
rustc --edition 2021 probe.rs -o rp
[ "$(./rp)" = 7 ]
printf '%s\n' 'class Probe { public static void main(String[] args) { System.out.println(7); } }' > Probe.java
javac --release 21 -proc:none Probe.java
[ "$(java Probe)" = 7 ]
[ "$(sqlite3 :memory: 'select 7;')" = 7 ]
[ "$(fish --no-config -c 'math 4 + 3')" = 7 ]
git init -q repo
git -C repo rev-parse --is-inside-work-tree | grep -qx true
printf '%s\n' '#!/bin/bash' 'echo 7' | shellcheck -
mkdir sock
if [ "$(id -u)" = 0 ]; then chown -R postgres:postgres "$work"; fi
as_pg "$pg/initdb" -D "$work/data" --locale=C --auth=trust --no-instructions >/dev/null
as_pg "$pg/pg_ctl" -D "$work/data" -l "$work/server.log" -o "-c listen_addresses='' -c unix_socket_directories='$work/sock'" -w start >/dev/null
started=1
user=$(id -un); if [ "$user" = root ]; then user=postgres; fi
[ "$(psql -X -At -U "$user" -h "$work/sock" -d postgres -c 'select 7')" = 7 ]
printf '%s\n' "PASS: JavaScript, strict TypeScript, Python, Go, Rust, Java 21, SQLite, PostgreSQL Unix socket, Git, Fish, ShellCheck"
