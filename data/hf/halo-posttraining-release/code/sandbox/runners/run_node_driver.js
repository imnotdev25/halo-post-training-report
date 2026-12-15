// Node solution runner: stdin JSON -> solve(value) -> stdout JSON.
// Usage: node run_node_driver.js /path/to/solution.js < input.json

const path = require("path");

function main() {
  const solutionPath = path.resolve(process.argv[2]);
  const { solve } = require(solutionPath);
  let data = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => (data += chunk));
  process.stdin.on("end", () => {
    try {
      const value = JSON.parse(data);
      const out = solve(value);
      if (out === undefined) {
        process.stderr.write("solve returned undefined");
        process.exit(3);
      }
      process.stdout.write(JSON.stringify(out));
    } catch (err) {
      process.stderr.write(String(err && err.stack ? err.stack : err));
      process.exit(4);
    }
  });
}

main();
