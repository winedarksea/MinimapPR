// Starts minimappr-ffi/examples/phone_app_stand_in.rs: the phone app's own
// relay link and mesh device, so a check meets what a real phone sends.

const { spawn, spawnSync } = require("node:child_process");
const path = require("node:path");

const REPOSITORY_ROOT = path.resolve(__dirname, "../../..");
const EXAMPLE_BINARY = path.join(REPOSITORY_ROOT, "target/debug/examples/phone_app_stand_in");
const LINE_POLL_INTERVAL_MILLISECONDS = 50;

function buildPhoneAppStandIn() {
  const built = spawnSync("cargo", ["build", "-p", "minimappr-ffi", "--example", "phone_app_stand_in"], {
    cwd: REPOSITORY_ROOT,
    encoding: "utf8",
  });
  if (built.status !== 0) throw new Error(`the phone app stand-in did not build:\n${built.stderr || built.error}`);
}

// `command`: ["host"] or ["join", code]. `line(pattern)` waits for output.
function startPhoneApp(relayOrigin, command) {
  const child = spawn(EXAMPLE_BINARY, [relayOrigin, ...command], { stdio: ["pipe", "pipe", "pipe"] });
  let output = "";
  child.stdout.on("data", (bytes) => (output += bytes));
  child.stderr.on("data", (bytes) => (output += bytes));
  return {
    output: () => output,
    async line(pattern, timeoutMilliseconds) {
      const deadline = Date.now() + timeoutMilliseconds;
      while (Date.now() < deadline) {
        const match = output.match(pattern);
        if (match) return match;
        await new Promise((resolve) => setTimeout(resolve, LINE_POLL_INTERVAL_MILLISECONDS));
      }
      throw new Error(`the phone app never printed ${pattern}; it printed:\n${output}`);
    },
    // The stand-in ends when its input closes.
    stop: () => child.stdin.end(),
  };
}

module.exports = { buildPhoneAppStandIn, startPhoneApp };
