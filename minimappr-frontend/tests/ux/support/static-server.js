// Serves a built bundle with the path rules of `spa_fallback_404_handler` in minimappr/main.py.
// `ASSET_FILE_EXTENSIONS` is the list in minimappr/api/frontend_navigation.py; tests/test_spa_navigation_fallback.py compares them.
// A test server that answers every path with index.html would hide wrong asset addresses.
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");

const CONTENT_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".woff2": "font/woff2",
  ".json": "application/json",
  ".png": "image/png",
};

const ASSET_FILE_EXTENSIONS = new Set([
  ".html", ".js", ".mjs", ".css", ".map", ".wasm", ".json", ".webmanifest",
  ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".avif",
  ".woff", ".woff2", ".ttf", ".otf", ".pbf",
  ".wav", ".mp3", ".ogg", ".flac", ".mp4", ".webm",
  ".txt", ".md", ".xml", ".pdf", ".zip", ".gz", ".br",
]);

function sendJson(response, status, value) {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(value));
}

function sendFile(response, filePath) {
  response.writeHead(200, {
    "content-type": CONTENT_TYPES[path.extname(filePath)] || "application/octet-stream",
    "cache-control": "no-store",
  });
  fs.createReadStream(filePath).pipe(response);
}

function isFile(filePath) {
  return fs.existsSync(filePath) && fs.statSync(filePath).isFile();
}

/** What the server does with a GET: "file", "index" or "missing". */
function resolveRequestPath(bundleDirectory, requestPath) {
  const decodedPath = decodeURIComponent(requestPath);
  const filePath = path.resolve(bundleDirectory, `.${decodedPath}`);
  const insideBundle = filePath.startsWith(path.resolve(bundleDirectory) + path.sep);
  if (insideBundle && isFile(filePath)) return { kind: "file", filePath };
  const isNavigation =
    !decodedPath.startsWith("/api/") &&
    !decodedPath.startsWith("/ws/") &&
    !ASSET_FILE_EXTENSIONS.has(path.posix.extname(decodedPath).toLowerCase());
  if (decodedPath === "/" || isNavigation) {
    return { kind: "index", filePath: path.join(bundleDirectory, "index.html") };
  }
  return { kind: "missing" };
}

/** `answerApi(request) -> Promise<boolean>` may handle `/api/` requests; without it they are 404. */
async function startStaticServer({ bundleDirectory, port = 0, answerApi = null }) {
  if (!isFile(path.join(bundleDirectory, "index.html"))) {
    throw new Error(`No built bundle in ${bundleDirectory}. Build one, or set UX_BUNDLE_DIR.`);
  }
  const server = http.createServer(async (request, response) => {
    try {
      const requestPath = new URL(request.url, "http://localhost").pathname;
      if (answerApi && requestPath.startsWith("/api/") && (await answerApi(request, response))) return;
      const resolved =
        request.method === "GET" ? resolveRequestPath(bundleDirectory, requestPath) : { kind: "missing" };
      if (resolved.kind === "missing") return sendJson(response, 404, { detail: "Not Found" });
      return sendFile(response, resolved.filePath);
    } catch (error) {
      return sendJson(response, 400, { detail: String(error) });
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
  });
  return {
    url: `http://127.0.0.1:${server.address().port}`,
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections();
        server.close(resolve);
      }),
  };
}

module.exports = { startStaticServer, resolveRequestPath };
