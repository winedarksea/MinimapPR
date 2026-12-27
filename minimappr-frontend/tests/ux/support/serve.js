// `node tests/ux/support/serve.js [port]`: the built bundle with the scene behind it, for looking at
// it by hand or for tests that bring their own page. No /ws/live: the page shows "No live events".
const path = require("node:path");
const { ApiDouble, answerBody } = require("./api-double");
const { loadScene } = require("./scene");
const { startStaticServer } = require("./static-server");

async function main() {
  const api = new ApiDouble(loadScene());
  const server = await startStaticServer({
    bundleDirectory: path.resolve(process.env.UX_BUNDLE_DIR || path.join(__dirname, "..", "..", "..", "dist-check")),
    port: Number(process.argv[2] || 0),
    answerApi: async (request, response) => {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      const answer = await api.answer({
        method: request.method, url: `http://localhost${request.url}`, bodyText: Buffer.concat(chunks).toString(),
      });
      if (answer.status === 501) console.error("no answer for", request.method, request.url);
      response.writeHead(answer.status ?? 200, { "content-type": answer.contentType ?? "application/json" });
      response.end(answerBody(answer));
      return true;
    },
  });
  console.log(server.url);
}

main();
