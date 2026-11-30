import { connect } from "cloudflare:sockets";

const STREAMS = [
  "http://stream-mystic-river-mouth.gangwisch.us/mjpg/video.mjpg",
  "http://stream-nyc-trucks.gangwisch.us:8091/?action=stream",
  "http://stream-nyc-exercise-bike.gangwisch.us:8080/?action=stream",
  "http://stream-nyc-roof-trees.gangwisch.us/nph-jpeg.cgi?0",
  "http://stream-nyc-street0.gangwisch.us:8082/mjpg/video.mjpg",
  "http://stream-nyc-lobby0.gangwisch.us/mjpg/video.mjpg",
  "http://stream-nyc-beach.gangwisch.us:1024/mjpg/video.mjpg"
];

export default {
  async fetch(request) {
    const reqUrl = new URL(request.url);
    const camParam = parseInt(reqUrl.searchParams.get("cam"), 10);

    const index = (!isNaN(camParam) && camParam >= 0 && camParam < STREAMS.length)
      ? camParam
      : Math.floor(Math.random() * STREAMS.length);

    const targetUrl = new URL(STREAMS[index]);
    const port = targetUrl.port ? parseInt(targetUrl.port, 10) : 80;

    // 1. Standard Port 80: Use normal fetch()
    if (port === 80) {
      const response = await fetch(targetUrl.toString(), {
        headers: { "User-Agent": "Mozilla/5.0" }
      });

      const newHeaders = new Headers(response.headers);
      newHeaders.set("Access-Control-Allow-Origin", "*");
      newHeaders.set("Cache-Control", "no-store, no-cache, must-revalidate");

      return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers: newHeaders
      });
    }

    // 2. Non-Standard Ports (8091, 8080, 8082, 1024): Use raw TCP Socket
    const pathAndQuery = targetUrl.pathname + targetUrl.search;
    const socket = connect({
      hostname: targetUrl.hostname,
      port: port
    });

    const writer = socket.writable.getWriter();
    const httpRequest =
      `GET ${pathAndQuery} HTTP/1.1\r\n` +
      `Host: ${targetUrl.host}\r\n` +
      `User-Agent: Mozilla/5.0\r\n` +
      `Accept: */*\r\n` +
      `Connection: close\r\n\r\n`;

    await writer.write(new TextEncoder().encode(httpRequest));
    writer.releaseLock();

    const reader = socket.readable.getReader();
    let headerBuffer = new Uint8Array(0);
    let contentType = "multipart/x-mixed-replace; boundary=myboundary";
    let initialBodyChunk = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      const combined = new Uint8Array(headerBuffer.length + value.length);
      combined.set(headerBuffer);
      combined.set(value, headerBuffer.length);
      headerBuffer = combined;

      const headerEndIdx = findHeaderEnd(headerBuffer);
      if (headerEndIdx !== -1) {
        const headerText = new TextDecoder().decode(headerBuffer.slice(0, headerEndIdx));
        const match = headerText.match(/content-type:\s*([^\r\n]+)/i);
        if (match) {
          contentType = match[1].trim();
        }
        initialBodyChunk = headerBuffer.slice(headerEndIdx + 4);
        break;
      }
    }

    const stream = new ReadableStream({
      start(controller) {
        if (initialBodyChunk && initialBodyChunk.length > 0) {
          controller.enqueue(initialBodyChunk);
        }
      },
      async pull(controller) {
        try {
          const { value, done } = await reader.read();
          if (done) {
            controller.close();
          } else {
            controller.enqueue(value);
          }
        } catch (err) {
          controller.error(err);
        }
      },
      cancel() {
        reader.cancel();
      }
    });

    return new Response(stream, {
      status: 200,
      headers: {
        "Content-Type": contentType,
        "Access-Control-Allow-Origin": "*",
        "Cache-Control": "no-store, no-cache, must-revalidate"
      }
    });
  }
};

function findHeaderEnd(buf) {
  for (let i = 0; i <= buf.length - 4; i++) {
    if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) {
      return i;
    }
  }
  return -1;
}
