import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { processImageToPixelGrid } from './src/pixelate.js';
import { extractGifFrames, processGifToSpriteSheet } from './src/gifSprites.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PUBLIC_DIR = path.join(__dirname, 'public');
const MAX_BODY_BYTES = 25 * 1024 * 1024; // 25 MB

const packageJson = JSON.parse(
  await fs.readFile(path.join(__dirname, 'package.json'), 'utf8')
);
export const PIXONE_VERSION = packageJson.version || '0.0.0';

function injectVersion(html) {
  return html
    .replaceAll('__PIXONE_VERSION__', PIXONE_VERSION)
    .replaceAll('{{PIXONE_VERSION}}', PIXONE_VERSION);
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function readRequestBuffer(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalBytes = 0;

    req.on('data', (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > MAX_BODY_BYTES) {
        const err = new Error('Payload too large (max 25MB)');
        err.statusCode = 413;
        req.destroy(err);
        reject(err);
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

async function readRequestBody(req) {
  return (await readRequestBuffer(req)).toString('utf8');
}

function parseJsonBody(rawBody) {
  try {
    return JSON.parse(rawBody);
  } catch {
    const err = new Error('Invalid JSON request body');
    err.statusCode = 400;
    throw err;
  }
}

async function readGifUpload(req) {
  const contentType = String(req.headers['content-type'] || '').toLowerCase();
  if (contentType.includes('application/json')) {
    const parsed = parseJsonBody(await readRequestBody(req));
    return { imageBuffer: decodeImageBase64(parsed.imageBase64), options: parsed };
  }

  const imageBuffer = await readRequestBuffer(req);
  if (!imageBuffer.length) {
    throw Object.assign(new Error('Animation upload is empty'), { statusCode: 400 });
  }

  let options = {};
  const optionsHeader = req.headers['x-pixone-options'];
  if (typeof optionsHeader === 'string' && optionsHeader.trim()) {
    options = parseJsonBody(optionsHeader);
  }
  return { imageBuffer, options };
}

const STATIC_TYPES = {
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
};

async function tryServePublicFile(reqUrl, res) {
  const relative = decodeURIComponent(reqUrl.pathname).replace(/^\/+/, '');
  if (!relative || relative.includes('\0')) return false;
  const filePath = path.normalize(path.join(PUBLIC_DIR, relative));
  if (!filePath.startsWith(PUBLIC_DIR)) return false;
  const ext = path.extname(filePath).toLowerCase();
  const mime = STATIC_TYPES[ext];
  if (!mime) return false;
  try {
    const data = await fs.readFile(filePath);
    res.writeHead(200, { 'Content-Type': mime, 'Cache-Control': 'public, max-age=3600' });
    res.end(data);
    return true;
  } catch {
    return false;
  }
}

function decodeImageBase64(input) {
  if (typeof input !== 'string' || input.trim().length === 0) {
    throw new Error('Missing imageBase64 string');
  }
  const commaIdx = input.indexOf(',');
  const base64Part = input.startsWith('data:') && commaIdx !== -1 ? input.slice(commaIdx + 1) : input;
  const buffer = Buffer.from(base64Part, 'base64');
  if (buffer.length === 0) {
    throw new Error('Decoded image buffer is empty');
  }
  return buffer;
}

export function createPixoneServer() {
  return http.createServer(async (req, res) => {
    const reqUrl = new URL(req.url || '/', 'http://localhost');

    if (req.method === 'GET' && (reqUrl.pathname === '/' || reqUrl.pathname === '/index.html')) {
      try {
        const html = injectVersion(await fs.readFile(path.join(PUBLIC_DIR, 'index.html'), 'utf8'));
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(html);
      } catch (err) {
        sendJson(res, 500, { error: 'Failed to load UI', detail: err.message });
      }
      return;
    }

    if (req.method === 'GET' && reqUrl.pathname === '/api/health') {
      sendJson(res, 200, { ok: true, service: 'pixone', version: PIXONE_VERSION });
      return;
    }

    if (req.method === 'GET') {
      const served = await tryServePublicFile(reqUrl, res);
      if (served) return;
    }

    if (req.method === 'POST' && reqUrl.pathname === '/api/pixelate') {
      try {
        const rawBody = await readRequestBody(req);
        let parsed;
        try {
          parsed = JSON.parse(rawBody);
        } catch {
          sendJson(res, 400, { error: 'Invalid JSON request body' });
          return;
        }

        const imageBuffer = decodeImageBase64(parsed.imageBase64);
        const result = await processImageToPixelGrid(imageBuffer, {
          gridSize: parsed.gridSize,
          cropMode: parsed.cropMode,
          kernel: parsed.kernel,
          maxColors: parsed.maxColors,
          dither: parsed.dither,
          includeGrid: parsed.includeGrid,
          smoothMode: parsed.smoothMode,
          smoothRadius: parsed.smoothRadius,
          detailMode: parsed.detailMode,
          edgeThreshold: parsed.edgeThreshold,
          lineStrength: parsed.lineStrength,
          thinLines: parsed.thinLines,
          outlineMode: parsed.outlineMode,
          outlineNeighbors: parsed.outlineNeighbors,
          highlightPreserve: parsed.highlightPreserve,
          highlightRegions: parsed.highlightRegions,
        });

        sendJson(res, 200, result);
      } catch (err) {
        const status = err.statusCode || 400;
        sendJson(res, status, { error: err.message || 'Image processing failed' });
      }
      return;
    }

    // Split a GIF into frames; first frame is returned for panel editing.
    if (req.method === 'POST' && reqUrl.pathname === '/api/gif/frames') {
      try {
        const { imageBuffer, options: parsed } = await readGifUpload(req);
        const extracted = await extractGifFrames(imageBuffer, { maxFrames: parsed.maxFrames });
        sendJson(res, 200, {
          input: extracted.input,
          delays: extracted.delays,
          frameCount: extracted.frames.length,
          firstFrameDataUrl: extracted.frames[0].dataUrl,
          frames: extracted.frames.map((frame) => ({
            index: frame.index,
            delayMs: frame.delayMs,
            width: frame.width,
            height: frame.height,
            bytes: frame.bytes,
            dataUrl: frame.dataUrl,
          })),
        });
      } catch (err) {
        const status = err.statusCode || 400;
        sendJson(res, status, { error: err.message || 'GIF frame extraction failed' });
      }
      return;
    }

    // Apply the same panel settings used on frame 0 to every GIF frame → sprite sheets.
    if (req.method === 'POST' && reqUrl.pathname === '/api/gif/spritesheet') {
      try {
        const { imageBuffer, options: parsed } = await readGifUpload(req);
        console.log(`GIF spritesheet start: ${imageBuffer.length} bytes`);
        const result = await processGifToSpriteSheet(imageBuffer, {
          gridSize: parsed.gridSize,
          cropMode: parsed.cropMode,
          kernel: parsed.kernel,
          maxColors: parsed.maxColors,
          dither: parsed.dither,
          smoothMode: parsed.smoothMode,
          smoothRadius: parsed.smoothRadius,
          detailMode: parsed.detailMode,
          edgeThreshold: parsed.edgeThreshold,
          lineStrength: parsed.lineStrength,
          thinLines: parsed.thinLines,
          outlineMode: parsed.outlineMode,
          outlineNeighbors: parsed.outlineNeighbors,
          highlightPreserve: parsed.highlightPreserve,
          highlightRegions: parsed.highlightRegions,
          sheetColumns: parsed.sheetColumns,
          maxFrames: parsed.maxFrames,
          includeFrameGrids: parsed.includeFrameGrids,
          includeFramePreviews: parsed.includeFramePreviews,
        });

        console.log(
          `GIF spritesheet done: ${result.frameCount} frames in ${result.timingMs.total} ms`
        );
        sendJson(res, 200, result);
      } catch (err) {
        const status = err.statusCode || 400;
        sendJson(res, status, { error: err.message || 'GIF sprite sheet processing failed' });
      }
      return;
    }

    sendJson(res, 404, { error: 'Not found' });
  });
}

const isMainModule =
  process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isMainModule) {
  const port = Number(process.env.PORT) || 3456;
  // Render (and most hosts) require binding to 0.0.0.0; keep localhost for local dev.
  const host = process.env.HOST || (process.env.RENDER ? '0.0.0.0' : '127.0.0.1');
  const server = createPixoneServer();
  server.listen(port, host, () => {
    console.log(`Pixone test server running at http://${host}:${port}`);
  });
}
