import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { processImageToPixelGrid } from './src/pixelate.js';
import { extractGifFrames, processGifToSpriteSheet } from './src/gifSprites.js';
import { createImageSession, getImageSession } from './src/sessionStore.js';

function resolveImageBuffer(parsed) {
  if (parsed.sessionId) {
    const cached = getImageSession(parsed.sessionId);
    if (!cached) {
      const err = new Error('Session expired or missing — re-upload the image');
      err.statusCode = 404;
      throw err;
    }
    return cached;
  }
  return decodeImageBase64(parsed.imageBase64);
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PUBLIC_DIR = path.join(__dirname, 'public');
const MAX_BODY_BYTES = 25 * 1024 * 1024; // 25 MB

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function readRequestBody(req) {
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

    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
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
        const html = await fs.readFile(path.join(PUBLIC_DIR, 'index.html'), 'utf8');
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(html);
      } catch (err) {
        sendJson(res, 500, { error: 'Failed to load UI', detail: err.message });
      }
      return;
    }

    if (req.method === 'GET' && reqUrl.pathname === '/api/health') {
      sendJson(res, 200, { ok: true, service: 'pixone' });
      return;
    }

    // Upload once; later /api/pixelate calls reuse sessionId (avoids re-sending image).
    if (req.method === 'POST' && reqUrl.pathname === '/api/session') {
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
        const sessionId = createImageSession(imageBuffer);
        sendJson(res, 200, {
          sessionId,
          bytes: imageBuffer.length,
        });
      } catch (err) {
        const status = err.statusCode || 400;
        sendJson(res, status, { error: err.message || 'Failed to create image session' });
      }
      return;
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

        const imageBuffer = resolveImageBuffer(parsed);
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
          fastPreview: parsed.fastPreview,
        });

        // Slim response for interactive preview (drop huge grid unless requested).
        if (!parsed.includeGrid && result.output) {
          result.output.grid = null;
          if (Array.isArray(result.output.palette) && result.output.palette.length > 64) {
            result.output.palette = result.output.palette.slice(0, 64);
          }
        }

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
        const rawBody = await readRequestBody(req);
        let parsed;
        try {
          parsed = JSON.parse(rawBody);
        } catch {
          sendJson(res, 400, { error: 'Invalid JSON request body' });
          return;
        }

        const imageBuffer = decodeImageBase64(parsed.imageBase64);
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
        const rawBody = await readRequestBody(req);
        let parsed;
        try {
          parsed = JSON.parse(rawBody);
        } catch {
          sendJson(res, 400, { error: 'Invalid JSON request body' });
          return;
        }

        const imageBuffer = decodeImageBase64(parsed.imageBase64);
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
