import assert from 'node:assert/strict';
import { PassThrough } from 'node:stream';
import { IncomingMessage, ServerResponse } from 'node:http';
import sharp from 'sharp';
import { processImageToPixelGrid } from '../src/pixelate.js';
import { extractGifFrames, processGifToSpriteSheet } from '../src/gifSprites.js';
import { createPixoneServer } from '../server.js';

async function createTestRectImage(width = 480, height = 360, transparentBg = false) {
  const bg = transparentBg ? '' : `<rect width="100%" height="100%" fill="#355070"/>`;
  const svg = `
    <svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg">
      ${bg}
      <circle cx="${width / 2}" cy="${height / 2}" r="110" fill="#f29e56"/>
      <circle cx="${width / 2 - 35}" cy="${height / 2 - 20}" r="14" fill="#1d222b"/>
      <circle cx="${width / 2 + 35}" cy="${height / 2 - 20}" r="14" fill="#1d222b"/>
      <polygon points="${width / 2 - 12},${height / 2 + 5} ${width / 2 + 12},${height / 2 + 5} ${width / 2},${height / 2 + 20}" fill="#e56b8c"/>
    </svg>
  `;
  return sharp(Buffer.from(svg)).png().toBuffer();
}

async function createTestAnimatedWebp(frameCount = 4, size = 64) {
  const gifBuffer = await createTestAnimatedGif(frameCount, size);
  return sharp(gifBuffer, { animated: true, pages: -1 }).webp({ loop: 0 }).toBuffer();
}

async function createTestAnimatedGif(frameCount = 4, size = 64) {
  const frameBuffers = [];
  for (let i = 0; i < frameCount; i++) {
    const offset = Math.round((i / Math.max(1, frameCount - 1)) * 20);
    const svg = `
      <svg width="${size}" height="${size}" xmlns="http://www.w3.org/2000/svg">
        <rect width="100%" height="100%" fill="#1d3557"/>
        <circle cx="${22 + offset}" cy="${32}" r="14" fill="#e63946"/>
        <rect x="${40}" y="${20}" width="12" height="24" fill="#a8dadc"/>
      </svg>
    `;
    frameBuffers.push(await sharp(Buffer.from(svg)).ensureAlpha().png().toBuffer());
  }

  const stackedRaw = await sharp({
    create: {
      width: size,
      height: size * frameCount,
      channels: 4,
      background: { r: 0, g: 0, b: 0, alpha: 0 },
    },
  })
    .composite(
      frameBuffers.map((input, index) => ({
        input,
        left: 0,
        top: index * size,
      }))
    )
    .raw()
    .toBuffer();

  // pageHeight on raw input is required for sharp to emit a true multi-page GIF.
  return sharp(stackedRaw, {
    raw: {
      width: size,
      height: size * frameCount,
      channels: 4,
      pageHeight: size,
    },
  })
    .gif({
      delay: Array(frameCount).fill(80),
      loop: 0,
    })
    .toBuffer();
}

function dispatchMockRequest(server, method, url, bodyString = '') {
  return new Promise((resolve, reject) => {
    const socket = new PassThrough();
    const req = new IncomingMessage(socket);
    req.method = method;
    req.url = url;
    req.headers = bodyString ? { 'content-type': 'application/json' } : {};

    const res = new ServerResponse(req);
    const chunks = [];
    res.write = (chunk) => {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      return true;
    };
    res.end = (chunk) => {
      if (chunk) {
        chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
      }
      resolve({
        status: res.statusCode,
        body: Buffer.concat(chunks).toString('utf8'),
      });
    };

    server.emit('request', req, res);
    if (bodyString) {
      req.push(bodyString);
    }
    req.push(null);
    req.on('error', reject);
  });
}

async function runTests() {
  const testBuffer = await createTestRectImage(480, 360, false);
  const transparentSpriteBuffer = await createTestRectImage(480, 360, true);

  // 1. Test baseline 64x64 centre crop + lanczos3 + 16-color palette
  const res64 = await processImageToPixelGrid(testBuffer, {
    gridSize: 64,
    cropMode: 'centre',
    kernel: 'lanczos3',
    maxColors: 16,
    includeGrid: true,
  });

  assert.equal(res64.input.width, 480);
  assert.equal(res64.input.height, 360);
  assert.equal(res64.crop.side, 360);
  assert.equal(res64.output.gridSize, 64);
  assert.equal(res64.output.grid.length, 64);
  assert.equal(res64.output.grid[0].length, 64);
  assert.ok(res64.output.uniqueColors <= 16, `Expected <= 16 colors, got ${res64.output.uniqueColors}`);
  assert.ok(res64.output.dataUrl.startsWith('data:image/png;base64,'));

  // 1b. contain mode must keep the full image (pad to longer side, never cut)
  const resContain = await processImageToPixelGrid(testBuffer, {
    gridSize: 64,
    cropMode: 'contain',
    kernel: 'nearest',
    maxColors: null,
    includeGrid: true,
  });
  assert.equal(resContain.crop.side, 480);
  assert.equal(resContain.crop.mode, 'contain');

  // 1c. already-square images must pass through without cover-cropping
  const squareBuf = await sharp({
    create: { width: 128, height: 128, channels: 4, background: { r: 20, g: 40, b: 80, alpha: 255 } },
  })
    .png()
    .toBuffer();
  const resSquare = await processImageToPixelGrid(squareBuf, {
    gridSize: 32,
    cropMode: 'centre',
    includeGrid: true,
  });
  assert.equal(resSquare.input.width, 128);
  assert.equal(resSquare.input.height, 128);
  assert.equal(resSquare.crop.side, 128);

  // 2. Test 16x16 attention crop + nearest kernel + unlimited colors
  const res16 = await processImageToPixelGrid(testBuffer, {
    gridSize: 16,
    cropMode: 'attention',
    kernel: 'nearest',
    maxColors: null,
    includeGrid: true,
  });

  assert.equal(res16.crop.side, 360);
  assert.equal(res16.output.gridSize, 16);
  assert.equal(res16.output.grid.length, 16);

  // 3. Test transparent sprite without outline vs with Kuwahara + Sobel darken + Sel-Out
  const noOutline = await processImageToPixelGrid(transparentSpriteBuffer, {
    gridSize: 64,
    smoothMode: 'kuwahara',
    smoothRadius: 2,
    detailMode: 'darken',
    edgeThreshold: 25,
    lineStrength: 0.7,
    thinLines: true,
    outlineMode: 'none',
    maxColors: 16,
    includeGrid: true,
  });

  const hybridKuwahara = await processImageToPixelGrid(transparentSpriteBuffer, {
    gridSize: 64,
    smoothMode: 'kuwahara',
    smoothRadius: 2,
    detailMode: 'darken',
    edgeThreshold: 25,
    lineStrength: 0.7,
    thinLines: true,
    outlineMode: 'selout',
    outlineNeighbors: 4,
    maxColors: 16,
    includeGrid: true,
  });

  assert.ok(noOutline.output.emptyCells > 0);
  assert.ok(
    hybridKuwahara.output.emptyCells < noOutline.output.emptyCells,
    'Sel-Out silhouette outline should fill transparent border cells around sprite'
  );
  assert.ok(hybridKuwahara.timingMs.smooth > 0);
  assert.ok(hybridKuwahara.timingMs.edges > 0);
  assert.ok(hybridKuwahara.timingMs.outline > 0);

  // 4. Test Bilateral + Sketch + Solid Black 8-neighbor outline
  const hybridBilateral = await processImageToPixelGrid(transparentSpriteBuffer, {
    gridSize: 32,
    smoothMode: 'bilateral',
    smoothRadius: 2,
    detailMode: 'sketch',
    edgeThreshold: 25,
    lineStrength: 0.8,
    outlineMode: 'black',
    outlineNeighbors: 8,
    includeGrid: true,
  });
  assert.equal(hybridBilateral.output.gridSize, 32);
  assert.ok(hybridBilateral.output.palette.includes('#0c0e14'));

  // 4b. Test eye sclera + white glint preservation under Kuwahara + Sobel darken
  const eyeSvg = `
    <svg width="256" height="256" xmlns="http://www.w3.org/2000/svg">
      <rect width="256" height="256" fill="#e8a982"/>
      <!-- Dark upper eyelash -->
      <rect x="92" y="106" width="32" height="5" fill="#1e1518"/>
      <!-- White sclera + brown iris + small white glint -->
      <rect x="94" y="111" width="28" height="10" fill="#ffffff"/>
      <circle cx="109" cy="116" r="6" fill="#6b3219"/>
      <circle cx="107" cy="114" r="2.5" fill="#ffffff"/>
    </svg>
  `;
  const eyeBuf = await sharp(Buffer.from(eyeSvg)).png().toBuffer();
  const eyePreserved = await processImageToPixelGrid(eyeBuf, {
    gridSize: 64,
    smoothMode: 'kuwahara',
    smoothRadius: 2,
    detailMode: 'darken',
    edgeThreshold: 25,
    lineStrength: 0.7,
    highlightPreserve: 0.85,
    maxColors: 16,
    includeGrid: true,
  });

  let brightEyeCells = 0;
  for (let y = 25; y <= 33; y++) {
    for (let x = 22; x <= 32; x++) {
      const hex = eyePreserved.output.grid[y][x];
      if (!hex) continue;
      const r = parseInt(hex.slice(1, 3), 16);
      const g = parseInt(hex.slice(3, 5), 16);
      const b = parseInt(hex.slice(5, 7), 16);
      if (r >= 205 && g >= 205 && b >= 205) {
        brightEyeCells++;
      }
    }
  }
  assert.ok(
    brightEyeCells >= 2,
    `Expected bright white sclera/highlight cells in eye region, found ${brightEyeCells}`
  );

  // 4c. Test region-scoped highlight preservation (left spot selected, right spot excluded)
  const twoSpotsSvg = `
    <svg width="256" height="256" xmlns="http://www.w3.org/2000/svg">
      <rect width="256" height="256" fill="#6b3219"/>
      <!-- Left white glint around x=64, y=128 (norm x=0.25, y=0.50) -->
      <circle cx="64" cy="128" r="2.5" fill="#ffffff"/>
      <!-- Right white glint around x=192, y=128 (norm x=0.75, y=0.50) -->
      <circle cx="192" cy="128" r="2.5" fill="#ffffff"/>
    </svg>
  `;
  const twoSpotsBuf = await sharp(Buffer.from(twoSpotsSvg)).png().toBuffer();

  const leftOnlyRes = await processImageToPixelGrid(twoSpotsBuf, {
    gridSize: 64,
    smoothMode: 'kuwahara',
    smoothRadius: 2,
    detailMode: 'darken',
    highlightPreserve: 0.9,
    highlightRegions: [{ x: 0.2, y: 0.45, w: 0.1, h: 0.1 }],
    includeGrid: true,
  });

  const countBrightInBox = (grid, x0, x1, y0, y1) => {
    let n = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const hex = grid[y][x];
        if (!hex) continue;
        const r = parseInt(hex.slice(1, 3), 16);
        const g = parseInt(hex.slice(3, 5), 16);
        const b = parseInt(hex.slice(5, 7), 16);
        if (r >= 200 && g >= 200 && b >= 200) n++;
      }
    }
    return n;
  };

  assert.ok(countBrightInBox(leftOnlyRes.output.grid, 13, 19, 29, 35) >= 1, 'Left selected region should keep white glint');
  assert.equal(countBrightInBox(leftOnlyRes.output.grid, 45, 51, 29, 35), 0, 'Right unselected region should not restore white glint');

  const pausedRegionRes = await processImageToPixelGrid(twoSpotsBuf, {
    gridSize: 64,
    smoothMode: 'kuwahara',
    smoothRadius: 2,
    detailMode: 'darken',
    highlightPreserve: 0.9,
    highlightRegions: [],
    includeGrid: true,
  });
  assert.equal(countBrightInBox(pausedRegionRes.output.grid, 13, 19, 29, 35), 0, 'Empty region list should pause highlight restoration');

  // 5. GIF frame extraction + sprite sheet (same settings applied to all frames)
  const gifBuffer = await createTestAnimatedGif(4, 64);
  const extracted = await extractGifFrames(gifBuffer);
  assert.equal(extracted.frames.length, 4);
  assert.equal(extracted.input.format, 'gif');
  assert.ok(extracted.frames[0].dataUrl.startsWith('data:image/png;base64,'));

  const sheet = await processGifToSpriteSheet(gifBuffer, {
    gridSize: 16,
    cropMode: 'centre',
    kernel: 'nearest',
    maxColors: 8,
    smoothMode: 'none',
    detailMode: 'off',
    outlineMode: 'none',
    sheetColumns: 2,
    includeFramePreviews: true,
  });
  assert.equal(sheet.frameCount, 4);
  assert.equal(sheet.spriteSheet.columns, 2);
  assert.equal(sheet.spriteSheet.rows, 2);
  assert.equal(sheet.spriteSheet.cellSize, 16);
  assert.equal(sheet.spriteSheet.width, 32);
  assert.equal(sheet.spriteSheet.height, 32);
  assert.equal(sheet.stripSheet.columns, 4);
  assert.equal(sheet.stripSheet.width, 64);
  assert.ok(sheet.spriteSheet.dataUrl.startsWith('data:image/png;base64,'));
  assert.equal(sheet.firstFrame.output.gridSize, 16);
  assert.equal(sheet.frames.length, 4);

  // 5b. Animated WebP uses the same frame extraction and sprite sheet path
  const webpBuffer = await createTestAnimatedWebp(4, 64);
  const webpExtracted = await extractGifFrames(webpBuffer);
  assert.equal(webpExtracted.input.format, 'webp');
  assert.equal(webpExtracted.frames.length, 4);
  assert.ok(webpExtracted.frames[0].dataUrl.startsWith('data:image/png;base64,'));
  const webpSheet = await processGifToSpriteSheet(webpBuffer, {
    gridSize: 16,
    cropMode: 'contain',
    kernel: 'nearest',
    maxColors: 8,
    sheetColumns: 2,
    includeFramePreviews: false,
  });
  assert.equal(webpSheet.frameCount, 4);
  assert.equal(webpSheet.spriteSheet.columns, 2);
  assert.ok(webpSheet.spriteSheet.dataUrl.startsWith('data:image/png;base64,'));

  // 6. Test HTTP server routes without requiring loopback socket permissions
  const server = createPixoneServer();

  const htmlRes = await dispatchMockRequest(server, 'GET', '/');
  assert.equal(htmlRes.status, 200);
  assert.ok(htmlRes.body.includes('Photo → Pixel'));
  assert.ok(htmlRes.body.includes('GIF → Pixel GIF'));
  assert.ok(htmlRes.body.includes('Animated GIF or WebP in, pixel animation out'));
  assert.ok(htmlRes.body.includes('Optional settings'));

  const healthRes = await dispatchMockRequest(server, 'GET', '/api/health');
  assert.equal(healthRes.status, 200);
  const healthJson = JSON.parse(healthRes.body);
  assert.equal(healthJson.ok, true);
  assert.ok(typeof healthJson.version === 'string' && healthJson.version.length > 0);
  assert.ok(htmlRes.body.includes(`v${healthJson.version}`));

  const apiRes = await dispatchMockRequest(
    server,
    'POST',
    '/api/pixelate',
    JSON.stringify({
      imageBase64: `data:image/png;base64,${transparentSpriteBuffer.toString('base64')}`,
      gridSize: 64,
      cropMode: 'centre',
      kernel: 'lanczos3',
      maxColors: 16,
      smoothMode: 'kuwahara',
      smoothRadius: 2,
      detailMode: 'darken',
      edgeThreshold: 30,
      lineStrength: 0.65,
      thinLines: true,
      outlineMode: 'selout',
      outlineNeighbors: 4,
      includeGrid: true,
    })
  );
  assert.equal(apiRes.status, 200);
  const apiJson = JSON.parse(apiRes.body);
  assert.equal(apiJson.output.gridSize, 64);
  assert.equal(apiJson.output.smoothMode, 'kuwahara');
  assert.equal(apiJson.output.detailMode, 'darken');
  assert.equal(apiJson.output.outlineMode, 'selout');

  const gifFramesRes = await dispatchMockRequest(
    server,
    'POST',
    '/api/gif/frames',
    JSON.stringify({
      imageBase64: `data:image/gif;base64,${gifBuffer.toString('base64')}`,
    })
  );
  assert.equal(gifFramesRes.status, 200);
  const gifFramesJson = JSON.parse(gifFramesRes.body);
  assert.equal(gifFramesJson.frameCount, 4);
  assert.ok(gifFramesJson.firstFrameDataUrl.startsWith('data:image/png;base64,'));

  const gifSheetRes = await dispatchMockRequest(
    server,
    'POST',
    '/api/gif/spritesheet',
    JSON.stringify({
      imageBase64: `data:image/gif;base64,${gifBuffer.toString('base64')}`,
      gridSize: 16,
      kernel: 'nearest',
      maxColors: 8,
      sheetColumns: 2,
      includeFramePreviews: false,
    })
  );
  assert.equal(gifSheetRes.status, 200);
  const gifSheetJson = JSON.parse(gifSheetRes.body);
  assert.equal(gifSheetJson.frameCount, 4);
  assert.equal(gifSheetJson.spriteSheet.columns, 2);
  assert.ok(gifSheetJson.spriteSheet.dataUrl.startsWith('data:image/png;base64,'));

  console.log('Benchmark (baseline 64x64, 16 colors):', res64.timingMs);
  console.log('Benchmark (hybrid Kuwahara + Sobel + Sel-Out 64x64):', apiJson.timingMs);
  console.log('Benchmark (hybrid Bilateral + Sketch + Black outline 32x32):', hybridBilateral.timingMs);
  console.log('Benchmark (GIF 4-frame sprite sheet 16x16):', sheet.timingMs);
  console.log('All Pixone verification checks passed.');
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
