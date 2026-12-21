import sharp from 'sharp';
import { performance } from 'node:perf_hooks';
import { processImageToPixelGrid } from './pixelate.js';

export const MAX_GIF_FRAMES = 64;
export const MAX_SHEET_COLUMNS = 16;

/**
 * Extract individual GIF (or animated WebP) frames as PNG buffers.
 * Returns frame images, delays, and animation metadata.
 */
export async function extractGifFrames(inputBuffer, { maxFrames = MAX_GIF_FRAMES, includeDataUrls = true } = {}) {
  const meta = await sharp(inputBuffer, { animated: true, pages: -1 }).metadata();
  const format = meta.format || 'unknown';

  if (format !== 'gif' && format !== 'webp') {
    throw Object.assign(new Error('Input must be an animated GIF or animated WebP'), {
      statusCode: 400,
    });
  }

  const pageCount = Math.max(1, meta.pages || 1);
  if (pageCount < 2 && format === 'gif') {
    // Still allow single-frame GIFs so the UI can treat them as a 1-frame sheet.
  }

  const frameLimit = Math.max(1, Math.min(maxFrames, Math.round(Number(maxFrames) || MAX_GIF_FRAMES)));
  const pages = Math.min(pageCount, frameLimit);
  const delays = Array.isArray(meta.delay) ? meta.delay.slice(0, pages) : [];
  while (delays.length < pages) {
    delays.push(delays.length > 0 ? delays[delays.length - 1] : 100);
  }

  const frames = [];
  for (let i = 0; i < pages; i++) {
    const pngBuffer = await sharp(inputBuffer, { page: i }).ensureAlpha().png().toBuffer();
    const frameMeta = await sharp(pngBuffer).metadata();
    frames.push({
      index: i,
      delayMs: delays[i],
      width: frameMeta.width,
      height: frameMeta.height,
      bytes: pngBuffer.length,
      buffer: pngBuffer,
      dataUrl: includeDataUrls ? `data:image/png;base64,${pngBuffer.toString('base64')}` : undefined,
    });
  }

  return {
    input: {
      width: meta.width,
      height: meta.pageHeight || meta.height,
      format,
      bytes: inputBuffer.length,
      pages: pageCount,
      loop: meta.loop ?? 0,
      truncated: pageCount > pages,
    },
    frames,
    delays,
  };
}

/**
 * Pack processed frame PNG buffers into a transparent sprite sheet grid.
 */
export async function assembleSpriteSheet(frameBuffers, { columns, cellSize } = {}) {
  if (!Array.isArray(frameBuffers) || frameBuffers.length === 0) {
    throw new Error('No frames to assemble into a sprite sheet');
  }

  const size = Math.max(1, Math.round(Number(cellSize) || 64));
  const autoCols = Math.ceil(Math.sqrt(frameBuffers.length));
  const cols = Math.max(
    1,
    Math.min(MAX_SHEET_COLUMNS, Math.round(Number(columns) || autoCols) || autoCols)
  );
  const rows = Math.ceil(frameBuffers.length / cols);
  const sheetWidth = cols * size;
  const sheetHeight = rows * size;

  const composites = [];
  for (let i = 0; i < frameBuffers.length; i++) {
    const resized = await sharp(frameBuffers[i])
      .ensureAlpha()
      .resize(size, size, { fit: 'fill', kernel: 'nearest' })
      .png()
      .toBuffer();

    composites.push({
      input: resized,
      left: (i % cols) * size,
      top: Math.floor(i / cols) * size,
    });
  }

  const sheetBuffer = await sharp({
    create: {
      width: sheetWidth,
      height: sheetHeight,
      channels: 4,
      background: { r: 0, g: 0, b: 0, alpha: 0 },
    },
  })
    .composite(composites)
    .png()
    .toBuffer();

  return {
    columns: cols,
    rows,
    cellSize: size,
    width: sheetWidth,
    height: sheetHeight,
    bytes: sheetBuffer.length,
    buffer: sheetBuffer,
    dataUrl: `data:image/png;base64,${sheetBuffer.toString('base64')}`,
  };
}

/**
 * Process every GIF frame with the same pixelate options used on the first frame,
 * then pack the results into a sprite sheet.
 */
export async function processGifToSpriteSheet(inputBuffer, options = {}) {
  const totalStart = performance.now();
  const includeFrameGrids = Boolean(options.includeFrameGrids);
  const includeFramePreviews = options.includeFramePreviews !== false;
  const sheetColumns =
    options.sheetColumns !== null && options.sheetColumns !== undefined && options.sheetColumns !== ''
      ? Number(options.sheetColumns)
      : null;

  const extracted = await extractGifFrames(inputBuffer, {
    maxFrames: options.maxFrames,
    includeDataUrls: false,
  });
  const frameResults = [];
  const processedPngs = [];
  let firstFrameResult = null;

  for (const frame of extracted.frames) {
    const result = await processImageToPixelGrid(frame.buffer, {
      ...options,
      includeGrid: includeFrameGrids || frame.index === 0,
    });

    if (frame.index === 0) {
      firstFrameResult = result;
    }

    const pngBase64 = result.output.dataUrl.replace(/^data:image\/png;base64,/, '');
    processedPngs.push(Buffer.from(pngBase64, 'base64'));

    frameResults.push({
      index: frame.index,
      delayMs: frame.delayMs,
      uniqueColors: result.output.uniqueColors,
      emptyCells: result.output.emptyCells,
      timingMs: result.timingMs.total,
      dataUrl: includeFramePreviews ? result.output.dataUrl : undefined,
      grid: includeFrameGrids ? result.output.grid : undefined,
    });
  }

  const sheet = await assembleSpriteSheet(processedPngs, {
    columns: sheetColumns,
    cellSize: firstFrameResult.output.gridSize,
  });

  // Also build a horizontal strip (useful for some engines / importers)
  const strip = await assembleSpriteSheet(processedPngs, {
    columns: processedPngs.length,
    cellSize: firstFrameResult.output.gridSize,
  });

  const totalMs = performance.now() - totalStart;

  return {
    input: extracted.input,
    delays: extracted.delays,
    frameCount: extracted.frames.length,
    firstFrame: {
      crop: firstFrameResult.crop,
      output: {
        ...firstFrameResult.output,
        // Keep first-frame grid available for the main panel editor.
        grid: firstFrameResult.output.grid,
      },
      timingMs: firstFrameResult.timingMs,
    },
    frames: frameResults,
    spriteSheet: {
      columns: sheet.columns,
      rows: sheet.rows,
      cellSize: sheet.cellSize,
      width: sheet.width,
      height: sheet.height,
      bytes: sheet.bytes,
      dataUrl: sheet.dataUrl,
    },
    stripSheet: {
      columns: strip.columns,
      rows: strip.rows,
      cellSize: strip.cellSize,
      width: strip.width,
      height: strip.height,
      bytes: strip.bytes,
      dataUrl: strip.dataUrl,
    },
    timingMs: {
      total: Number(totalMs.toFixed(2)),
      perFrameAvg: Number((totalMs / Math.max(1, extracted.frames.length)).toFixed(2)),
    },
  };
}
