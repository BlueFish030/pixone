import sharp from 'sharp';
import { performance } from 'node:perf_hooks';
import {
  applyKuwaharaFilter,
  applyBilateralFilter,
  computeSobelEdgeMap,
  poolEdgesToGrid,
  applyDetailLinesToGrid,
  preserveHighlightsInGrid,
  applySilhouetteOutline,
} from './filters.js';

export const ALLOWED_KERNELS = new Set(['nearest', 'cubic', 'mitchell', 'lanczos2', 'lanczos3']);
export const ALLOWED_CROP_MODES = new Set(['contain', 'centre', 'attention', 'entropy']);
export const COVER_CROP_MODES = new Set(['centre', 'attention', 'entropy']);
export const ALLOWED_SMOOTH_MODES = new Set(['none', 'kuwahara', 'bilateral']);
export const ALLOWED_DETAIL_MODES = new Set(['off', 'darken', 'ink', 'sketch']);
export const ALLOWED_OUTLINE_MODES = new Set(['none', 'black', 'selout']);

/**
 * Convert an RGBA tuple to a CSS hex string (#rrggbb or #rrggbbaa).
 * Transparent pixels (alpha === 0) return null to represent empty cells.
 */
function rgbaToHex(r, g, b, a) {
  if (a === 0) return null;
  const toHex = (n) => n.toString(16).padStart(2, '0');
  if (a === 255) {
    return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
  }
  return `#${toHex(r)}${toHex(g)}${toHex(b)}${toHex(a)}`;
}

/**
 * Crop an input image to a square, optionally apply edge-preserving smoothing,
 * shrink to gridSize x gridSize with optional Sobel max-pooled detail lines,
 * quantize to a limited palette, and optionally add a 1px silhouette outline.
 */
export async function processImageToPixelGrid(inputBuffer, options = {}) {
  const totalStart = performance.now();

  const gridSize = Math.max(4, Math.min(256, Math.round(Number(options.gridSize) || 64)));
  const cropMode = ALLOWED_CROP_MODES.has(options.cropMode) ? options.cropMode : 'contain';
  const kernel = ALLOWED_KERNELS.has(options.kernel) ? options.kernel : 'lanczos3';
  const maxColors =
    options.maxColors !== null && options.maxColors !== undefined && options.maxColors !== ''
      ? Math.max(2, Math.min(256, Math.round(Number(options.maxColors))))
      : null;
  const dither = Math.max(0, Math.min(1, Number(options.dither) || 0));
  const includeGrid = Boolean(options.includeGrid);

  const smoothMode = ALLOWED_SMOOTH_MODES.has(options.smoothMode) ? options.smoothMode : 'none';
  const smoothRadius = Math.max(1, Math.min(4, Math.round(Number(options.smoothRadius) || 2)));
  const detailMode = ALLOWED_DETAIL_MODES.has(options.detailMode) ? options.detailMode : 'off';
  const edgeThreshold = Math.max(5, Math.min(95, Number(options.edgeThreshold) || 30));
  const lineStrength = Math.max(0.1, Math.min(1, Number(options.lineStrength) || 0.65));
  const thinLines = options.thinLines !== undefined ? Boolean(options.thinLines) : true;
  const outlineMode = ALLOWED_OUTLINE_MODES.has(options.outlineMode) ? options.outlineMode : 'none';
  const outlineNeighbors = Number(options.outlineNeighbors) === 8 ? 8 : 4;
  const highlightPreserve =
    options.highlightPreserve !== undefined && options.highlightPreserve !== null
      ? Math.max(0, Math.min(1, Number(options.highlightPreserve) || 0))
      : 0;
  const highlightRegions = Array.isArray(options.highlightRegions)
    ? options.highlightRegions
    : null;

  // Normalize EXIF orientation before reading dimensions
  const metaStart = performance.now();
  const normalizedBuffer = await sharp(inputBuffer).rotate().toBuffer();
  const meta = await sharp(normalizedBuffer).metadata();
  const metadataMs = performance.now() - metaStart;

  if (!meta.width || !meta.height) {
    throw new Error('Could not read valid image dimensions');
  }

  // Step 1: Make a square canvas.
  // - contain (default): fit the FULL image, pad with transparency (never cuts)
  // - centre/attention/entropy: cover-crop to the shorter side (old behavior)
  const cropStart = performance.now();
  const useContain = cropMode === 'contain' || !COVER_CROP_MODES.has(cropMode);
  const squareSide = useContain
    ? Math.max(meta.width, meta.height)
    : Math.min(meta.width, meta.height);

  let croppedSquareBuffer;
  if (meta.width === meta.height) {
    // Already square — keep every pixel, no cover-crop resampling.
    croppedSquareBuffer = await sharp(normalizedBuffer).ensureAlpha().png().toBuffer();
  } else {
    croppedSquareBuffer = await sharp(normalizedBuffer)
      .resize(squareSide, squareSide, {
        fit: useContain ? 'contain' : 'cover',
        position: useContain ? 'centre' : cropMode,
        background: { r: 0, g: 0, b: 0, alpha: 0 },
      })
      .ensureAlpha()
      .png()
      .toBuffer();
  }
  const cropMs = performance.now() - cropStart;

  const croppedPreviewBuffer =
    squareSide <= 256
      ? croppedSquareBuffer
      : await sharp(croppedSquareBuffer).resize(256, 256, { kernel: 'lanczos3' }).png().toBuffer();

  // Step 1.5: Pre-shrink edge-preserving smoothing + high-res Sobel edge extraction
  let smoothMs = 0;
  let edgesMs = 0;
  let resizeSource = sharp(croppedSquareBuffer);
  let pooledEdges = null;
  let preSmoothRaw = null;
  let workSide = squareSide;

  const hasActiveHighlights =
    highlightPreserve > 0 && (highlightRegions === null || highlightRegions.length > 0);

  if (smoothMode !== 'none' || detailMode !== 'off' || hasActiveHighlights) {
    workSide = Math.min(squareSide, Math.max(256, gridSize * 4));
    const workSharp =
      workSide === squareSide
        ? sharp(croppedSquareBuffer)
        : sharp(croppedSquareBuffer).resize(workSide, workSide, { kernel: 'lanczos3' });

    const { data: workRaw } = await workSharp
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    preSmoothRaw = workRaw;
    let workingRaw = workRaw;

    if (smoothMode !== 'none') {
      const smoothStart = performance.now();
      workingRaw =
        smoothMode === 'kuwahara'
          ? applyKuwaharaFilter(workRaw, workSide, workSide, smoothRadius)
          : applyBilateralFilter(workRaw, workSide, workSide, smoothRadius);
      smoothMs = performance.now() - smoothStart;

      resizeSource = sharp(workingRaw, {
        raw: { width: workSide, height: workSide, channels: 4 },
      });
    }

    if (detailMode !== 'off') {
      const edgeExtractStart = performance.now();
      const edgeMap = computeSobelEdgeMap(workingRaw, workSide, workSide);
      pooledEdges = poolEdgesToGrid(edgeMap, gridSize, thinLines);
      edgesMs += performance.now() - edgeExtractStart;
    }
  }

  // Step 2: Shrink down to target gridSize x gridSize
  const resizeStart = performance.now();
  let resizedSharp = resizeSource
    .resize(gridSize, gridSize, {
      kernel,
      fit: 'fill',
    })
    .ensureAlpha();
  let resizedPngBuffer = await resizedSharp.png().toBuffer();
  const resizeMs = performance.now() - resizeStart;

  // Step 2.5: Composite max-pooled detail lines & preserve bright/white micro-highlights
  const needDetailComposite = detailMode !== 'off' && pooledEdges;
  const needHighlightRestore = detailMode !== 'sketch' && hasActiveHighlights && preSmoothRaw;

  if (needDetailComposite || needHighlightRestore) {
    const edgeCompositeStart = performance.now();
    let { data: gridRaw } = await sharp(resizedPngBuffer)
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    if (needDetailComposite) {
      gridRaw = applyDetailLinesToGrid(gridRaw, gridSize, pooledEdges, {
        mode: detailMode,
        threshold: edgeThreshold,
        strength: lineStrength,
      });
    }

    if (needHighlightRestore) {
      gridRaw = preserveHighlightsInGrid(
        gridRaw,
        gridSize,
        preSmoothRaw,
        workSide,
        workSide,
        highlightPreserve,
        highlightRegions
      );
    }

    resizedPngBuffer = await sharp(gridRaw, {
      raw: { width: gridSize, height: gridSize, channels: 4 },
    })
      .png()
      .toBuffer();
    edgesMs += performance.now() - edgeCompositeStart;
  }

  // Step 3: Optional palette quantization
  let quantizeMs = 0;
  if (maxColors !== null) {
    const quantStart = performance.now();
    resizedPngBuffer = await sharp(resizedPngBuffer)
      .png({
        palette: true,
        colours: maxColors,
        dither,
        compressionLevel: 9,
      })
      .toBuffer();
    quantizeMs = performance.now() - quantStart;
  }

  // Step 3.5: Optional 1px morphological silhouette outline
  let outlineMs = 0;
  if (outlineMode !== 'none') {
    const outlineStart = performance.now();
    const { data: preOutlineRaw } = await sharp(resizedPngBuffer)
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const outlinedRaw = applySilhouetteOutline(
      preOutlineRaw,
      gridSize,
      outlineMode,
      outlineNeighbors
    );

    resizedPngBuffer = await sharp(outlinedRaw, {
      raw: { width: gridSize, height: gridSize, channels: 4 },
    })
      .png({ compressionLevel: 9 })
      .toBuffer();
    outlineMs = performance.now() - outlineStart;
  }

  // Step 4: Read exact RGBA pixel cells to inspect color count & build grid data
  const extractStart = performance.now();
  const { data, info } = await sharp(resizedPngBuffer)
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const colorSet = new Set();
  const cells = includeGrid ? new Array(info.height) : null;
  let emptyCellCount = 0;

  for (let y = 0; y < info.height; y++) {
    const row = includeGrid ? new Array(info.width) : null;
    for (let x = 0; x < info.width; x++) {
      const idx = (y * info.width + x) * 4;
      const hex = rgbaToHex(data[idx], data[idx + 1], data[idx + 2], data[idx + 3]);
      if (hex === null) {
        emptyCellCount++;
      } else {
        colorSet.add(hex);
      }
      if (includeGrid) {
        row[x] = hex;
      }
    }
    if (includeGrid) {
      cells[y] = row;
    }
  }
  const extractMs = performance.now() - extractStart;
  const totalMs = performance.now() - totalStart;

  return {
    input: {
      width: meta.width,
      height: meta.height,
      format: meta.format,
      bytes: inputBuffer.length,
    },
    crop: {
      side: squareSide,
      mode: cropMode,
      previewDataUrl: `data:image/png;base64,${croppedPreviewBuffer.toString('base64')}`,
    },
    output: {
      gridSize,
      kernel,
      maxColors,
      dither,
      smoothMode,
      smoothRadius,
      detailMode,
      edgeThreshold,
      lineStrength,
      thinLines,
      outlineMode,
      outlineNeighbors,
      highlightPreserve,
      highlightRegions,
      bytes: resizedPngBuffer.length,
      totalCells: info.width * info.height,
      emptyCells: emptyCellCount,
      uniqueColors: colorSet.size,
      palette: Array.from(colorSet),
      dataUrl: `data:image/png;base64,${resizedPngBuffer.toString('base64')}`,
      grid: cells,
    },
    timingMs: {
      metadata: Number(metadataMs.toFixed(2)),
      crop: Number(cropMs.toFixed(2)),
      smooth: Number(smoothMs.toFixed(2)),
      resize: Number(resizeMs.toFixed(2)),
      edges: Number(edgesMs.toFixed(2)),
      quantize: Number(quantizeMs.toFixed(2)),
      outline: Number(outlineMs.toFixed(2)),
      extract: Number(extractMs.toFixed(2)),
      total: Number(totalMs.toFixed(2)),
    },
  };
}
