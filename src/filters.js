/**
 * Pure-JS alpha-aware smoothing, Sobel max-pooled detail line extraction,
 * and morphological silhouette outlining for Pixone pixel-art sprites.
 */

const ALPHA_CUTOFF = 16;

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/**
 * Compute Rec. 601 luminance [0..255] from RGB.
 */
function luminance(r, g, b) {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

/**
 * Alpha-aware Kuwahara filter: divides neighborhood into 4 overlapping quadrants,
 * picks the quadrant with minimum luminance/RGB variance, and outputs its mean RGB.
 * Flattens surface texture while keeping structural edges crisp.
 */
export function applyKuwaharaFilter(src, width, height, radius = 2) {
  const dst = Buffer.from(src);
  const r = Math.max(1, Math.min(4, Math.round(radius)));

  // 4 quadrant bounds relative to (x, y)
  const quadrants = [
    [-r, 0, -r, 0],
    [0, r, -r, 0],
    [-r, 0, 0, r],
    [0, r, 0, r],
  ];

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const centerIdx = (y * width + x) * 4;
      if (src[centerIdx + 3] < ALPHA_CUTOFF) continue;

      let bestVar = Infinity;
      let bestR = src[centerIdx];
      let bestG = src[centerIdx + 1];
      let bestB = src[centerIdx + 2];

      for (let q = 0; q < 4; q++) {
        const [dx0, dx1, dy0, dy1] = quadrants[q];
        let count = 0;
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let sumLum = 0;
        let sumLumSq = 0;

        for (let dy = dy0; dy <= dy1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = dx0; dx <= dx1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= width) continue;
            const idx = (ny * width + nx) * 4;
            if (src[idx + 3] < ALPHA_CUTOFF) continue;

            const pr = src[idx];
            const pg = src[idx + 1];
            const pb = src[idx + 2];
            const lum = luminance(pr, pg, pb);

            sumR += pr;
            sumG += pg;
            sumB += pb;
            sumLum += lum;
            sumLumSq += lum * lum;
            count++;
          }
        }

        if (count === 0) continue;
        const meanLum = sumLum / count;
        const variance = sumLumSq / count - meanLum * meanLum;
        if (variance < bestVar) {
          bestVar = variance;
          bestR = sumR / count;
          bestG = sumG / count;
          bestB = sumB / count;
        }
      }

      dst[centerIdx] = clampByte(bestR);
      dst[centerIdx + 1] = clampByte(bestG);
      dst[centerIdx + 2] = clampByte(bestB);
    }
  }

  return dst;
}

/**
 * Alpha-aware Bilateral filter: smooths low-contrast noise/texture while preserving
 * strong color boundaries using spatial + color-distance Gaussian weights.
 */
export function applyBilateralFilter(src, width, height, radius = 2, sigmaColor = 32) {
  const dst = Buffer.from(src);
  const r = Math.max(1, Math.min(4, Math.round(radius)));
  const sigmaSpace = Math.max(1, r * 0.9);
  const twoSigmaSpaceSq = 2 * sigmaSpace * sigmaSpace;
  const twoSigmaColorSq = 2 * sigmaColor * sigmaColor;

  // Precompute spatial Gaussian kernel
  const side = r * 2 + 1;
  const spatialWeights = new Float32Array(side * side);
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      spatialWeights[(dy + r) * side + (dx + r)] = Math.exp(
        -(dx * dx + dy * dy) / twoSigmaSpaceSq
      );
    }
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const centerIdx = (y * width + x) * 4;
      if (src[centerIdx + 3] < ALPHA_CUTOFF) continue;

      const cr = src[centerIdx];
      const cg = src[centerIdx + 1];
      const cb = src[centerIdx + 2];

      let weightSum = 0;
      let accR = 0;
      let accG = 0;
      let accB = 0;

      for (let dy = -r; dy <= r; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -r; dx <= r; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const idx = (ny * width + nx) * 4;
          if (src[idx + 3] < ALPHA_CUTOFF) continue;

          const nr = src[idx];
          const ng = src[idx + 1];
          const nb = src[idx + 2];
          const dr = nr - cr;
          const dg = ng - cg;
          const db = nb - cb;
          const colorDistSq = dr * dr + dg * dg + db * db;

          const w =
            spatialWeights[(dy + r) * side + (dx + r)] *
            Math.exp(-colorDistSq / twoSigmaColorSq);

          weightSum += w;
          accR += nr * w;
          accG += ng * w;
          accB += nb * w;
        }
      }

      if (weightSum > 0) {
        dst[centerIdx] = clampByte(accR / weightSum);
        dst[centerIdx + 1] = clampByte(accG / weightSum);
        dst[centerIdx + 2] = clampByte(accB / weightSum);
      }
    }
  }

  return dst;
}

/**
 * Compute Sobel edge magnitude [0..100] and gradient vector (gx, gy) on RGBA data.
 * Ignores alpha transitions into transparent regions (handled separately by silhouette outline).
 */
export function computeSobelEdgeMap(rgba, width, height) {
  const lum = new Float32Array(width * height);
  const opaque = new Uint8Array(width * height);

  for (let i = 0; i < width * height; i++) {
    const idx = i * 4;
    opaque[i] = rgba[idx + 3] >= ALPHA_CUTOFF ? 1 : 0;
    lum[i] = luminance(rgba[idx], rgba[idx + 1], rgba[idx + 2]);
  }

  const mag = new Float32Array(width * height);
  const gxArr = new Float32Array(width * height);
  const gyArr = new Float32Array(width * height);
  // Max theoretical Sobel magnitude on [0..255] is ~1081; normalize to 0..100
  const normFactor = 100 / 720;

  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      if (!opaque[i]) continue;

      // Skip border adjacent to transparency so inner detail lines don't double-trigger silhouette
      let touchesAlpha = false;
      for (let dy = -1; dy <= 1 && !touchesAlpha; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (!opaque[(y + dy) * width + (x + dx)]) {
            touchesAlpha = true;
            break;
          }
        }
      }
      if (touchesAlpha) continue;

      const tl = lum[(y - 1) * width + (x - 1)];
      const tc = lum[(y - 1) * width + x];
      const tr = lum[(y - 1) * width + (x + 1)];
      const ml = lum[y * width + (x - 1)];
      const mc = lum[i];
      const mr = lum[y * width + (x + 1)];
      const bl = lum[(y + 1) * width + (x - 1)];
      const bc = lum[(y + 1) * width + x];
      const br = lum[(y + 1) * width + (x + 1)];

      // Only place detail lines on the dark/mid valley side of an edge so
      // bright sclera, eye highlights, and light rims next to dark lines stay crisp.
      const localAvg = (tl + tc + tr + ml + mc + mr + bl + bc + br) / 9;
      if (mc > localAvg + 6) continue;

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const m = Math.min(100, Math.hypot(gx, gy) * normFactor);

      mag[i] = m;
      gxArr[i] = gx;
      gyArr[i] = gy;
    }
  }

  return { mag, gx: gxArr, gy: gyArr, width, height };
}

/**
 * Max-pool high-res Sobel edge map down to gridSize x gridSize,
 * with optional 3x3 Non-Maximum Suppression to keep detail lines 1-cell thin.
 */
export function poolEdgesToGrid(edgeMap, gridSize, thinLines = true) {
  const { mag, gx, gy, width, height } = edgeMap;
  const pooledMag = new Float32Array(gridSize * gridSize);
  const pooledGx = new Float32Array(gridSize * gridSize);
  const pooledGy = new Float32Array(gridSize * gridSize);

  for (let gyIdx = 0; gyIdx < gridSize; gyIdx++) {
    const y0 = Math.floor((gyIdx * height) / gridSize);
    const y1 = Math.max(y0 + 1, Math.floor(((gyIdx + 1) * height) / gridSize));
    for (let gxIdx = 0; gxIdx < gridSize; gxIdx++) {
      const x0 = Math.floor((gxIdx * width) / gridSize);
      const x1 = Math.max(x0 + 1, Math.floor(((gxIdx + 1) * width) / gridSize));

      let maxM = 0;
      let bestGx = 0;
      let bestGy = 0;

      for (let sy = y0; sy < y1; sy++) {
        for (let sx = x0; sx < x1; sx++) {
          const idx = sy * width + sx;
          if (mag[idx] > maxM) {
            maxM = mag[idx];
            bestGx = gx[idx];
            bestGy = gy[idx];
          }
        }
      }

      const outIdx = gyIdx * gridSize + gxIdx;
      pooledMag[outIdx] = maxM;
      pooledGx[outIdx] = bestGx;
      pooledGy[outIdx] = bestGy;
    }
  }

  if (!thinLines) {
    return pooledMag;
  }

  // Non-maximum suppression along quantized gradient direction (0, 45, 90, 135 deg)
  const thinned = new Float32Array(gridSize * gridSize);
  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      const i = y * gridSize + x;
      const m = pooledMag[i];
      if (m <= 0) continue;

      const angle = (Math.atan2(pooledGy[i], pooledGx[i]) * 180) / Math.PI;
      const absAngle = ((angle % 180) + 180) % 180;

      let n1x = x;
      let n1y = y;
      let n2x = x;
      let n2y = y;

      if (absAngle < 22.5 || absAngle >= 157.5) {
        n1x = x - 1;
        n2x = x + 1;
      } else if (absAngle < 67.5) {
        n1x = x - 1;
        n1y = y - 1;
        n2x = x + 1;
        n2y = y + 1;
      } else if (absAngle < 112.5) {
        n1y = y - 1;
        n2y = y + 1;
      } else {
        n1x = x + 1;
        n1y = y - 1;
        n2x = x - 1;
        n2y = y + 1;
      }

      const m1 =
        n1x >= 0 && n1x < gridSize && n1y >= 0 && n1y < gridSize
          ? pooledMag[n1y * gridSize + n1x]
          : 0;
      const m2 =
        n2x >= 0 && n2x < gridSize && n2y >= 0 && n2y < gridSize
          ? pooledMag[n2y * gridSize + n2x]
          : 0;

      if (m >= m1 && m >= m2) {
        thinned[i] = m;
      }
    }
  }

  return thinned;
}

/**
 * Composite max-pooled detail lines onto the shrunk gridSize x gridSize RGBA buffer.
 * mode: 'darken' | 'ink' | 'sketch'
 */
export function applyDetailLinesToGrid(
  gridRgba,
  gridSize,
  pooledEdges,
  { mode = 'darken', threshold = 30, strength = 0.65 } = {}
) {
  const out = Buffer.from(gridRgba);
  const clampedThresh = Math.max(5, Math.min(95, Number(threshold) || 30));
  const clampedStrength = Math.max(0.1, Math.min(1, Number(strength) || 0.65));

  for (let i = 0; i < gridSize * gridSize; i++) {
    const idx = i * 4;
    const alpha = out[idx + 3];
    const edgeVal = pooledEdges[i];
    const isLine = alpha >= ALPHA_CUTOFF && edgeVal >= clampedThresh;

    if (mode === 'sketch') {
      if (alpha < ALPHA_CUTOFF) {
        continue;
      }
      if (isLine) {
        const intensity = Math.min(1, ((edgeVal - clampedThresh) / (100 - clampedThresh)) * 0.6 + 0.4) * clampedStrength;
        const ink = clampByte(245 - intensity * 225);
        out[idx] = ink;
        out[idx + 1] = ink;
        out[idx + 2] = clampByte(ink + 8);
        out[idx + 3] = 255;
      } else {
        out[idx] = 246;
        out[idx + 1] = 247;
        out[idx + 2] = 250;
        out[idx + 3] = 255;
      }
      continue;
    }

    if (!isLine) continue;

    // Protect bright white details (eye sclera / specular highlights) from being darkened
    const cellLum = luminance(out[idx], out[idx + 1], out[idx + 2]);
    if (cellLum >= 210) continue;

    const factor =
      Math.min(1, ((edgeVal - clampedThresh) / (100 - clampedThresh)) * 0.5 + 0.5) *
      clampedStrength;

    if (mode === 'ink') {
      // Blend toward dark slate ink (#12141c)
      out[idx] = clampByte(out[idx] * (1 - factor) + 18 * factor);
      out[idx + 1] = clampByte(out[idx + 1] * (1 - factor) + 20 * factor);
      out[idx + 2] = clampByte(out[idx + 2] * (1 - factor) + 28 * factor);
    } else {
      // 'darken': preserve hue while deepening luminance for natural pixel-art creases
      const darkenMul = 1 - factor * 0.72;
      out[idx] = clampByte(out[idx] * darkenMul);
      out[idx + 1] = clampByte(out[idx + 1] * darkenMul);
      out[idx + 2] = clampByte(out[idx + 2] * (darkenMul + factor * 0.04));
    }
  }

  return out;
}

/**
 * Draw a 1px morphological silhouette outline around opaque cells in the final grid.
 * mode: 'black' | 'selout'
 * connectivity: 4 (crisp pixel-art corners) | 8 (includes diagonals)
 */
export function applySilhouetteOutline(
  gridRgba,
  gridSize,
  mode = 'selout',
  connectivity = 4
) {
  const out = Buffer.from(gridRgba);
  const offsets4 = [
    [0, -1],
    [-1, 0],
    [1, 0],
    [0, 1],
  ];
  const offsets8 = [
    ...offsets4,
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
  ];
  const offsets = Number(connectivity) === 8 ? offsets8 : offsets4;

  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      const idx = (y * gridSize + x) * 4;
      if (gridRgba[idx + 3] >= ALPHA_CUTOFF) continue;

      let neighborCount = 0;
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;

      for (let k = 0; k < offsets.length; k++) {
        const nx = x + offsets[k][0];
        const ny = y + offsets[k][1];
        if (nx < 0 || nx >= gridSize || ny < 0 || ny >= gridSize) continue;
        const nIdx = (ny * gridSize + nx) * 4;
        if (gridRgba[nIdx + 3] >= ALPHA_CUTOFF) {
          neighborCount++;
          sumR += gridRgba[nIdx];
          sumG += gridRgba[nIdx + 1];
          sumB += gridRgba[nIdx + 2];
        }
      }

      if (neighborCount === 0) continue;

      if (mode === 'black') {
        out[idx] = 12;
        out[idx + 1] = 14;
        out[idx + 2] = 20;
        out[idx + 3] = 255;
      } else {
        // 'selout': darken adjacent sprite color with slight cool tint
        const avgR = sumR / neighborCount;
        const avgG = sumG / neighborCount;
        const avgB = sumB / neighborCount;
        out[idx] = clampByte(avgR * 0.28);
        out[idx + 1] = clampByte(avgG * 0.28);
        out[idx + 2] = clampByte(avgB * 0.36 + 10);
        out[idx + 3] = 255;
      }
    }
  }

  return out;
}

/**
 * Restore small bright/white details (such as eye sclera and eye highlights)
 * from the pre-smoothed high-res image into the target grid when downsampling
 * and smoothing averaged them into darker surrounding pixels.
 *
 * @param {Array<{x:number,y:number,w:number,h:number}>|null} regions Normalized [0..1] rects; null = entire image
 */
export function preserveHighlightsInGrid(
  gridRgba,
  gridSize,
  preSmoothRgba,
  srcWidth,
  srcHeight,
  strength = 0.8,
  regions = null
) {
  const s = Math.max(0, Math.min(1, Number(strength) || 0));
  if (s <= 0) return Buffer.from(gridRgba);

  let normalizedRegions = null;
  if (Array.isArray(regions)) {
    normalizedRegions = regions
      .map((r) => ({
        x: Math.max(0, Math.min(1, Number(r.x) || 0)),
        y: Math.max(0, Math.min(1, Number(r.y) || 0)),
        w: Math.max(0, Math.min(1, Number(r.w) || 0)),
        h: Math.max(0, Math.min(1, Number(r.h) || 0)),
      }))
      .filter((r) => r.w > 0 && r.h > 0);
    if (normalizedRegions.length === 0) {
      return Buffer.from(gridRgba);
    }
  }

  const out = Buffer.from(gridRgba);

  for (let gyIdx = 0; gyIdx < gridSize; gyIdx++) {
    const cy0 = gyIdx / gridSize;
    const cy1 = (gyIdx + 1) / gridSize;
    const y0 = Math.floor((gyIdx * srcHeight) / gridSize);
    const y1 = Math.max(y0 + 1, Math.floor(((gyIdx + 1) * srcHeight) / gridSize));
    for (let gxIdx = 0; gxIdx < gridSize; gxIdx++) {
      if (normalizedRegions) {
        const cx0 = gxIdx / gridSize;
        const cx1 = (gxIdx + 1) / gridSize;
        const inside = normalizedRegions.some(
          (r) => cx1 > r.x && cx0 < r.x + r.w && cy1 > r.y && cy0 < r.y + r.h
        );
        if (!inside) continue;
      }

      const x0 = Math.floor((gxIdx * srcWidth) / gridSize);
      const x1 = Math.max(x0 + 1, Math.floor(((gxIdx + 1) * srcWidth) / gridSize));

      const outIdx = (gyIdx * gridSize + gxIdx) * 4;
      if (out[outIdx + 3] < ALPHA_CUTOFF) continue;

      let count = 0;
      let sumLum = 0;
      let brightCount = 0;
      let bestLum = -1;
      let bestR = 0;
      let bestG = 0;
      let bestB = 0;

      for (let sy = y0; sy < y1; sy++) {
        for (let sx = x0; sx < x1; sx++) {
          const sIdx = (sy * srcWidth + sx) * 4;
          if (preSmoothRgba[sIdx + 3] < ALPHA_CUTOFF) continue;

          const r = preSmoothRgba[sIdx];
          const g = preSmoothRgba[sIdx + 1];
          const b = preSmoothRgba[sIdx + 2];
          const lum = luminance(r, g, b);
          const chroma = Math.max(r, g, b) - Math.min(r, g, b);

          sumLum += lum;
          count++;

          if (lum >= 200 && chroma <= 70) {
            brightCount++;
            if (lum > bestLum) {
              bestLum = lum;
              bestR = r;
              bestG = g;
              bestB = b;
            }
          }
        }
      }

      if (count === 0 || bestLum < 200) continue;

      const meanLum = sumLum / count;
      const brightRatio = brightCount / count;
      const contrastJump = bestLum - meanLum;

      const isScleraPatch = brightRatio >= 0.2 && contrastJump >= 22;
      const isSpecularGlint = contrastJump >= 48;
      if (!isScleraPatch && !isSpecularGlint) continue;

      const curLum = luminance(out[outIdx], out[outIdx + 1], out[outIdx + 2]);
      if (curLum >= bestLum - 12) continue;

      const blend = Math.min(1, s * (brightRatio >= 0.25 ? 1.0 : 0.9));
      out[outIdx] = clampByte(out[outIdx] * (1 - blend) + bestR * blend);
      out[outIdx + 1] = clampByte(out[outIdx + 1] * (1 - blend) + bestG * blend);
      out[outIdx + 2] = clampByte(out[outIdx + 2] * (1 - blend) + bestB * blend);
    }
  }

  return out;
}
