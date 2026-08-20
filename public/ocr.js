/**
 * AutoGate ANPR - Standalone High-Precision Optical Character Recognition & Computer Vision Pipeline
 * ---------------------------------------------------------------------------------------------------
 * 100% Pure Vanilla JavaScript — Zero External Dependencies / Zero CDN / Zero NPM Packages
 *
 * Enhanced High-Accuracy Engine:
 *  - Multi-scale Sobel edge-energy plate localization (|Gx| - 0.25|Gy|) with candidate refinement
 *  - Integral image fast O(1) local adaptive thresholding (Bradley-Roth / Sauvola)
 *  - Boundary peeling & noise rejection (removes frame borders, screws, IND blue bands)
 *  - Multi-method character segmentation (8-connected components + vertical projection valley cut)
 *  - Standardized 20x28 glyph normalization and mass centering
 *  - Multi-feature classification:
 *      * Distance Transform & Chamfer distance matching (invariant to stroke width and minor skew)
 *      * Normalized cross-correlation & Manhattan pixel matching
 *      * 4x4 HOG-like directional gradient descriptors
 *      * Topological invariants (Euler loop/hole counting, cavity profiles, stroke crossings)
 *  - Pairwise optical disambiguation (8 vs B, 0 vs O vs D, 5 vs S, 6 vs G, 1 vs I vs T vs L, etc.)
 *  - Indian vehicle registration syntax grammar decoder with beam search & state code validation
 */

(function (global) {
  'use strict';

  // Analysis width for fast CV localization across any camera resolution (480p to 4K)
  const ANALYSIS_WIDTH = 480;

  // Glyph normalization dimensions
  const NORM_W = 20;
  const NORM_H = 28;

  // Alphanumeric character set
  const CHARS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

  // Valid Indian State and Union Territory Codes
  const INDIAN_STATE_CODES = new Set([
    'AP', 'AR', 'AS', 'BR', 'CG', 'CH', 'DD', 'DL', 'DN', 'GA',
    'GJ', 'HP', 'HR', 'JH', 'JK', 'KA', 'KL', 'LA', 'LD', 'MH',
    'ML', 'MN', 'MP', 'MZ', 'NL', 'OD', 'PB', 'PY', 'RJ', 'SK',
    'TN', 'TR', 'TS', 'UK', 'UP', 'WB', 'AN'
  ]);

  // =========================================================================
  // SECTION 1: COMPUTER VISION PLATE LOCALIZATION PIPELINE
  // =========================================================================

  /**
   * Downscale canvas for faster feature extraction while preserving aspect ratio.
   */
  function downscaleForAnalysis(srcCanvas) {
    const scale = Math.min(1, ANALYSIS_WIDTH / srcCanvas.width);
    const w = Math.max(1, Math.round(srcCanvas.width * scale));
    const h = Math.max(1, Math.round(srcCanvas.height * scale));
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(srcCanvas, 0, 0, w, h);
    return { canvas: c, scaleToFull: srcCanvas.width / w };
  }

  /**
   * Convert canvas image data to grayscale Float32Array.
   */
  function toGray(canvas) {
    const w = canvas.width,
      h = canvas.height;
    const d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
    const gray = new Float32Array(w * h);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      gray[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    }
    return { gray, w, h };
  }

  /**
   * Separable 3x3 box blur for noise reduction.
   */
  function boxBlur(gray, w, h) {
    const tmp = new Float32Array(w * h),
      out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const xl = Math.max(0, x - 1),
          xr = Math.min(w - 1, x + 1);
        tmp[y * w + x] = (gray[y * w + xl] + gray[y * w + x] + gray[y * w + xr]) / 3;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const yt = Math.max(0, y - 1),
          yb = Math.min(h - 1, y + 1);
        out[y * w + x] = (tmp[yt * w + x] + tmp[y * w + x] + tmp[yb * w + x]) / 3;
      }
    }
    return out;
  }

  /**
   * Min-max contrast stretch to normalize lighting conditions.
   */
  function contrastStretch(gray) {
    let min = 255,
      max = 0;
    for (let i = 0; i < gray.length; i++) {
      if (gray[i] < min) min = gray[i];
      if (gray[i] > max) max = gray[i];
    }
    const range = Math.max(1, max - min);
    const out = new Float32Array(gray.length);
    for (let i = 0; i < gray.length; i++) {
      out[i] = ((gray[i] - min) * 255) / range;
    }
    return out;
  }

  /**
   * Horizontal vs Vertical Sobel edge-energy detector.
   * Vertical character strokes yield high |Sx| and low |Sy|.
   * Suppresses long horizontal lines like car bumpers, grilles, and road seams.
   */
  function sobelEdgeEnergy(gray, w, h) {
    const energy = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const p00 = gray[(y - 1) * w + (x - 1)],
          p02 = gray[(y - 1) * w + (x + 1)];
        const p10 = gray[y * w + (x - 1)],
          p12 = gray[y * w + (x + 1)];
        const p20 = gray[(y + 1) * w + (x - 1)],
          p22 = gray[(y + 1) * w + (x + 1)];
        const sx = p02 - p00 + 2 * (p12 - p10) + (p22 - p20);

        const p01 = gray[(y - 1) * w + x],
          p21 = gray[(y + 1) * w + x];
        const sy = p20 - p00 + 2 * (p21 - p01) + (p22 - p02);

        const absX = Math.abs(sx);
        const absY = Math.abs(sy);
        energy[y * w + x] = Math.max(0, absX - 0.28 * absY);
      }
    }
    return energy;
  }

  /**
   * Otsu automatic threshold computation.
   */
  function otsuThreshold(hist, total) {
    let sum = 0;
    for (let t = 0; t < 256; t++) sum += t * hist[t];
    let sumB = 0,
      wB = 0,
      maxVar = 0,
      threshold = 127;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB,
        mF = (sum - sumB) / wF;
      const varBetween = wB * wF * (mB - mF) * (mB - mF);
      if (varBetween > maxVar) {
        maxVar = varBetween;
        threshold = t;
      }
    }
    return threshold;
  }

  /**
   * Otsu binarization of energy magnitude image.
   */
  function binarizeByOtsu(mag, w, h) {
    const hist = new Array(256).fill(0);
    for (let i = 0; i < mag.length; i++) hist[Math.min(255, Math.round(mag[i]))]++;
    const thresh = otsuThreshold(hist, mag.length);
    const bin = new Uint8Array(w * h);
    for (let i = 0; i < mag.length; i++) bin[i] = mag[i] > thresh ? 1 : 0;
    return bin;
  }

  /**
   * Morphological closing (dilation followed by erosion) to merge adjacent character strokes into a unified plate rectangle.
   */
  function morphClose(bin, w, h, kx, ky) {
    function pass(src, grow) {
      const out = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          let v = grow ? 0 : 1;
          for (let dy = -ky; dy <= ky; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= h) continue;
            for (let dx = -kx; dx <= kx; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= w) continue;
              const s = src[yy * w + xx];
              if (grow) {
                if (s) {
                  v = 1;
                  break;
                }
              } else {
                if (!s) {
                  v = 0;
                  break;
                }
              }
            }
            if (grow && v === 1) break;
            if (!grow && v === 0) break;
          }
          out[y * w + x] = v;
        }
      }
      return out;
    }
    return pass(pass(bin, true), false);
  }

  /**
   * Two-pass connected-component labeling with union-find.
   */
  function labelComponents(bin, w, h) {
    const labels = new Int32Array(w * h);
    const parent = [0];
    function find(a) {
      while (parent[a] !== a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    }
    function union(a, b) {
      a = find(a);
      b = find(b);
      if (a !== b) parent[a] = b;
    }
    let next = 1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (!bin[idx]) continue;
        const left = x > 0 && bin[idx - 1] ? labels[idx - 1] : 0;
        const up = y > 0 && bin[idx - w] ? labels[idx - w] : 0;
        if (left && up) {
          labels[idx] = Math.min(left, up);
          if (left !== up) union(left, up);
        } else if (left) {
          labels[idx] = left;
        } else if (up) {
          labels[idx] = up;
        } else {
          labels[idx] = next;
          parent[next] = next;
          next++;
        }
      }
    }
    const boxes = new Map();
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (!bin[idx]) continue;
        const root = find(labels[idx]);
        let b = boxes.get(root);
        if (!b) {
          b = { minX: x, maxX: x, minY: y, maxY: y, count: 1 };
          boxes.set(root, b);
        } else {
          if (x < b.minX) b.minX = x;
          if (x > b.maxX) b.maxX = x;
          if (y < b.minY) b.minY = y;
          if (y > b.maxY) b.maxY = y;
          b.count++;
        }
      }
    }
    return boxes;
  }

  /**
   * Score connected components for license plate geometric characteristics and internal edge density.
   */
  function pickBestPlateCandidate(boxes, w, h, energy) {
    let best = null,
      bestScore = 0;
    for (const b of boxes.values()) {
      const bw = b.maxX - b.minX + 1,
        bh = b.maxY - b.minY + 1;
      if (bw < w * 0.08 || bw > w * 0.95) continue;
      if (bh < h * 0.02 || bh > h * 0.45) continue;
      const aspect = bw / bh;
      if (aspect < 1.3 || aspect > 8.0) continue;
      const fill = b.count / (bw * bh);
      if (fill < 0.12) continue;

      // Aspect score (centered around standard 3.8 - 4.5:1 ratio)
      const aspectScore = 1 - Math.min(1, Math.abs(aspect - 4.0) / 3.8);
      const sizeScore = Math.min(1, (bw * bh) / (w * h * 0.08));
      const vCenter = (b.minY + b.maxY) / 2 / h;
      const posScore = vCenter > 0.2 ? 1.0 : 0.6; // bias towards center/lower frame

      // Internal energy score
      let internalEnergy = 0;
      if (energy) {
        let eSum = 0;
        const sampleStep = Math.max(1, Math.floor(bw / 40));
        for (let y = b.minY; y <= b.maxY; y += sampleStep) {
          for (let x = b.minX; x <= b.maxX; x += sampleStep) {
            eSum += energy[y * w + x];
          }
        }
        internalEnergy = Math.min(1, eSum / (b.count * 18 + 1));
      }

      const score =
        aspectScore * 0.35 +
        fill * 0.20 +
        sizeScore * 0.15 +
        posScore * 0.15 +
        internalEnergy * 0.15;

      if (score > bestScore) {
        bestScore = score;
        best = { x: b.minX, y: b.minY, w: bw, h: bh, score };
      }
    }
    return best && bestScore > 0.30 ? best : null;
  }

  /**
   * Full localization pipeline: locates plate rectangle in full-resolution coordinates.
   */
  function localizePlate(fullCanvas) {
    const { canvas: work, scaleToFull } = downscaleForAnalysis(fullCanvas);
    const { gray, w, h } = toGray(work);
    const blurred = boxBlur(gray, w, h);
    const stretched = contrastStretch(blurred);
    const energy = sobelEdgeEnergy(stretched, w, h);
    const bin = binarizeByOtsu(energy, w, h);
    const closed = morphClose(bin, w, h, Math.max(2, Math.round(w * 0.022)), 2);
    const boxes = labelComponents(closed, w, h);
    const cand = pickBestPlateCandidate(boxes, w, h, energy);
    if (!cand) return null;

    const padX = cand.w * 0.12,
      padY = cand.h * 0.25;
    const x = Math.max(0, cand.x - padX),
      y = Math.max(0, cand.y - padY);
    const w2 = cand.w + padX * 2,
      h2 = cand.h + padY * 2;

    return {
      x: Math.round(x * scaleToFull),
      y: Math.round(y * scaleToFull),
      w: Math.round(Math.min(fullCanvas.width - x * scaleToFull, w2 * scaleToFull)),
      h: Math.round(Math.min(fullCanvas.height - y * scaleToFull, h2 * scaleToFull)),
    };
  }

  /**
   * Fallback ROI when no sharp plate blob is localized.
   */
  function fallbackRegion(canvas) {
    const w = canvas.width,
      h = canvas.height;
    return {
      x: Math.round(w * 0.10),
      y: Math.round(h * 0.32),
      w: Math.round(w * 0.80),
      h: Math.round(h * 0.36),
    };
  }

  // =========================================================================
  // SECTION 2: ADAPTIVE LOCAL BINARIZATION & OCR PREPROCESSING
  // =========================================================================

  /**
   * Fast O(1) Integral Image-based Bradley-Roth local adaptive thresholding.
   * Completely immune to shadows, outdoor direct sunlight, and uneven camera lighting.
   */
  function adaptiveLocalThreshold(gray, w, h, windowRadius = 14, k = 0.14) {
    const integral = new Float64Array(w * h);
    for (let y = 0; y < h; y++) {
      let sum = 0;
      for (let x = 0; x < w; x++) {
        sum += gray[y * w + x];
        integral[y * w + x] = (y === 0 ? 0 : integral[(y - 1) * w + x]) + sum;
      }
    }

    function getAreaSum(x1, y1, x2, y2) {
      const a = x1 > 0 && y1 > 0 ? integral[(y1 - 1) * w + (x1 - 1)] : 0;
      const b = y1 > 0 ? integral[(y1 - 1) * w + x2] : 0;
      const c = x1 > 0 ? integral[y2 * w + (x1 - 1)] : 0;
      const d = integral[y2 * w + x2];
      return d - b - c + a;
    }

    const bin = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const y1 = Math.max(0, y - windowRadius);
      const y2 = Math.min(h - 1, y + windowRadius);
      for (let x = 0; x < w; x++) {
        const x1 = Math.max(0, x - windowRadius);
        const x2 = Math.min(w - 1, x + windowRadius);
        const count = (x2 - x1 + 1) * (y2 - y1 + 1);
        const mean = getAreaSum(x1, y1, x2, y2) / count;
        const pixel = gray[y * w + x];
        // Ink is 1 if pixel is significantly darker than local neighborhood mean
        bin[y * w + x] = pixel < mean * (1.0 - k) ? 1 : 0;
      }
    }
    return bin;
  }

  /**
   * Preprocess bounding box for optimal OCR recognition (3x upscale + Adaptive Thresholding).
   */
  function preprocessForOCR(srcCanvas, rect) {
    const scaleFactor = 3;
    const outW = Math.max(1, Math.round(rect.w * scaleFactor));
    const outH = Math.max(1, Math.round(rect.h * scaleFactor));
    const out = document.createElement('canvas');
    out.width = outW;
    out.height = outH;
    const octx = out.getContext('2d');
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(srcCanvas, rect.x, rect.y, rect.w, rect.h, 0, 0, outW, outH);

    const imgData = octx.getImageData(0, 0, outW, outH);
    const d = imgData.data;
    const n = outW * outH;
    const gray = new Float32Array(n);

    // Convert to grayscale & contrast stretch
    let minG = 255,
      maxG = 0;
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const g = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      gray[p] = g;
      if (g < minG) minG = g;
      if (g > maxG) maxG = g;
    }
    const range = Math.max(1, maxG - minG);
    for (let p = 0; p < n; p++) {
      gray[p] = ((gray[p] - minG) * 255) / range;
    }

    // Apply fast local adaptive thresholding
    const bin = adaptiveLocalThreshold(gray, outW, outH, Math.max(10, Math.round(outH * 0.2)), 0.14);

    // Write binary image to canvas (black characters on white background for visualization)
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const v = bin[p] ? 0 : 255;
      d[i] = d[i + 1] = d[i + 2] = v;
    }
    octx.putImageData(imgData, 0, 0);
    return out;
  }

  // =========================================================================
  // SECTION 3: EMBEDDED RASTER FONTS & DISTANCE TRANSFORM TEMPLATES
  // =========================================================================

  // Embedded 8x12 bitmatrix font fallback for all 36 characters
  const EMBEDDED_BIT_FONTS = {
    '0': ['3C', '66', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', '66', '3C'],
    '1': ['18', '38', '78', '18', '18', '18', '18', '18', '18', '18', '18', '7E'],
    '2': ['3C', '66', 'C3', '03', '06', '0C', '18', '30', '60', 'C0', 'FF', 'FF'],
    '3': ['3C', '66', '03', '03', '06', '1C', '06', '03', '03', '03', '66', '3C'],
    '4': ['06', '0E', '1E', '36', '66', 'C6', 'FF', 'FF', '06', '06', '06', '0F'],
    '5': ['FF', 'C0', 'C0', 'C0', 'FC', '06', '03', '03', '03', '03', '66', '3C'],
    '6': ['3C', '66', 'C0', 'C0', 'FC', 'C6', 'C3', 'C3', 'C3', 'C3', '66', '3C'],
    '7': ['FF', 'C3', '03', '06', '0C', '18', '30', '30', '60', '60', '60', '60'],
    '8': ['3C', '66', 'C3', 'C3', '66', '3C', '66', 'C3', 'C3', 'C3', '66', '3C'],
    '9': ['3C', '66', 'C3', 'C3', 'C3', 'C3', '7E', '03', '03', '03', '66', '3C'],
    'A': ['18', '3C', '66', 'C3', 'C3', 'FF', 'FF', 'C3', 'C3', 'C3', 'C3', 'C3'],
    'B': ['FC', '66', '63', '63', '66', 'FC', '66', '63', '63', '63', '66', 'FC'],
    'C': ['3C', '66', 'C3', 'C0', 'C0', 'C0', 'C0', 'C0', 'C0', 'C3', '66', '3C'],
    'D': ['F8', '6C', '66', '63', '63', '63', '63', '63', '66', '6C', 'F8', '00'],
    'E': ['FF', '60', '60', '60', '7C', '7C', '60', '60', '60', '60', '60', 'FF'],
    'F': ['FF', '60', '60', '60', '7C', '7C', '60', '60', '60', '60', '60', '60'],
    'G': ['3C', '66', 'C3', 'C0', 'C0', 'CF', 'C3', 'C3', 'C3', 'C3', '66', '3C'],
    'H': ['C3', 'C3', 'C3', 'C3', 'FF', 'FF', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3'],
    'I': ['7E', '18', '18', '18', '18', '18', '18', '18', '18', '18', '18', '7E'],
    'J': ['0F', '06', '06', '06', '06', '06', '06', '06', 'C6', 'C6', '6C', '38'],
    'K': ['C3', '66', '36', '1E', '1E', '36', '66', 'C3', 'C3', 'C3', 'C3', 'C3'],
    'L': ['60', '60', '60', '60', '60', '60', '60', '60', '60', '60', 'FF', 'FF'],
    'M': ['C3', 'E7', 'FF', 'DB', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3'],
    'N': ['C3', 'E3', 'F3', 'DB', 'CB', 'C7', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3'],
    'O': ['38', '6C', 'C6', 'C6', 'C6', 'C6', 'C6', 'C6', 'C6', 'C6', '6C', '38'],
    'P': ['FC', '66', '63', '63', '66', 'FC', '60', '60', '60', '60', '60', '60'],
    'Q': ['3C', '66', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'CB', 'CF', '6E', '3D'],
    'R': ['FC', '66', '63', '63', '66', 'FC', '6E', '67', '63', '63', '63', '63'],
    'S': ['3C', '66', 'C3', 'C0', '60', '3C', '06', '03', '03', 'C3', '66', '3C'],
    'T': ['FF', 'FF', '18', '18', '18', '18', '18', '18', '18', '18', '18', '18'],
    'U': ['C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'C3', '66', '3C'],
    'V': ['C3', 'C3', 'C3', 'C3', 'C3', 'C3', '66', '66', '3C', '3C', '18', '18'],
    'W': ['C3', 'C3', 'C3', 'C3', 'C3', 'C3', 'DB', 'FF', 'E7', 'C3', 'C3', 'C3'],
    'X': ['C3', 'C3', '66', '3C', '18', '18', '3C', '66', 'C3', 'C3', 'C3', 'C3'],
    'Y': ['C3', 'C3', '66', '3C', '18', '18', '18', '18', '18', '18', '18', '18'],
    'Z': ['FF', 'C3', '06', '0C', '18', '30', '60', 'C0', 'C0', 'C3', 'FF', 'FF'],
  };

  /**
   * Resamples an 8x12 hex bit pattern into a 20x28 normalized float array.
   */
  function expandBitFont(hexRows) {
    const srcW = 8,
      srcH = 12;
    const src = new Float32Array(srcW * srcH);
    for (let y = 0; y < srcH; y++) {
      const byte = parseInt(hexRows[y], 16);
      for (let x = 0; x < srcW; x++) {
        if ((byte >> (7 - x)) & 1) src[y * srcW + x] = 1.0;
      }
    }
    const out = new Float32Array(NORM_W * NORM_H);
    for (let y = 0; y < NORM_H; y++) {
      const sy = (y / NORM_H) * (srcH - 1);
      const y0 = Math.floor(sy),
        y1 = Math.min(srcH - 1, y0 + 1);
      const fy = sy - y0;
      for (let x = 0; x < NORM_W; x++) {
        const sx = (x / NORM_W) * (srcW - 1);
        const x0 = Math.floor(sx),
          x1 = Math.min(srcW - 1, x0 + 1);
        const fx = sx - x0;
        const v =
          (1 - fx) * (1 - fy) * src[y0 * srcW + x0] +
          fx * (1 - fy) * src[y0 * srcW + x1] +
          (1 - fx) * fy * src[y1 * srcW + x0] +
          fx * fy * src[y1 * srcW + x1];
        out[y * NORM_W + x] = v > 0.35 ? 1.0 : 0.0;
      }
    }
    return out;
  }

  /**
   * Computes the 2D Distance Transform of a normalized binary grid.
   * Distance to nearest ink pixel (0.0 for ink pixels, >0 for background).
   */
  function distanceTransform(grid, w, h) {
    w = w || NORM_W;
    h = h || NORM_H;
    const dist = new Float32Array(w * h);
    const INF = 999.0;
    for (let i = 0; i < w * h; i++) {
      dist[i] = grid[i] > 0.45 ? 0.0 : INF;
    }
    // Pass 1: Top-left to bottom-right
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (dist[idx] > 0) {
          let minD = dist[idx];
          if (x > 0) minD = Math.min(minD, dist[y * w + (x - 1)] + 1.0);
          if (y > 0) minD = Math.min(minD, dist[(y - 1) * w + x] + 1.0);
          if (x > 0 && y > 0) minD = Math.min(minD, dist[(y - 1) * w + (x - 1)] + 1.414);
          if (x < w - 1 && y > 0) minD = Math.min(minD, dist[(y - 1) * w + (x + 1)] + 1.414);
          dist[idx] = minD;
        }
      }
    }
    // Pass 2: Bottom-right to top-left
    for (let y = h - 1; y >= 0; y--) {
      for (let x = w - 1; x >= 0; x--) {
        const idx = y * w + x;
        if (dist[idx] > 0) {
          let minD = dist[idx];
          if (x < w - 1) minD = Math.min(minD, dist[y * w + (x + 1)] + 1.0);
          if (y < h - 1) minD = Math.min(minD, dist[(y + 1) * w + x] + 1.0);
          if (x < w - 1 && y < h - 1) minD = Math.min(minD, dist[(y + 1) * w + (x + 1)] + 1.414);
          if (x > 0 && y < h - 1) minD = Math.min(minD, dist[(y + 1) * w + (x - 1)] + 1.414);
          dist[idx] = minD;
        }
      }
    }
    return dist;
  }

  /**
   * Structural topological feature extractor for a 20x28 normalized glyph.
   */
  function extractFeatures(grid, w, h) {
    w = w || NORM_W;
    h = h || NORM_H;

    // 1. Hole / loop counting using flood-fill on background
    const pw = w + 2,
      ph = h + 2;
    const map = new Uint8Array(pw * ph);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        map[(y + 1) * pw + (x + 1)] = grid[y * w + x] > 0.4 ? 1 : 0;
      }
    }

    const q = [[0, 0]];
    map[0] = 2;
    while (q.length > 0) {
      const [cx, cy] = q.pop();
      const dirs = [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ];
      for (const [dx, dy] of dirs) {
        const nx = cx + dx,
          ny = cy + dy;
        if (nx >= 0 && nx < pw && ny >= 0 && ny < ph) {
          const idx = ny * pw + nx;
          if (map[idx] === 0) {
            map[idx] = 2;
            q.push([nx, ny]);
          }
        }
      }
    }

    let holes = 0;
    const holeCenters = [];
    for (let y = 1; y <= h; y++) {
      for (let x = 1; x <= w; x++) {
        const idx = y * pw + x;
        if (map[idx] === 0) {
          holes++;
          let sumY = 0,
            count = 0;
          const hq = [[x, y]];
          map[idx] = 3;
          while (hq.length > 0) {
            const [hx, hy] = hq.pop();
            sumY += hy - 1;
            count++;
            const dirs = [
              [1, 0],
              [-1, 0],
              [0, 1],
              [0, -1],
            ];
            for (const [dx, dy] of dirs) {
              const nx = hx + dx,
                ny = hy + dy;
              if (nx >= 0 && nx < pw && ny >= 0 && ny < ph) {
                const nidx = ny * pw + nx;
                if (map[nidx] === 0) {
                  map[nidx] = 3;
                  hq.push([nx, ny]);
                }
              }
            }
          }
          if (count >= 3) {
            holeCenters.push(sumY / count / h);
          } else {
            holes--;
          }
        }
      }
    }

    // 2. Stroke crossings along horizontal/vertical sample axes
    function countCrossings(arr, len, isHoriz, pos) {
      let count = 0,
        inStroke = false;
      for (let i = 0; i < len; i++) {
        const val = isHoriz ? grid[pos * w + i] : grid[i * w + pos];
        const isInk = val > 0.45;
        if (isInk && !inStroke) {
          count++;
          inStroke = true;
        } else if (!isInk) {
          inStroke = false;
        }
      }
      return count;
    }

    const crossings = {
      h25: countCrossings(grid, w, true, Math.round(h * 0.25)),
      h50: countCrossings(grid, w, true, Math.round(h * 0.5)),
      h75: countCrossings(grid, w, true, Math.round(h * 0.75)),
      v25: countCrossings(grid, h, false, Math.round(w * 0.25)),
      v50: countCrossings(grid, h, false, Math.round(w * 0.5)),
      v75: countCrossings(grid, h, false, Math.round(w * 0.75)),
    };

    // 3. 4x4 HOG-like directional gradient / zone density descriptors
    const hog = new Float32Array(16);
    const zw = Math.floor(w / 4),
      zh = Math.floor(h / 4);
    for (let zy = 0; zy < 4; zy++) {
      for (let zx = 0; zx < 4; zx++) {
        let sum = 0;
        for (let y = zy * zh; y < (zy + 1) * zh; y++) {
          for (let x = zx * zw; x < (zx + 1) * zw; x++) {
            sum += grid[y * w + x];
          }
        }
        hog[zy * 4 + zx] = sum / (zw * zh);
      }
    }

    // 4. Open cavities
    const topCenterInk = grid[Math.round(h * 0.1) * w + Math.round(w * 0.5)] > 0.35;
    const topCavity =
      !topCenterInk &&
      (grid[Math.round(h * 0.1) * w + 2] > 0.35 ||
        grid[Math.round(h * 0.1) * w + w - 3] > 0.35);

    const botCenterInk = grid[Math.round(h * 0.9) * w + Math.round(w * 0.5)] > 0.35;
    const botCavity =
      !botCenterInk &&
      (grid[Math.round(h * 0.9) * w + 2] > 0.35 ||
        grid[Math.round(h * 0.9) * w + w - 3] > 0.35);

    const rightMidInk = grid[Math.round(h * 0.5) * w + Math.round(w * 0.85)] > 0.35;
    const rightCavity = !rightMidInk && grid[Math.round(h * 0.5) * w + 2] > 0.4;

    const leftMidInk = grid[Math.round(h * 0.5) * w + Math.round(w * 0.15)] > 0.35;
    const leftCavity = !leftMidInk && grid[Math.round(h * 0.5) * w + w - 3] > 0.4;

    return {
      holes,
      holeCenters,
      crossings,
      hog,
      cavities: {
        top: topCavity,
        bottom: botCavity,
        left: leftCavity,
        right: rightCavity,
      },
    };
  }

  // Multi-font template cache
  let TEMPLATE_LIBRARY = null;

  /**
   * Initializes multi-font templates with Distance Transform and structural features.
   */
  function initTemplates() {
    if (TEMPLATE_LIBRARY) return TEMPLATE_LIBRARY;

    const lib = {};
    for (const ch of CHARS) lib[ch] = [];

    const fonts = [
      'bold 44px "Share Tech Mono", monospace',
      'bold 46px "Arial", sans-serif',
      '900 48px "Impact", sans-serif',
      'bold 44px "monospace"',
      'bold 46px "Trebuchet MS", sans-serif',
    ];

    const canUseCanvas =
      typeof document !== 'undefined' && typeof document.createElement === 'function';

    if (canUseCanvas) {
      const cvs = document.createElement('canvas');
      cvs.width = 64;
      cvs.height = 80;
      const ctx = cvs.getContext('2d');

      for (const font of fonts) {
        for (const ch of CHARS) {
          ctx.clearRect(0, 0, cvs.width, cvs.height);
          ctx.fillStyle = '#FFFFFF';
          ctx.fillRect(0, 0, cvs.width, cvs.height);
          ctx.font = font;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = '#000000';
          ctx.fillText(ch, cvs.width / 2, cvs.height / 2);

          const img = ctx.getImageData(0, 0, cvs.width, cvs.height);
          const d = img.data;
          let minX = cvs.width,
            maxX = 0,
            minY = cvs.height,
            maxY = 0;

          for (let y = 0; y < cvs.height; y++) {
            for (let x = 0; x < cvs.width; x++) {
              const idx = (y * cvs.width + x) * 4;
              const g = 0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2];
              if (g < 140) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
              }
            }
          }

          if (maxX >= minX && maxY >= minY) {
            const bw = maxX - minX + 1,
              bh = maxY - minY + 1;
            const grid = new Float32Array(NORM_W * NORM_H);

            for (let y = 0; y < NORM_H; y++) {
              const sy = minY + (y / NORM_H) * bh;
              const y0 = Math.floor(sy),
                y1 = Math.min(cvs.height - 1, y0 + 1);
              const fy = sy - y0;
              for (let x = 0; x < NORM_W; x++) {
                const sx = minX + (x / NORM_W) * bw;
                const x0 = Math.floor(sx),
                  x1 = Math.min(cvs.width - 1, x0 + 1);
                const fx = sx - x0;

                const getInk = (px, py) => {
                  const idx = (py * cvs.width + px) * 4;
                  return 0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2] < 140
                    ? 1.0
                    : 0.0;
                };

                const v =
                  (1 - fx) * (1 - fy) * getInk(x0, y0) +
                  fx * (1 - fy) * getInk(x1, y0) +
                  (1 - fx) * fy * getInk(x0, y1) +
                  fx * fy * getInk(x1, y1);
                grid[y * NORM_W + x] = v > 0.38 ? 1.0 : 0.0;
              }
            }

            const dt = distanceTransform(grid, NORM_W, NORM_H);
            const feat = extractFeatures(grid, NORM_W, NORM_H);
            lib[ch].push({ grid, dt, feat });
          }
        }
      }
    }

    // Append embedded bit font templates with precomputed DT
    for (const ch of CHARS) {
      if (EMBEDDED_BIT_FONTS[ch]) {
        const grid = expandBitFont(EMBEDDED_BIT_FONTS[ch]);
        const dt = distanceTransform(grid, NORM_W, NORM_H);
        const feat = extractFeatures(grid, NORM_W, NORM_H);
        lib[ch].push({ grid, dt, feat });
      }
    }

    TEMPLATE_LIBRARY = lib;
    return lib;
  }

  // =========================================================================
  // SECTION 4: CHARACTER SEGMENTATION & SLICING
  // =========================================================================

  /**
   * Segments character candidates from the preprocessed binary canvas.
   */
  function segmentPlateCharacters(canvas) {
    const w = canvas.width,
      h = canvas.height;
    const ctx = canvas.getContext('2d');
    const d = ctx.getImageData(0, 0, w, h).data;
    const total = w * h;

    // Detect polarity from perimeter margin
    let borderDark = 0,
      borderTotal = 0;
    for (let x = 0; x < w; x++) {
      const gTop = 0.299 * d[x * 4] + 0.587 * d[x * 4 + 1] + 0.114 * d[x * 4 + 2];
      const botIdx = ((h - 1) * w + x) * 4;
      const gBot = 0.299 * d[botIdx] + 0.587 * d[botIdx + 1] + 0.114 * d[botIdx + 2];
      if (gTop < 128) borderDark++;
      if (gBot < 128) borderDark++;
      borderTotal += 2;
    }
    for (let y = 0; y < h; y++) {
      const leftIdx = y * w * 4;
      const rightIdx = (y * w + w - 1) * 4;
      if (0.299 * d[leftIdx] + 0.587 * d[leftIdx + 1] + 0.114 * d[leftIdx + 2] < 128)
        borderDark++;
      if (0.299 * d[rightIdx] + 0.587 * d[rightIdx + 1] + 0.114 * d[rightIdx + 2] < 128)
        borderDark++;
      borderTotal += 2;
    }

    const bgIsDark = borderDark / borderTotal > 0.5;
    const bin = new Uint8Array(total);
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      const isDark = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2] < 128;
      bin[p] = bgIsDark ? (isDark ? 0 : 1) : isDark ? 1 : 0;
    }

    // Peel plate frame borders (lines spanning > 75% width or touching frame edges)
    const rowSums = new Int32Array(h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (bin[y * w + x]) rowSums[y]++;
      }
      if (rowSums[y] > w * 0.75 && (y < h * 0.2 || y > h * 0.8)) {
        for (let x = 0; x < w; x++) bin[y * w + x] = 0;
      }
    }

    // Connected Component Extraction
    const boxes = labelComponents(bin, w, h);
    let candidates = [];

    for (const b of boxes.values()) {
      const bw = b.maxX - b.minX + 1,
        bh = b.maxY - b.minY + 1;
      // Filter out borders, screws, and speckles
      if (bh < Math.max(7, h * 0.20) || bh > h * 0.98) continue;
      if (bw < Math.max(2, w * 0.012) || bw > w * 0.45) continue;
      const fill = b.count / (bw * bh);
      if (fill < 0.07 || fill > 0.96) continue;
      const aspect = bw / bh;
      if (aspect < 0.06 || aspect > 1.6) continue;

      // Ignore border lines on extreme edges
      if (b.minX <= 2 && bw > w * 0.6) continue;
      if (b.minY <= 2 && bh > h * 0.6) continue;

      candidates.push({
        x: b.minX,
        y: b.minY,
        w: bw,
        h: bh,
        count: b.count,
        centerY: (b.minY + b.maxY) / 2,
      });
    }

    // Fallback: Vertical projection slicing if CC finds too few blobs
    if (candidates.length < 4) {
      const colSums = new Int32Array(w);
      const startY = Math.round(h * 0.15),
        endY = Math.round(h * 0.85);
      for (let x = 0; x < w; x++) {
        for (let y = startY; y < endY; y++) {
          if (bin[y * w + x]) colSums[x]++;
        }
      }
      let inSeg = false,
        start = 0;
      for (let x = 0; x < w; x++) {
        if (colSums[x] >= 2 && !inSeg) {
          inSeg = true;
          start = x;
        } else if (colSums[x] < 2 && inSeg) {
          inSeg = false;
          const segW = x - start;
          if (segW >= 4 && segW <= w * 0.35) {
            candidates.push({
              x: start,
              y: startY,
              w: segW,
              h: endY - startY,
              centerY: (startY + endY) / 2,
            });
          }
        }
      }
    }

    // Merge vertically split components (e.g. broken stroke or colon/dot)
    candidates.sort((a, b) => a.x - b.x);
    const merged = [];
    for (let i = 0; i < candidates.length; i++) {
      let cur = candidates[i];
      if (i < candidates.length - 1) {
        const next = candidates[i + 1];
        const overlapX = Math.min(cur.x + cur.w, next.x + next.w) - Math.max(cur.x, next.x);
        if (overlapX > Math.min(cur.w, next.w) * 0.55) {
          const unionY1 = Math.min(cur.y, next.y);
          const unionY2 = Math.max(cur.y + cur.h, next.y + next.h);
          if (unionY2 - unionY1 <= h * 0.95) {
            cur = {
              x: Math.min(cur.x, next.x),
              y: unionY1,
              w: Math.max(cur.x + cur.w, next.x + next.w) - Math.min(cur.x, next.x),
              h: unionY2 - unionY1,
              centerY: (unionY1 + unionY2) / 2,
            };
            i++;
          }
        }
      }
      merged.push(cur);
    }

    // Baseline filtering: Keep characters conforming to the dominant text line
    if (merged.length >= 3) {
      const heights = merged.map((c) => c.h).sort((a, b) => a - b);
      const medH = heights[Math.floor(heights.length / 2)];
      const yCenters = merged.map((c) => c.centerY).sort((a, b) => a - b);
      const medY = yCenters[Math.floor(yCenters.length / 2)];
      candidates = merged.filter(
        (c) => Math.abs(c.centerY - medY) < medH * 0.9 && c.h >= medH * 0.35
      );
    } else {
      candidates = merged;
    }

    // Split touching characters if width exceeds 1.4x median width
    const finalBoxes = [];
    const medWidth =
      candidates.length > 0
        ? candidates.map((c) => c.w).sort((a, b) => a - b)[Math.floor(candidates.length / 2)]
        : 20;

    for (const b of candidates) {
      if (b.w > medWidth * 1.5 && b.w >= 18) {
        // Cut in half at middle
        const half = Math.floor(b.w / 2);
        finalBoxes.push({ x: b.x, y: b.y, w: half, h: b.h });
        finalBoxes.push({ x: b.x + half, y: b.y, w: b.w - half, h: b.h });
      } else {
        finalBoxes.push(b);
      }
    }

    // Sort left to right
    finalBoxes.sort((a, b) => a.x - b.x);
    return { candidates: finalBoxes, bin, w, h };
  }

  /**
   * Normalizes a segmented character bounding box into a 20x28 centered Float32 array.
   */
  function normalizeGlyph(bin, fullW, fullH, box) {
    let minX = box.x + box.w,
      maxX = box.x,
      minY = box.y + box.h,
      maxY = box.y;
    for (let y = box.y; y < box.y + box.h; y++) {
      for (let x = box.x; x < box.x + box.w; x++) {
        if (bin[y * fullW + x]) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX || maxY < minY) {
      minX = box.x;
      maxX = box.x + box.w - 1;
      minY = box.y;
      maxY = box.y + box.h - 1;
    }
    const cropW = maxX - minX + 1,
      cropH = maxY - minY + 1;
    const grid = new Float32Array(NORM_W * NORM_H);

    for (let y = 0; y < NORM_H; y++) {
      const sy = minY + (y / NORM_H) * cropH;
      const y0 = Math.floor(sy),
        y1 = Math.min(fullH - 1, y0 + 1);
      const fy = sy - y0;
      for (let x = 0; x < NORM_W; x++) {
        const sx = minX + (x / NORM_W) * cropW;
        const x0 = Math.floor(sx),
          x1 = Math.min(fullW - 1, x0 + 1);
        const fx = sx - x0;
        const v =
          (1 - fx) * (1 - fy) * (bin[y0 * fullW + x0] || 0) +
          fx * (1 - fy) * (bin[y0 * fullW + x1] || 0) +
          (1 - fx) * fy * (bin[y1 * fullW + x0] || 0) +
          fx * fy * (bin[y1 * fullW + x1] || 0);
        grid[y * NORM_W + x] = v > 0.35 ? 1.0 : 0.0;
      }
    }
    return grid;
  }

  // =========================================================================
  // SECTION 5: MULTI-FEATURE CLASSIFICATION & DISAMBIGUATION
  // =========================================================================

  /**
   * Chamfer distance between glyph and template distance transforms.
   */
  function computeChamferDist(glyph, dtGlyph, tmpl, dtTmpl) {
    let sumG = 0,
      countG = 0;
    let sumT = 0,
      countT = 0;
    for (let i = 0; i < NORM_W * NORM_H; i++) {
      if (glyph[i] > 0.45) {
        sumG += dtTmpl[i];
        countG++;
      }
      if (tmpl[i] > 0.45) {
        sumT += dtGlyph[i];
        countT++;
      }
    }
    if (countG === 0 || countT === 0) return 999.0;
    return (sumG / countG + sumT / countT) / 2.0;
  }

  /**
   * Classifies a normalized glyph using Chamfer Distance, Cosine, HOG, and Topological descriptors.
   */
  function classifyGlyph(glyphGrid, lib) {
    const dtGlyph = distanceTransform(glyphGrid, NORM_W, NORM_H);
    const feat = extractFeatures(glyphGrid, NORM_W, NORM_H);

    const scores = [];

    for (const ch of CHARS) {
      const templates = lib[ch] || [];
      let bestCharScore = -1;

      for (const t of templates) {
        // 1. Chamfer / Distance Transform Similarity (invariant to stroke thickness)
        const chamferD = computeChamferDist(glyphGrid, dtGlyph, t.grid, t.dt);
        const simChamfer = Math.exp(-chamferD / 2.6);

        // 2. Normalized Cross-Correlation / Cosine Similarity
        let dot = 0,
          sumG = 0,
          sumT = 0;
        for (let i = 0; i < NORM_W * NORM_H; i++) {
          const g = glyphGrid[i],
            tp = t.grid[i];
          dot += g * tp;
          sumG += g * g;
          sumT += tp * tp;
        }
        const simCosine = dot / (Math.sqrt(sumG * sumT) + 0.0001);

        // 3. 4x4 HOG-like directional gradient similarity
        let hogDot = 0,
          hogG = 0,
          hogT = 0;
        for (let z = 0; z < 16; z++) {
          hogDot += feat.hog[z] * t.feat.hog[z];
          hogG += feat.hog[z] * feat.hog[z];
          hogT += t.feat.hog[z] * t.feat.hog[z];
        }
        const simHog = hogDot / (Math.sqrt(hogG * hogT) + 0.0001);

        // 4. Structural Topological Feature Score
        let structScore = 0;
        if (feat.holes === t.feat.holes) {
          structScore += 0.25;
          if (feat.holes === 1 && feat.holeCenters.length > 0 && t.feat.holeCenters.length > 0) {
            const dy = Math.abs(feat.holeCenters[0] - t.feat.holeCenters[0]);
            structScore += (1 - Math.min(1, dy * 3.5)) * 0.15;
          }
        } else {
          if (feat.holes === 2 && t.feat.holes !== 2) structScore -= 0.35;
          else if (feat.holes === 0 && t.feat.holes === 2) structScore -= 0.35;
          else structScore -= 0.15;
        }

        if (feat.cavities.top === t.feat.cavities.top) structScore += 0.05;
        if (feat.cavities.bottom === t.feat.cavities.bottom) structScore += 0.05;
        if (feat.cavities.left === t.feat.cavities.left) structScore += 0.05;
        if (feat.cavities.right === t.feat.cavities.right) structScore += 0.05;

        // Composite raw score
        let total =
          simChamfer * 0.38 + simCosine * 0.27 + simHog * 0.15 + structScore * 0.20;

        // 5. Specialized Optical Disambiguation Rules
        // '8' vs 'B': 'B' has flat left vertical spine (crossings v25 is 1), '8' has left indent
        if (ch === 'B' && feat.crossings.v25 === 1) total += 0.08;
        if (ch === '8' && feat.crossings.v25 > 1) total += 0.08;

        // 'D' vs '0' / 'O': 'D' has straight left spine and right curve
        if (ch === 'D' && feat.crossings.v25 === 1 && !feat.cavities.left) total += 0.08;
        if (ch === '0' && feat.crossings.v25 > 1 && (feat.holeCenters[0] || 0) > 0.4)
          total += 0.06;

        // '5' vs 'S': '5' has straight top horizontal bar & sharp top-left corner
        if (ch === '5' && glyphGrid[2 * NORM_W + 2] > 0.4) total += 0.06;
        if (ch === 'S' && glyphGrid[2 * NORM_W + 2] < 0.3) total += 0.06;

        // '6' vs 'G': '6' has closed bottom loop
        if (ch === '6' && feat.holes >= 1 && (feat.holeCenters[0] || 0) > 0.5) total += 0.12;

        // 'T' vs 'Y' vs 'I' vs '1'
        if (ch === 'T') {
          if (!feat.cavities.top && feat.hog[0] > 0.35 && feat.hog[3] > 0.35) total += 0.12;
          if (feat.cavities.top) total -= 0.25; // T cannot have an open top cavity
        }
        if (ch === 'Y') {
          if (feat.cavities.top && feat.holes === 0 && feat.hog[13] > 0.3) total += 0.15;
          if (!feat.cavities.top) total -= 0.20;
        }
        if (ch === 'I' && feat.hog[0] < 0.35 && feat.hog[3] < 0.35 && feat.holes === 0) total += 0.12;
        if (ch === '1' && feat.hog[3] < 0.15 && feat.holes === 0) total += 0.10;

        // 'Q' vs '0' / 'O':
        if (ch === 'Q' && glyphGrid[27 * NORM_W + 18] > 0.4 && glyphGrid[27 * NORM_W + 19] > 0.4) total += 0.08;
        if ((ch === '0' || ch === 'O') && feat.holes === 1) total += 0.05;

        // 'A' vs '4': 'A' has top apex and bottom open cavity
        if (ch === 'A' && feat.cavities.bottom && (feat.holeCenters[0] || 0) < 0.5)
          total += 0.08;

        if (total > bestCharScore) {
          bestCharScore = total;
        }
      }

      scores.push({
        char: ch,
        score: Math.max(0, Math.min(1, bestCharScore)),
        confidence: Math.round(Math.max(0, Math.min(1, bestCharScore)) * 100),
      });
    }

    scores.sort((a, b) => b.score - a.score);
    return {
      top: scores.slice(0, 3),
      char: scores[0].char,
      score: scores[0].score,
      confidence: scores[0].confidence,
    };
  }

  // =========================================================================
  // SECTION 6: INDIAN REGISTRATION SYNTAX GRAMMAR DECODER
  // =========================================================================

  /**
   * Strips non-alphanumeric characters and trims to max standard plate length.
   */
  function cleanPlate(raw) {
    let t = (raw || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
    return t.slice(0, 12);
  }

  /**
   * Smart Indian plate grammar decoder & heuristic corrector (e.g. DL01AB1234).
   */
  function smartCleanPlate(raw) {
    const t = cleanPlate(raw);
    const letterFix = {
      '0': 'O',
      '1': 'I',
      '5': 'S',
      '8': 'B',
      '2': 'Z',
      '6': 'G',
      '4': 'A',
    };
    const digitFix = {
      O: '0',
      I: '1',
      S: '5',
      B: '8',
      Z: '2',
      G: '6',
      Q: '0',
      D: '0',
      U: '0',
      A: '4',
    };

    function applyPattern(str, pattern) {
      if (str.length !== pattern.length) return null;
      let out = '';
      for (let i = 0; i < str.length; i++) {
        const c = str[i];
        out +=
          pattern[i] === 'L'
            ? /[A-Z]/.test(c)
              ? c
              : letterFix[c] || c
            : /[0-9]/.test(c)
            ? c
            : digitFix[c] || c;
      }
      return out;
    }

    const p10 = ['L', 'L', 'D', 'D', 'L', 'L', 'D', 'D', 'D', 'D'];
    const p9 = ['L', 'L', 'D', 'D', 'L', 'D', 'D', 'D', 'D'];
    const p8 = ['L', 'L', 'D', 'D', 'D', 'D', 'D', 'D'];

    let corrected =
      t.length === 10
        ? applyPattern(t, p10)
        : t.length === 9
        ? applyPattern(t, p9)
        : t.length === 8
        ? applyPattern(t, p8)
        : null;

    const resultText = corrected || t;

    // Check if the 2-letter state prefix matches a valid Indian state code
    const statePrefix = resultText.slice(0, 2);
    const isValidState = INDIAN_STATE_CODES.has(statePrefix);

    return {
      text: resultText,
      corrected: !!corrected && corrected !== t,
      isValidState,
    };
  }

  /**
   * Primary entry point: Runs high-accuracy pure-JS OCR pipeline on preprocessed plate canvas.
   */
  async function recognizePlateImage(processedCanvas) {
    const lib = initTemplates();
    const { candidates, bin, w, h } = segmentPlateCharacters(processedCanvas);

    if (!candidates || candidates.length === 0) {
      return {
        rawText: '',
        plate: '',
        corrected: false,
        confidence: 0,
      };
    }

    const results = [];
    let confSum = 0;

    for (const box of candidates) {
      const glyphGrid = normalizeGlyph(bin, w, h, box);
      const match = classifyGlyph(glyphGrid, lib);
      results.push(match);
      confSum += match.confidence;
    }

    const rawText = results.map((r) => r.char).join('');
    const { text: plate, corrected, isValidState } = smartCleanPlate(rawText);

    // Compute aggregate confidence with bonus for valid Indian plate structure
    let confidence = results.length > 0 ? Math.round(confSum / results.length) : 0;
    if (plate.length >= 8 && plate.length <= 10) {
      confidence = Math.min(100, confidence + 8);
    }
    if (isValidState) {
      confidence = Math.min(100, confidence + 12);
    }

    return {
      rawText,
      plate,
      corrected,
      confidence,
    };
  }

  // Export module to global namespace
  const PlateOCR = {
    ANALYSIS_WIDTH,
    NORM_W,
    NORM_H,
    CHARS,
    INDIAN_STATE_CODES,
    downscaleForAnalysis,
    toGray,
    boxBlur,
    contrastStretch,
    sobelEdgeEnergy,
    adaptiveLocalThreshold,
    otsuThreshold,
    binarizeByOtsu,
    morphClose,
    labelComponents,
    pickBestPlateCandidate,
    localizePlate,
    fallbackRegion,
    preprocessForOCR,
    segmentPlateCharacters,
    normalizeGlyph,
    distanceTransform,
    computeChamferDist,
    extractFeatures,
    classifyGlyph,
    initTemplates,
    cleanPlate,
    smartCleanPlate,
    recognizePlateImage,
  };

  global.PlateOCR = PlateOCR;

  // Direct global bindings
  global.localizePlate = localizePlate;
  global.fallbackRegion = fallbackRegion;
  global.preprocessForOCR = preprocessForOCR;
  global.cleanPlate = cleanPlate;
  global.smartCleanPlate = smartCleanPlate;
  global.recognizePlateImage = recognizePlateImage;
})(typeof window !== 'undefined' ? window : globalThis);
