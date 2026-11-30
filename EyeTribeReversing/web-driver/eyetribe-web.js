/**
 * eyetribe-web.js
 * 100% browser-based WebUSB + UVC IR LED wake-up, pupil/glint tracking,
 * and 9-point 2nd-order polynomial calibration for The Eye Tribe tracker.
 */

export class EyeTribeTracker {
  constructor(options = {}) {
    this.options = {
      // UVC control constants for Eye Tribe IR illumination
      vendorId: options.vendorId ?? 0x05a9,       // Common Eye Tribe / UVC VID; adjust if your device enumerates differently
      uvcInterfaceNumber: options.uvcInterfaceNumber ?? 0,
      uvcUnitId: options.uvcUnitId ?? 3,
      uvcSelector: options.uvcSelector ?? 3,
      irLedMask: options.irLedMask ?? 0b1111,    // 4 columns of IR LEDs

      // Video capture & canvas downsampling
      width: options.width ?? 320,
      height: options.height ?? 240,

      // Pupil (dark) & glint (bright) thresholding in [0..255] luma
      pupilMaxLuma: options.pupilMaxLuma ?? 45,
      glintMinLuma: options.glintMinLuma ?? 215,
      minPupilPixels: options.minPupilPixels ?? 18,
      maxPupilPixels: options.maxPupilPixels ?? 1800,
      minGlintPixels: options.minGlintPixels ?? 2,
      maxGlintPixels: options.maxGlintPixels ?? 250,

      // Search ROI around previous pupil to keep tracking fast & locked on
      roiRadiusNorm: options.roiRadiusNorm ?? 0.28,
      vectorSmoothing: options.vectorSmoothing ?? 0.45,
      screenSmoothing: options.screenSmoothing ?? 0.35,
      blinkHoldMs: options.blinkHoldMs ?? 120
    };

    this.usbDevice = null;
    this.videoEl = null;
    this.stream = null;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.options.width;
    this.canvas.height = this.options.height;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });

    this.rafId = null;
    this.running = false;
    this.gazeListener = null;
    this.debugListener = null;

    // Tracking state
    this.smoothedVector = null;
    this.smoothedScreen = null;
    this.lastValidVector = null;
    this.lastPupilNorm = null;
    this.lastValidAt = 0;
    this.lastGlintDrift = { dx: 0, dy: 0 };
    this.baselineGlint = null;

    // Calibration state: array of { vx, vy, sx, sy }
    this.calibrationSamples = [];
    this.polyCoeffsX = null; // 6-term quadratic coefficients for screen X
    this.polyCoeffsY = null; // 6-term quadratic coefficients for screen Y
    this.isCalibrated = false;
  }

  /**
   * Step 1: Request WebUSB access, claim UVC control interface, and turn on IR LEDs.
   * Note: Must be called from a user gesture (e.g. button click).
   */
  async wakeUpHardware(existingDevice = null) {
    if (!('usb' in navigator)) {
      throw new Error('WebUSB is not supported in this browser (use Chrome, Edge, or Opera).');
    }

    const device = existingDevice || await navigator.usb.requestDevice({
      filters: [{ vendorId: this.options.vendorId }]
    });

    this.usbDevice = device;

    if (!device.opened) {
      await device.open();
    }

    if (device.configuration === null) {
      await device.selectConfiguration(1);
    }

    const ifaceNum = this._findUvcControlInterface(device) ?? this.options.uvcInterfaceNumber;

    try {
      await device.claimInterface(ifaceNum);
    } catch (err) {
      console.warn(`Could not claim USB interface ${ifaceNum} directly:`, err);
    }

    // UVC_SET_CUR = 0x01, class interface request = 0x21
    // wValue = (selector << 8), wIndex = (unitId << 8) | ifaceNum
    const wValue = (this.options.uvcSelector << 8) & 0xffff;
    const wIndex = ((this.options.uvcUnitId << 8) | ifaceNum) & 0xffff;
    const payload = new Uint8Array([this.options.irLedMask & 0xff]);

    const result = await device.controlTransferOut({
      requestType: 'class',
      recipient: 'interface',
      request: 0x01, // UVC SET_CUR
      value: wValue,
      index: wIndex
    }, payload);

    if (result.status !== 'ok') {
      throw new Error(`UVC SET_CUR failed with status: ${result.status}`);
    }

    return device;
  }

  _findUvcControlInterface(device) {
    const config = device.configuration;
    if (!config) return null;
    for (const iface of config.interfaces) {
      for (const alt of iface.alternates) {
        // USB Video Class (0x0E), VideoControl subclass (0x01)
        if (alt.interfaceClass === 0x0e && alt.interfaceSubclass === 0x01) {
          return iface.interfaceNumber;
        }
      }
    }
    return null;
  }

  /**
   * Step 2: Open camera stream via getUserMedia and start the pupil/glint loop.
   * @param {HTMLVideoElement|null} videoElement Optional preview <video> element.
   */
  async start(videoElement = null) {
    if (!('mediaDevices' in navigator) || !navigator.mediaDevices.getUserMedia) {
      throw new Error('getUserMedia is not available in this browser.');
    }

    this.videoEl = videoElement || document.createElement('video');
    this.videoEl.playsInline = true;
    this.videoEl.muted = true;

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: this.options.width },
        height: { ideal: this.options.height },
        frameRate: { ideal: 60, min: 30 }
      },
      audio: false
    });

    this.videoEl.srcObject = this.stream;
    await this.videoEl.play();

    this.running = true;
    this._loop(performance.now());
  }

  stop() {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }
  }

  setGazeListener(cb) {
    this.gazeListener = typeof cb === 'function' ? cb : null;
  }

  setDebugListener(cb) {
    this.debugListener = typeof cb === 'function' ? cb : null;
  }

  resetHeadBaseline() {
    this.baselineGlint = null;
    this.lastGlintDrift = { dx: 0, dy: 0 };
  }

  /**
   * Calibration API:
   * Call while the user is fixating on (screenX, screenY).
   * Returns true if a valid pupil+glint sample was captured.
   */
  recordCalibrationSample(screenX, screenY) {
    const vec = this.smoothedVector || this.lastValidVector;
    if (!vec || !Number.isFinite(vec.dx) || !Number.isFinite(vec.dy)) {
      return false;
    }
    this.calibrationSamples.push({
      vx: vec.dx,
      vy: vec.dy,
      sx: screenX,
      sy: screenY
    });
    return true;
  }

  clearCalibration() {
    this.calibrationSamples = [];
    this.polyCoeffsX = null;
    this.polyCoeffsY = null;
    this.isCalibrated = false;
  }

  /**
   * Fits a 2nd-order 2D polynomial:
   *   P(dx, dy) = c0 + c1*dx + c2*dy + c3*dx^2 + c4*dx*dy + c5*dy^2
   * using normal equations + small ridge regularization for numerical stability.
   * Requires at least 6 points (standard 9-point calibration works well).
   */
  solveCalibration(samples = this.calibrationSamples) {
    if (!Array.isArray(samples) || samples.length < 6) {
      throw new Error(`Need at least 6 calibration samples (got ${samples?.length ?? 0}).`);
    }

    const n = samples.length;
    const numTerms = 6;
    const A = Array.from({ length: n }, (_, i) => {
      const { vx, vy } = samples[i];
      return [1, vx, vy, vx * vx, vx * vy, vy * vy];
    });

    const bx = samples.map(s => s.sx);
    const by = samples.map(s => s.sy);

    // Build (A^T * A + lambda * I) and A^T * b
    const ata = Array.from({ length: numTerms }, () => Array(numTerms).fill(0));
    const atx = Array(numTerms).fill(0);
    const aty = Array(numTerms).fill(0);
    const ridge = 1e-6;

    for (let i = 0; i < n; i++) {
      const row = A[i];
      for (let r = 0; r < numTerms; r++) {
        atx[r] += row[r] * bx[i];
        aty[r] += row[r] * by[i];
        for (let c = 0; c < numTerms; c++) {
          ata[r][c] += row[r] * row[c];
        }
      }
    }

    for (let d = 0; d < numTerms; d++) {
      ata[d][d] += ridge;
    }

    this.polyCoeffsX = this._solveLinearSystem(ata.map(r => r.slice()), atx.slice());
    this.polyCoeffsY = this._solveLinearSystem(ata.map(r => r.slice()), aty.slice());
    this.isCalibrated = Boolean(this.polyCoeffsX && this.polyCoeffsY);
    return this.isCalibrated;
  }

  /**
   * Gaussian elimination with partial pivoting for 6x6 system.
   */
  _solveLinearSystem(M, b) {
    const size = b.length;
    for (let col = 0; col < size; col++) {
      let pivotRow = col;
      let maxVal = Math.abs(M[col][col]);
      for (let row = col + 1; row < size; row++) {
        const val = Math.abs(M[row][col]);
        if (val > maxVal) {
          maxVal = val;
          pivotRow = row;
        }
      }
      if (maxVal < 1e-12) return null;

      if (pivotRow !== col) {
        [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
        [b[col], b[pivotRow]] = [b[pivotRow], b[col]];
      }

      const pivot = M[col][col];
      for (let row = col + 1; row < size; row++) {
        const factor = M[row][col] / pivot;
        if (factor === 0) continue;
        for (let k = col; k < size; k++) {
          M[row][k] -= factor * M[col][k];
        }
        b[row] -= factor * b[col];
      }
    }

    const x = Array(size).fill(0);
    for (let row = size - 1; row >= 0; row--) {
      let sum = b[row];
      for (let col = row + 1; col < size; col++) {
        sum -= M[row][col] * x[col];
      }
      x[row] = sum / M[row][row];
    }
    return x;
  }

  _evalPoly(coeffs, dx, dy) {
    if (!coeffs || coeffs.length !== 6) return null;
    return (
      coeffs[0] +
      coeffs[1] * dx +
      coeffs[2] * dy +
      coeffs[3] * dx * dx +
      coeffs[4] * dx * dy +
      coeffs[5] * dy * dy
    );
  }

  /**
   * Extracts dark pupil centroid and bright corneal glint centroid on <canvas>.
   * Coordinates are returned normalized to [0..1] across width/height.
   */
  _detectPupilAndGlint() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.ctx.drawImage(this.videoEl, 0, 0, w, h);

    const frame = this.ctx.getImageData(0, 0, w, h);
    const data = frame.data;

    let minX = 0;
    let maxX = w - 1;
    let minY = 0;
    let maxY = h - 1;

    // Optional ROI lock around previous pupil to ignore dark edges/hair
    if (this.lastPupilNorm) {
      const radPx = Math.max(24, Math.min(w, h) * this.options.roiRadiusNorm);
      const cx = this.lastPupilNorm.x * w;
      const cy = this.lastPupilNorm.y * h;
      minX = Math.max(0, Math.floor(cx - radPx));
      maxX = Math.min(w - 1, Math.ceil(cx + radPx));
      minY = Math.max(0, Math.floor(cy - radPx));
      maxY = Math.min(h - 1, Math.ceil(cy + radPx));
    }

    let pupilSumX = 0;
    let pupilSumY = 0;
    let pupilCount = 0;

    let glintSumX = 0;
    let glintSumY = 0;
    let glintCount = 0;

    const { pupilMaxLuma, glintMinLuma } = this.options;

    for (let y = minY; y <= maxY; y++) {
      const rowOffset = y * w * 4;
      for (let x = minX; x <= maxX; x++) {
        const idx = rowOffset + x * 4;
        // Monochrome IR sensor has R ≈ G ≈ B; weighted luma handles any slight channel bias
        const luma = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];

        if (luma <= pupilMaxLuma) {
          pupilSumX += x;
          pupilSumY += y;
          pupilCount++;
        } else if (luma >= glintMinLuma) {
          glintSumX += x;
          glintSumY += y;
          glintCount++;
        }
      }
    }

    // Fallback to full frame if ROI lost the pupil
    if (
      this.lastPupilNorm &&
      (pupilCount < this.options.minPupilPixels || pupilCount > this.options.maxPupilPixels)
    ) {
      this.lastPupilNorm = null;
      return this._detectPupilAndGlint();
    }

    const pupilValid =
      pupilCount >= this.options.minPupilPixels &&
      pupilCount <= this.options.maxPupilPixels;
    const glintValid =
      glintCount >= this.options.minGlintPixels &&
      glintCount <= this.options.maxGlintPixels;

    const pupil = pupilValid
      ? { x: (pupilSumX / pupilCount) / w, y: (pupilSumY / pupilCount) / h, pixels: pupilCount }
      : null;

    const glint = glintValid
      ? { x: (glintSumX / glintCount) / w, y: (glintSumY / glintCount) / h, pixels: glintCount }
      : null;

    if (pupil) {
      this.lastPupilNorm = { x: pupil.x, y: pupil.y };
    }

    return { pupil, glint, valid: Boolean(pupil && glint) };
  }

  _loop(now) {
    if (!this.running) return;

    if (this.videoEl && this.videoEl.readyState >= 2) {
      const det = this._detectPupilAndGlint();
      let rawVec = null;

      if (det.valid) {
        // Pupil-to-glint vector (normalized sensor space)
        rawVec = {
          dx: det.pupil.x - det.glint.x,
          dy: det.pupil.y - det.glint.y
        };

        if (!this.smoothedVector) {
          this.smoothedVector = { ...rawVec };
        } else {
          const alpha = this.options.vectorSmoothing;
          this.smoothedVector.dx += (rawVec.dx - this.smoothedVector.dx) * alpha;
          this.smoothedVector.dy += (rawVec.dy - this.smoothedVector.dy) * alpha;
        }

        if (!this.baselineGlint) {
          this.baselineGlint = { x: det.glint.x, y: det.glint.y };
        }
        this.lastGlintDrift = {
          dx: det.glint.x - this.baselineGlint.x,
          dy: det.glint.y - this.baselineGlint.y
        };

        this.lastValidVector = { ...this.smoothedVector };
        this.lastValidAt = now;
      }

      const withinBlinkGrace = (now - this.lastValidAt) <= this.options.blinkHoldMs;
      const activeVec = det.valid
        ? this.smoothedVector
        : (withinBlinkGrace ? this.lastValidVector : null);

      let screenX = this.smoothedScreen?.x ?? null;
      let screenY = this.smoothedScreen?.y ?? null;

      if (activeVec) {
        if (this.isCalibrated) {
          const px = this._evalPoly(this.polyCoeffsX, activeVec.dx, activeVec.dy);
          const py = this._evalPoly(this.polyCoeffsY, activeVec.dx, activeVec.dy);
          if (Number.isFinite(px) && Number.isFinite(py)) {
            if (!this.smoothedScreen) {
              screenX = px;
              screenY = py;
            } else {
              const sAlpha = this.options.screenSmoothing;
              screenX = this.smoothedScreen.x + (px - this.smoothedScreen.x) * sAlpha;
              screenY = this.smoothedScreen.y + (py - this.smoothedScreen.y) * sAlpha;
            }
            this.smoothedScreen = { x: screenX, y: screenY };
          }
        } else {
          // Uncalibrated fallback: map relative vector into viewport center
          const fallbackX = window.innerWidth * (0.5 + activeVec.dx * 4.5);
          const fallbackY = window.innerHeight * (0.5 + activeVec.dy * 4.5);
          screenX = fallbackX;
          screenY = fallbackY;
        }
      }

      if (this.debugListener) {
        this.debugListener({
          ...det,
          vector: activeVec,
          glintDrift: this.lastGlintDrift,
          calibrated: this.isCalibrated
        });
      }

      if (this.gazeListener) {
        this.gazeListener({
          x: screenX,
          y: screenY,
          valid: det.valid || withinBlinkGrace,
          rawValid: det.valid,
          calibrated: this.isCalibrated,
          vector: activeVec,
          glintDrift: this.lastGlintDrift
        }, now);
      }
    }

    this.rafId = requestAnimationFrame((t) => this._loop(t));
  }
}

/**
 * Helper to run a 9-point calibration routine on any page using an EyeTribeTracker instance.
 * Collects samples per point, then solves the 2nd-order polynomial mapping.
 */
export function runNinePointCalibration(tracker, onComplete, onCancel) {
  document.getElementById('eyetribe-cal-overlay')?.remove();

  const points = [
    { x: 0.12, y: 0.15 },
    { x: 0.50, y: 0.15 },
    { x: 0.88, y: 0.15 },
    { x: 0.12, y: 0.50 },
    { x: 0.50, y: 0.50 },
    { x: 0.88, y: 0.50 },
    { x: 0.12, y: 0.85 },
    { x: 0.50, y: 0.85 },
    { x: 0.88, y: 0.85 }
  ];

  const samplesPerPoint = 12;
  const sampleIntervalMs = 75;
  let index = 0;
  let timerId = null;

  tracker.clearCalibration();

  const overlay = document.createElement('div');
  overlay.id = 'eyetribe-cal-overlay';
  overlay.style.cssText = [
    'position:fixed;inset:0;z-index:1000000;',
    'background:rgba(10,14,16,0.95);color:#fff;',
    'display:flex;flex-direction:column;align-items:center;justify-content:center;',
    'font-family:sans-serif;text-align:center;'
  ].join('');

  overlay.innerHTML = `
    <h2 style="margin:0 0 8px;">9-Point Gaze Calibration</h2>
    <p id="et-cal-prompt" style="margin:0 16px 24px;color:#cbd5e1;max-width:520px;">
      Look closely at the cyan dot and click it (or hold gaze) to capture samples.
    </p>
    <button id="et-cal-dot" type="button" style="
      position:fixed;width:42px;height:42px;border-radius:50%;
      border:3px solid #fff;background:#00ffcc;box-shadow:0 0 22px #00ffcc;
      transform:translate(-50%,-50%);cursor:pointer;z-index:1000001;
    "></button>
    <div id="et-cal-status" style="margin-top:48px;color:#00ffcc;font-weight:600;"></div>
    <button id="et-cal-cancel" type="button" style="
      margin-top:18px;padding:8px 16px;border-radius:6px;
      border:1px solid #475569;background:#1e293b;color:#fff;cursor:pointer;
    ">Cancel</button>
  `;

  document.body.appendChild(overlay);

  const dot = overlay.querySelector('#et-cal-dot');
  const status = overlay.querySelector('#et-cal-status');
  const cancelBtn = overlay.querySelector('#et-cal-cancel');

  let capturing = false;
  let capturedCount = 0;

  function cleanup() {
    if (timerId !== null) clearInterval(timerId);
    overlay.remove();
  }

  function showPoint(i) {
    const pt = points[i];
    const sx = window.innerWidth * pt.x;
    const sy = window.innerHeight * pt.y;
    dot.style.left = `${sx}px`;
    dot.style.top = `${sy}px`;
    capturedCount = 0;
    capturing = false;
    status.textContent = `Point ${i + 1} of ${points.length} — Look at dot & click to capture`;
  }

  function startCaptureForCurrentPoint() {
    if (capturing || index >= points.length) return;
    capturing = true;
    capturedCount = 0;

    const pt = points[index];
    const sx = window.innerWidth * pt.x;
    const sy = window.innerHeight * pt.y;

    timerId = setInterval(() => {
      if (tracker.recordCalibrationSample(sx, sy)) {
        capturedCount++;
        status.textContent = `Point ${index + 1}/${points.length}: captured ${capturedCount}/${samplesPerPoint}`;
      } else {
        status.textContent = `Point ${index + 1}/${points.length}: waiting for pupil & glint…`;
      }

      if (capturedCount >= samplesPerPoint) {
        clearInterval(timerId);
        timerId = null;
        capturing = false;
        index++;

        if (index < points.length) {
          showPoint(index);
        } else {
          try {
            tracker.solveCalibration();
            cleanup();
            if (typeof onComplete === 'function') onComplete(tracker.calibrationSamples);
          } catch (err) {
            status.textContent = `Calibration error: ${err.message}`;
          }
        }
      }
    }, sampleIntervalMs);
  }

  dot.addEventListener('click', startCaptureForCurrentPoint);
  cancelBtn.addEventListener('click', () => {
    cleanup();
    if (typeof onCancel === 'function') onCancel();
  });

  showPoint(0);
}
