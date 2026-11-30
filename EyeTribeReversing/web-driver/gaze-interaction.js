/**
 * gaze-interaction.js
 * Adapted AsTeRICS Grid selection engine wired to an IR tracker (e.g. EyeTribeTracker)
 * without requiring WebGazer or TensorFlow FaceMesh.
 */

export function createGazeInteractionController(tracker, options = {}) {
  const SETTINGS_KEY = options.settingsKey || 'eyetribe-gaze-settings-v1';
  const RANGE_KEY = options.rangeKey || 'eyetribe-gaze-range-v1';
  const MODE_KEY = options.modeKey || 'eyetribe-gaze-mode-v1';
  const JOYSTICK_REPEAT_DELAY_MS = 1200;

  // IR pupil/glint loss guard thresholds (ms)
  const BLINK_FREEZE_MAX_MS = 450;
  const LONG_BLINK_MIN_MS = 500;
  const LONG_BLINK_MAX_MS = 1100;
  const EYE_LOSS_TIMEOUT_MS = 1100;

  const QUADRANT_NEIGHBORS = {
    'top-left':     { right: 'top-right',    down: 'bottom-left' },
    'top-right':    { left: 'top-left',     down: 'bottom-right' },
    'bottom-left':  { right: 'bottom-right', up: 'top-left' },
    'bottom-right': { left: 'bottom-left',  up: 'top-right' }
  };

  const DEFAULTS = {
    dwellMs: 900,
    repeatDelayMs: 1200,
    longBlinkEnabled: false,
    smoothing: 0.65,
    directCursorSmoothing: 0.35,
    switchHysteresisMs: 180,
    minStableSamples: 4,
    processingIntervalMs: 50,
    mapRefreshIntervalMs: 5000,
    joystickThreshold: 0.38,
    headCompGain: 0.8,
    offsetX: 0,
    offsetY: 0
  };

  const TUNING = { ...DEFAULTS };

  let activeCells = [];
  let cachedGridBounds = null;
  let cachedMainGridCells = null;
  let cachedMainGridBounds = null;
  let gazeRange = null;
  let interactionMode = 'direct';
  let gazeX = null;
  let gazeY = null;
  let lastGazeAt = 0;
  let smoothedRawGazeX = null;
  let smoothedRawGazeY = null;
  let recentGaze = [];
  let gazeState = null;
  let spatialMapObserver = null;
  let spatialMapResizeObserver = null;
  let spatialMapUpdateTimer = null;
  let recenterOffset = { x: 0, y: 0 };

  // Optional external head pose { centerX, centerY, width } if not using IR glintDrift
  let baselineHeadPose = null;
  let smoothedHeadOffset = { x: 0, y: 0 };
  let lastJoystickStepAt = 0;
  let smoothJoyDx = 0;
  let smoothJoyDy = 0;
  let joystickSelectCooldownUntil = 0;
  let joystickHudRefs = null;

  // Joystick nudge & pullback state
  let nudgeArmed = true;
  let peakNudgeMag = 0;
  let lastSteppedAt = 0;
  let neutralSettledAt = 0;

  // Direct & grouped gaze velocity, settle & nudge state
  let lastDirectGazeX = null;
  let lastDirectGazeY = null;
  let lastDirectGazeAt = 0;
  let directSettledAt = 0;
  let directNudgeArmed = true;
  let directPeakNudgeMag = 0;
  let directLastNudgeAt = 0;
  let directNudgeTarget = null;
  let directNudgeLockedUntil = 0;

  // Row-by-row pattern scan state
  let patternIndex = 0;
  let lastPatternStepAt = 0;
  let patternHoldUntil = 0;

  // IR pupil/glint blink & eye-loss tracking state
  let eyeLostSince = 0;
  let isBlinkingOrLost = false;
  let dwellPausedAt = 0;
  let lastSelectedTarget = null;
  let lastSelectedAt = 0;
  let latestFrame = null;
  let settingsPanelEl = null;

  function loadSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}');
      Object.keys(DEFAULTS).forEach(key => {
        if (typeof DEFAULTS[key] === 'boolean') {
          if (typeof saved[key] === 'boolean') TUNING[key] = saved[key];
          return;
        }
        const value = Number(saved[key]);
        if (Number.isFinite(value)) TUNING[key] = value;
      });
      const savedMode = localStorage.getItem(MODE_KEY);
      if (
        savedMode === 'grouped' ||
        savedMode === 'direct' ||
        savedMode === 'joystick' ||
        savedMode === 'pattern'
      ) {
        interactionMode = savedMode;
      }
    } catch (error) {
      console.warn('Could not load gaze settings:', error);
    }
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(TUNING));
    } catch (error) {
      console.warn('Could not save gaze settings:', error);
    }
  }

  function loadRange() {
    try {
      const saved = JSON.parse(localStorage.getItem(RANGE_KEY) || 'null');
      if (
        saved &&
        Number.isFinite(saved.minX) &&
        Number.isFinite(saved.maxX) &&
        Number.isFinite(saved.minY) &&
        Number.isFinite(saved.maxY) &&
        Number.isFinite(saved.centerX) &&
        Number.isFinite(saved.centerY) &&
        saved.maxX - saved.minX >= 40 &&
        saved.maxY - saved.minY >= 40
      ) {
        gazeRange = saved;
      }
    } catch (error) {
      console.warn('Could not load comfort range:', error);
      gazeRange = null;
    }
  }

  function saveRange() {
    try {
      if (gazeRange) {
        localStorage.setItem(RANGE_KEY, JSON.stringify(gazeRange));
      } else {
        localStorage.removeItem(RANGE_KEY);
      }
    } catch (error) {
      console.warn('Could not save comfort range:', error);
    }
  }

  function getCurrentHeadPose(frame = latestFrame) {
    if (typeof options.headPoseProvider === 'function') {
      const external = options.headPoseProvider(frame);
      if (external && Number.isFinite(external.centerX)) return external;
    }

    // Use normalized glint drift from IR tracker as a lightweight head-shift signal
    if (frame && frame.glintDrift && Number.isFinite(frame.glintDrift.dx) && Number.isFinite(frame.glintDrift.dy)) {
      return {
        centerX: frame.glintDrift.dx,
        centerY: frame.glintDrift.dy,
        width: 1
      };
    }

    return null;
  }

  /**
   * Evaluates pupil/glint validity from the IR tracker instead of FaceMesh EAR.
   */
  function evaluateIrEyeState(frame, now) {
    const hasValidSignal = Boolean(frame && (frame.rawValid ?? frame.valid));

    if (!hasValidSignal) {
      if (!eyeLostSince) eyeLostSince = now;
      const lostDuration = now - eyeLostSince;
      if (lostDuration > EYE_LOSS_TIMEOUT_MS) {
        return 'eye-loss';
      }
      return 'blink';
    }

    const lostDuration = eyeLostSince > 0 ? (now - eyeLostSince) : 0;
    eyeLostSince = 0;

    if (
      lostDuration >= LONG_BLINK_MIN_MS &&
      lostDuration <= LONG_BLINK_MAX_MS
    ) {
      return 'long-blink-release';
    }

    if (lostDuration > 0 && lostDuration <= BLINK_FREEZE_MAX_MS) {
      return 'open';
    }

    return 'open';
  }

  function pauseDwellForBlinkOrLoss(state, now) {
    if (!state) return;
    if (!dwellPausedAt) {
      dwellPausedAt = now;
    }
    if (interactionMode === 'pattern') {
      lastPatternStepAt = now;
    }
  }

  function resumeDwellAfterBlinkOrLoss(state, now) {
    if (!dwellPausedAt) return;
    const pausedDuration = now - dwellPausedAt;
    if (state) {
      if (state.dwellStartedAt > 0) state.dwellStartedAt += pausedDuration;
      if (state.pendingAt > 0) state.pendingAt += pausedDuration;
      if (state.pendingGroupLastSeen > 0) state.pendingGroupLastSeen += pausedDuration;
    }
    if (directSettledAt > 0) directSettledAt += pausedDuration;
    if (directNudgeLockedUntil > 0) directNudgeLockedUntil += pausedDuration;
    if (patternHoldUntil > 0) patternHoldUntil += pausedDuration;
    dwellPausedAt = 0;
  }

  function canSelectElement(element, now) {
    if (!element) return false;
    if (lastSelectedTarget === element && (now - lastSelectedAt) < TUNING.repeatDelayMs) {
      return false;
    }
    return true;
  }

  function activateGazeTarget(element, state, now) {
    if (!canSelectElement(element, now)) return false;
    if (!triggerSelection(element)) return false;

    lastSelectedTarget = element;
    lastSelectedAt = now;
    if (state) {
      state.selectedTarget = element;
      state.dwellStartedAt = now;
    }
    return true;
  }

  function resetHeadPoseBaseline() {
    if (tracker && typeof tracker.resetHeadBaseline === 'function') {
      tracker.resetHeadBaseline();
    }
    baselineHeadPose = getCurrentHeadPose();
    smoothedHeadOffset = { x: 0, y: 0 };
    smoothJoyDx = 0;
    smoothJoyDy = 0;
    joystickSelectCooldownUntil = 0;
    nudgeArmed = true;
    peakNudgeMag = 0;
    neutralSettledAt = 0;
    directNudgeArmed = true;
    directPeakNudgeMag = 0;
    directNudgeTarget = null;
    directNudgeLockedUntil = 0;
  }

  function computeHeadPoseCorrection() {
    if (!TUNING.headCompGain || TUNING.headCompGain <= 0) {
      smoothedHeadOffset = { x: 0, y: 0 };
      return { x: 0, y: 0 };
    }

    const current = getCurrentHeadPose();
    if (!current) {
      smoothedHeadOffset.x *= 0.5;
      smoothedHeadOffset.y *= 0.5;
      return smoothedHeadOffset;
    }

    if (!baselineHeadPose) {
      baselineHeadPose = current;
      return { x: 0, y: 0 };
    }

    const deltaX = (current.centerX - baselineHeadPose.centerX) / baselineHeadPose.width;
    const deltaY = (current.centerY - baselineHeadPose.centerY) / baselineHeadPose.width;
    const maxCorrectionPx = 40;
    const targetX = Math.max(-maxCorrectionPx, Math.min(maxCorrectionPx, -deltaX * 220 * TUNING.headCompGain));
    const targetY = Math.max(-maxCorrectionPx, Math.min(maxCorrectionPx, -deltaY * 220 * TUNING.headCompGain));

    smoothedHeadOffset.x = smoothedHeadOffset.x * 0.75 + targetX * 0.25;
    smoothedHeadOffset.y = smoothedHeadOffset.y * 0.75 + targetY * 0.25;
    return smoothedHeadOffset;
  }

  function computeBoundsFromCells(cells) {
    if (!cells || !cells.length) return null;
    return cells.reduce((bounds, cell) => ({
      left: Math.min(bounds.left, cell.left),
      top: Math.min(bounds.top, cell.top),
      right: Math.max(bounds.right, cell.right),
      bottom: Math.max(bounds.bottom, cell.bottom)
    }), {
      left: Infinity,
      top: Infinity,
      right: -Infinity,
      bottom: -Infinity
    });
  }

  function updateSpatialMap() {
    const nextCells = [];
    let minLeft = Infinity;
    let minTop = Infinity;
    let maxRight = -Infinity;
    let maxBottom = -Infinity;

    const selector = options.cellSelector || '.element-container:not([data-empty="true"]), .gaze-target';
    const elements = document.querySelectorAll(selector);

    for (let i = 0; i < elements.length; i++) {
      const element = elements[i];
      if (!element.isConnected || element.closest('[inert]')) continue;
      if (element.closest('#gaze-settings-panel, #eyetribe-cal-overlay, #gaze-range-overlay, #gaze-recenter-overlay')) continue;

      const rect = element.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;

      const style = window.getComputedStyle(element);
      if (style.display === 'none' || style.visibility === 'hidden') continue;

      if (rect.left < minLeft) minLeft = rect.left;
      if (rect.top < minTop) minTop = rect.top;
      if (rect.right > maxRight) maxRight = rect.right;
      if (rect.bottom > maxBottom) maxBottom = rect.bottom;

      nextCells.push({
        element,
        left: rect.left,
        top: rect.top,
        right: rect.right,
        bottom: rect.bottom,
        width: rect.width,
        height: rect.height,
        area: rect.width * rect.height,
        centerX: (rect.left + rect.right) / 2,
        centerY: (rect.top + rect.bottom) / 2
      });
    }

    activeCells = nextCells;
    cachedGridBounds = nextCells.length
      ? { left: minLeft, top: minTop, right: maxRight, bottom: maxBottom }
      : null;
    cachedMainGridCells = null;
    cachedMainGridBounds = null;
  }

  function getMainGridCells() {
    if (cachedMainGridCells) return cachedMainGridCells;
    if (!activeCells.length) return [];

    const heights = activeCells.map(cell => cell.height).sort((a, b) => a - b);
    const medianHeight = heights[Math.floor(heights.length / 2)] || 0;
    const minMainHeight = Math.max(48, medianHeight * 0.65);

    const sortedByTop = activeCells.slice().sort((a, b) => a.top - b.top);
    const firstTop = sortedByTop[0].top;
    const topRowTolerance = 14;
    const topRowCells = sortedByTop.filter(cell => Math.abs(cell.top - firstTop) <= topRowTolerance);
    const remainingCells = sortedByTop.filter(cell => Math.abs(cell.top - firstTop) > topRowTolerance);

    const topRowHasWideBar = topRowCells.some(cell => {
      const maxOtherWidth = remainingCells.reduce((max, c) => Math.max(max, c.width), 0);
      return maxOtherWidth > 0 && cell.width > maxOtherWidth * 1.45;
    });
    const topRowIsShorterStrip = remainingCells.length >= 4 &&
      topRowCells.every(cell => cell.height < medianHeight * 0.78);

    let mainCandidates = (topRowHasWideBar || topRowIsShorterStrip) && remainingCells.length >= 4
      ? remainingCells
      : activeCells;

    const heightFiltered = mainCandidates.filter(cell => cell.height >= minMainHeight);
    if (heightFiltered.length >= 4) {
      mainCandidates = heightFiltered;
    }

    cachedMainGridCells = mainCandidates;
    return cachedMainGridCells;
  }

  function getMainGridBounds() {
    if (cachedMainGridBounds) return cachedMainGridBounds;
    cachedMainGridBounds = computeBoundsFromCells(getMainGridCells());
    return cachedMainGridBounds;
  }

  function getGridBounds() {
    if (cachedGridBounds) return cachedGridBounds;
    cachedGridBounds = computeBoundsFromCells(activeCells);
    return cachedGridBounds;
  }

  function scheduleSpatialMapUpdate() {
    if (spatialMapUpdateTimer !== null) return;
    spatialMapUpdateTimer = window.setTimeout(() => {
      spatialMapUpdateTimer = null;
      updateSpatialMap();
    }, 300);
  }

  function observeSpatialMapChanges() {
    const root = document.getElementById('touchElement') || document.body;
    spatialMapObserver = new MutationObserver(scheduleSpatialMapUpdate);
    spatialMapObserver.observe(root, {
      attributes: true,
      attributeFilter: ['class', 'data-empty'],
      childList: true,
      subtree: true
    });

    if (typeof ResizeObserver === 'function') {
      spatialMapResizeObserver = new ResizeObserver(scheduleSpatialMapUpdate);
      spatialMapResizeObserver.observe(root);
    }

    window.addEventListener('resize', scheduleSpatialMapUpdate, { passive: true });
    window.addEventListener('scroll', scheduleSpatialMapUpdate, { capture: true, passive: true });
  }

  function mapGazeWithoutHeadCorrection(x, y) {
    const totalOffsetX = (TUNING.offsetX || 0) + recenterOffset.x;
    const totalOffsetY = (TUNING.offsetY || 0) + recenterOffset.y;

    if (!gazeRange) return { x: x + totalOffsetX, y: y + totalOffsetY };

    const bounds = getGridBounds();
    if (!bounds) return { x: x + totalOffsetX, y: y + totalOffsetY };

    const sourceWidth = gazeRange.maxX - gazeRange.minX;
    const sourceHeight = gazeRange.maxY - gazeRange.minY;
    const gridWidth = bounds.right - bounds.left;
    const gridHeight = bounds.bottom - bounds.top;

    if (sourceWidth < 40 || sourceHeight < 40 || gridWidth <= 0 || gridHeight <= 0) {
      return { x: x + totalOffsetX, y: y + totalOffsetY };
    }

    const mappedX = bounds.left + ((x - gazeRange.minX) / sourceWidth) * gridWidth + totalOffsetX;
    const mappedY = bounds.top + ((y - gazeRange.minY) / sourceHeight) * gridHeight + totalOffsetY;

    return {
      x: Math.max(bounds.left, Math.min(bounds.right, mappedX)),
      y: Math.max(bounds.top, Math.min(bounds.bottom, mappedY))
    };
  }

  function applyComfortRange(x, y) {
    const mapped = mapGazeWithoutHeadCorrection(x, y);
    const headCorrection = computeHeadPoseCorrection();
    if (!gazeRange) {
      return { x: mapped.x + headCorrection.x, y: mapped.y + headCorrection.y };
    }
    const bounds = getGridBounds();
    if (!bounds) return { x: mapped.x + headCorrection.x, y: mapped.y + headCorrection.y };
    return {
      x: Math.max(bounds.left, Math.min(bounds.right, mapped.x + headCorrection.x)),
      y: Math.max(bounds.top, Math.min(bounds.bottom, mapped.y + headCorrection.y))
    };
  }

  function findCell(x, y, pool = activeCells) {
    if (typeof x !== 'number' || typeof y !== 'number') return null;

    const matches = pool
      .filter(cell =>
        cell.element.isConnected &&
        x >= cell.left &&
        x <= cell.right &&
        y >= cell.top &&
        y <= cell.bottom
      )
      .sort((a, b) => a.area - b.area);

    if (matches[0]) return matches[0];

    const elementUnderGaze = document.elementFromPoint(x, y);
    const targetEl = elementUnderGaze
      ? elementUnderGaze.closest('.element-container, .gaze-target, button, [role="button"], .q-btn')
      : null;
    if (targetEl) {
      return pool.find(cell => cell.element === targetEl) || null;
    }

    return null;
  }

  function findNeighbor(element, direction, pool = activeCells) {
    const current = pool.find(cell => cell.element === element);
    if (!current) return null;

    const horizontal = direction === 'left' || direction === 'right';
    const sign = direction === 'left' || direction === 'up' ? -1 : 1;
    const currentSpan = horizontal
      ? Math.max(40, current.bottom - current.top)
      : Math.max(40, current.right - current.left);

    let best = null;
    let bestScore = Infinity;

    for (const cell of pool) {
      if (cell.element === element) continue;
      const primary = horizontal
        ? (cell.centerX - current.centerX) * sign
        : (cell.centerY - current.centerY) * sign;
      if (primary <= 4) continue;

      const perpendicular = horizontal
        ? Math.abs(cell.centerY - current.centerY)
        : Math.abs(cell.centerX - current.centerX);
      const alignmentPenalty = perpendicular > currentSpan * 0.85 ? perpendicular * 8 : perpendicular * 3.5;
      const score = alignmentPenalty + primary * 0.2;

      if (score < bestScore) {
        best = cell;
        bestScore = score;
      }
    }

    return best ? best.element : null;
  }

  function setGazeDots(rawX, rawY, mappedX, mappedY, dimmed = false) {
    const rawDot = document.getElementById('gaze-raw-dot');
    const mappedDot = document.getElementById('gaze-cursor-sim');
    const opacity = dimmed ? '0.35' : '1';

    if (rawDot) {
      rawDot.style.transform = `translate3d(${rawX}px, ${rawY}px, 0) translate(-50%, -50%)`;
      rawDot.style.display = 'block';
      rawDot.style.opacity = opacity;
    }

    if (mappedDot) {
      mappedDot.style.transform = `translate3d(${mappedX}px, ${mappedY}px, 0) translate(-50%, -50%)`;
      mappedDot.style.display = 'block';
      mappedDot.style.opacity = opacity;
    }
  }

  function clearHighlight(element) {
    if (element && element.classList) {
      element.classList.remove('gaze-active-target');
    }
  }

  function highlight(element) {
    if (element && element.isConnected) {
      element.classList.add('gaze-active-target');
    }
  }

  function getCellGroupForCell(cell, bounds) {
    if (!cell || !bounds) return null;
    const middleX = (bounds.left + bounds.right) / 2;
    const middleY = (bounds.top + bounds.bottom) / 2;
    return `${cell.centerY < middleY ? 'top' : 'bottom'}-${cell.centerX < middleX ? 'left' : 'right'}`;
  }

  function getCellGroup(element, bounds = getMainGridBounds()) {
    return getCellGroupForCell(getMainGridCells().find(item => item.element === element), bounds);
  }

  function getGroupAtPoint(x, y, bounds = getMainGridBounds(), preferredGroup = null) {
    const mainCells = getMainGridCells();
    if (!bounds || !mainCells.length || x < bounds.left || x > bounds.right || y < bounds.top || y > bounds.bottom) {
      return null;
    }

    const middleX = (bounds.left + bounds.right) / 2;
    const middleY = (bounds.top + bounds.bottom) / 2;
    let horizontal = x < middleX ? 'left' : 'right';
    let vertical = y < middleY ? 'top' : 'bottom';

    if (preferredGroup) {
      const [preferredVertical, preferredHorizontal] = preferredGroup.split('-');
      const horizontalBuffer = Math.max(20, Math.min(50, (bounds.right - bounds.left) * 0.06));
      const verticalBuffer = Math.max(20, Math.min(50, (bounds.bottom - bounds.top) * 0.06));
      if (horizontal !== preferredHorizontal && Math.abs(x - middleX) < horizontalBuffer) horizontal = preferredHorizontal;
      if (vertical !== preferredVertical && Math.abs(y - middleY) < verticalBuffer) vertical = preferredVertical;
    }

    const pointGroup = `${vertical}-${horizontal}`;
    if (mainCells.some(cell => getCellGroupForCell(cell, bounds) === pointGroup)) return pointGroup;

    const groupCenters = new Map();
    mainCells.forEach(cell => {
      const groupKey = getCellGroupForCell(cell, bounds);
      const center = groupCenters.get(groupKey) || { x: 0, y: 0, count: 0 };
      center.x += cell.centerX;
      center.y += cell.centerY;
      center.count++;
      groupCenters.set(groupKey, center);
    });

    let nearestGroup = null;
    let nearestDistance = Infinity;
    groupCenters.forEach((center, groupKey) => {
      const distance = Math.hypot(x - center.x / center.count, y - center.y / center.count);
      if (distance < nearestDistance) {
        nearestDistance = distance;
        nearestGroup = groupKey;
      }
    });
    return nearestGroup;
  }

  function setGroupHighlight(groupKey, className, enabled) {
    if (!groupKey) return;
    const bounds = getMainGridBounds();
    getMainGridCells().forEach(cell => {
      if (getCellGroupForCell(cell, bounds) === groupKey) {
        cell.element.classList.toggle(className, enabled);
      }
    });
  }

  function getFirstCellInGroup(groupKey, bounds = getMainGridBounds()) {
    const mainCells = getMainGridCells().filter(cell => getCellGroupForCell(cell, bounds) === groupKey);
    if (!mainCells.length) return null;
    mainCells.sort((a, b) => (a.top - b.top) || (a.left - b.left));
    return mainCells[0].element;
  }

  function setGroupedStatus(text) {
    const status = document.getElementById('gaze-group-status');
    if (!status) return;
    const display = (interactionMode === 'grouped' || interactionMode === 'pattern') ? 'block' : 'none';
    if (status.textContent !== text) status.textContent = text;
    if (status.style.display !== display) status.style.display = display;
  }

  function cancelPendingGroup(state) {
    if (!state.pendingGroupKey) return;
    setGroupHighlight(state.pendingGroupKey, 'gaze-group-pending', false);
    state.pendingGroupKey = null;
    state.pendingGroupAt = 0;
    state.pendingGroupLastSeen = 0;
    state.pendingGroupElapsed = 0;
    state.groupSamples = 0;
  }

  function pauseGroupedTargetDwell(state, now) {
    if (state.activeTarget && state.dwellStartedAt && state.groupOutSince === null) {
      state.groupOutSince = now;
    }
  }

  function resumeGroupedTargetDwell(state, now) {
    if (state.groupOutSince === null) return;
    if (state.activeTarget && state.dwellStartedAt) {
      state.dwellStartedAt += now - state.groupOutSince;
    }
    state.groupOutSince = null;
  }

  function clearGroupedState(state) {
    document.querySelectorAll('.gaze-group-active, .gaze-group-pending').forEach(element => {
      element.classList.remove('gaze-group-active', 'gaze-group-pending');
    });
    if (!state) return;
    clearHighlight(state.activeTarget);
    clearHighlight(state.pendingTarget);
    state.groupKey = null;
    state.pendingGroupKey = null;
    state.pendingGroupAt = 0;
    state.pendingGroupLastSeen = 0;
    state.pendingGroupElapsed = 0;
    state.groupSamples = 0;
    state.groupOutSince = null;
    state.activeTarget = null;
    state.pendingTarget = null;
    state.pendingAt = 0;
    state.dwellStartedAt = 0;
    state.samples = 0;
    state.selectedTarget = null;
    state.missingSince = 0;
  }

  function triggerSelection(element) {
    if (!element || !element.isConnected) return false;
    const target = element.matches('button, [role="button"], .q-btn, a')
      ? element
      : element.querySelector('button:not(:disabled), [role="button"]:not([aria-disabled="true"]), .q-btn, a') || element;

    if (target.matches(':disabled, [aria-disabled="true"]') || target.closest('[inert]')) return false;
    const rect = target.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;

    if (typeof target.focus === 'function') target.focus();
    if (typeof target.click === 'function') {
      target.click();
      return true;
    }
    return false;
  }

  function median(values) {
    const sorted = values.slice().sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  }

  function createCenterRecenterOverlay() {
    document.getElementById('gaze-recenter-overlay')?.remove();

    const overlay = document.createElement('div');
    overlay.id = 'gaze-recenter-overlay';
    overlay.style.cssText = [
      'position:fixed;inset:0;z-index:1000001;',
      'display:flex;flex-direction:column;align-items:center;justify-content:center;',
      'background:rgba(0,0,0,.75);color:white;font:16px sans-serif;text-align:center'
    ].join(';');
    overlay.innerHTML = `
      <p style="max-width:520px;margin:0 16px 24px;line-height:1.5">
        Look at the center dot and hold your gaze steady to recenter.
      </p>
      <div aria-hidden="true" style="position:fixed;left:50%;top:50%;width:28px;height:28px;
        transform:translate(-50%,-50%);border:3px solid white;border-radius:50%;
        background:#00ffcc;box-shadow:0 0 24px #00ffcc"></div>
      <p id="gaze-recenter-status" style="margin-top:42px;color:#00ffcc;font-weight:bold">
        Collecting steady gaze readings…
      </p>
      <button type="button" style="margin-top:12px;padding:8px 16px;cursor:pointer">Cancel</button>
    `;
    document.body.appendChild(overlay);
    recentGaze = [];

    const status = overlay.querySelector('#gaze-recenter-status');
    overlay.querySelector('button').addEventListener('click', () => overlay.remove());

    function checkStability() {
      if (!overlay.isConnected) return;
      const samples = recentGaze.filter(sample => sample.time >= performance.now() - 2000);
      if (samples.length < 8) {
        status.textContent = `Collecting steady gaze readings… ${samples.length}/8`;
        window.setTimeout(checkStability, 200);
        return;
      }

      const cx = median(samples.map(s => s.x));
      const cy = median(samples.map(s => s.y));
      const deviations = samples.map(s => Math.hypot(s.x - cx, s.y - cy));
      const typicalDev = median(deviations);
      const inliers = samples.filter((_, i) => deviations[i] <= Math.max(35, typicalDev * 2.5));

      if (typicalDev > 80 || inliers.length < Math.max(5, Math.ceil(samples.length * 0.6))) {
        status.textContent = 'Readings are still moving. Keep looking at the center dot.';
        window.setTimeout(checkStability, 200);
        return;
      }

      const newCenterX = median(inliers.map(s => s.x));
      const newCenterY = median(inliers.map(s => s.y));

      if (gazeRange) {
        const w = gazeRange.maxX - gazeRange.minX;
        const h = gazeRange.maxY - gazeRange.minY;
        gazeRange = {
          minX: newCenterX - w / 2,
          maxX: newCenterX + w / 2,
          minY: newCenterY - h / 2,
          maxY: newCenterY + h / 2,
          centerX: newCenterX,
          centerY: newCenterY
        };
        saveRange();
        recenterOffset = { x: 0, y: 0 };
      } else {
        const bounds = getGridBounds();
        const targetX = bounds ? (bounds.left + bounds.right) / 2 : window.innerWidth / 2;
        const targetY = bounds ? (bounds.top + bounds.bottom) / 2 : window.innerHeight / 2;
        recenterOffset = { x: targetX - newCenterX, y: targetY - newCenterY };
      }

      resetHeadPoseBaseline();
      gazeX = null;
      gazeY = null;
      status.textContent = 'Recentered. Continue using gaze.';
      window.setTimeout(() => overlay.remove(), 700);
    }

    window.setTimeout(checkStability, 200);
  }

  function createComfortRangeOverlay(onComplete) {
    document.getElementById('gaze-range-overlay')?.remove();

    const overlay = document.createElement('div');
    overlay.id = 'gaze-range-overlay';
    overlay.style.cssText = [
      'position:fixed;inset:0;z-index:999999;',
      'display:flex;flex-direction:column;align-items:center;justify-content:center;',
      'background:rgba(10,10,10,.95);color:white;font:16px sans-serif;text-align:center'
    ].join(';');
    overlay.innerHTML = `
      <p style="max-width:560px;margin:0 16px 20px;color:#ccc;line-height:1.5">
        Look toward each comfortable corner limit, hold steady for 2 seconds, then click the target.
      </p>
      <button id="gaze-range-target" type="button" style="
        position:fixed;width:44px;height:44px;border:3px solid white;
        border-radius:50%;background:#ff0055;box-shadow:0 0 24px #ff0055;
        transform:translate(-50%,-50%);cursor:pointer"></button>
      <p id="gaze-range-status" style="color:white;margin-top:48px;"></p>
    `;
    document.body.appendChild(overlay);

    const target = overlay.querySelector('#gaze-range-target');
    const status = overlay.querySelector('#gaze-range-status');
    const points = [
      { label: 'Top-left comfortable limit', x: 0.12, y: 0.18 },
      { label: 'Top-right comfortable limit', x: 0.88, y: 0.18 },
      { label: 'Bottom-right comfortable limit', x: 0.88, y: 0.82 },
      { label: 'Bottom-left comfortable limit', x: 0.12, y: 0.82 }
    ];
    const readings = [];
    let pointIndex = 0;

    function showPoint() {
      if (pointIndex >= points.length) {
        const minX = Math.min(readings[0].x, readings[3].x);
        const maxX = Math.max(readings[1].x, readings[2].x);
        const minY = Math.min(readings[0].y, readings[1].y);
        const maxY = Math.max(readings[2].y, readings[3].y);

        gazeRange = {
          minX,
          maxX,
          minY,
          maxY,
          centerX: (minX + maxX) / 2,
          centerY: (minY + maxY) / 2
        };
        recenterOffset = { x: 0, y: 0 };
        saveRange();
        overlay.remove();
        if (typeof onComplete === 'function') onComplete();
        return;
      }

      const pt = points[pointIndex];
      target.style.left = `${window.innerWidth * pt.x}px`;
      target.style.top = `${window.innerHeight * pt.y}px`;
      status.textContent = `${pt.label} (${pointIndex + 1}/4) — hold steady 2s, then click.`;
      recentGaze = [];
    }

    target.addEventListener('click', () => {
      const samples = recentGaze.filter(s => s.time >= performance.now() - 2000);
      if (samples.length < 6) {
        status.textContent = `Only ${samples.length} samples collected. Hold gaze 2s and click again.`;
        return;
      }
      readings.push({
        x: median(samples.map(s => s.x)),
        y: median(samples.map(s => s.y))
      });
      pointIndex++;
      showPoint();
    });

    showPoint();
  }

  function updateJoystickHud(dx, dy, thresholdNorm, activeDir, nudgeReady, dwellProgress, visible) {
    if (!joystickHudRefs) {
      const hud = document.createElement('div');
      hud.id = 'gaze-joystick-hud';
      hud.setAttribute('aria-hidden', 'true');
      hud.style.cssText = [
        'position:fixed;left:0;top:0;z-index:999995;width:156px;height:156px;',
        'border-radius:50%;background:rgba(15,20,20,0.48);border:2px solid rgba(0,201,167,0.7);',
        'pointer-events:none;display:none'
      ].join(';');
      hud.innerHTML = `
        <div id="joy-arrow-up" style="position:absolute;top:6px;left:50%;transform:translateX(-50%);font-size:16px;color:#00ffcc;opacity:0.25;">▲</div>
        <div id="joy-arrow-down" style="position:absolute;bottom:6px;left:50%;transform:translateX(-50%);font-size:16px;color:#00ffcc;opacity:0.25;">▼</div>
        <div id="joy-arrow-left" style="position:absolute;left:8px;top:50%;transform:translateY(-50%);font-size:16px;color:#00ffcc;opacity:0.25;">◀</div>
        <div id="joy-arrow-right" style="position:absolute;right:8px;top:50%;transform:translateY(-50%);font-size:16px;color:#00ffcc;opacity:0.25;">▶</div>
        <div id="joy-step-ring" style="position:absolute;left:50%;top:50%;width:92px;height:92px;transform:translate(-50%,-50%);border:1.5px dashed rgba(0,255,204,0.45);border-radius:50%;"></div>
        <div id="joy-deadzone" style="position:absolute;left:50%;top:50%;width:38px;height:38px;transform:translate(-50%,-50%);border:1.5px solid rgba(255,255,255,0.55);border-radius:50%;"></div>
        <div id="joy-head-dot" style="position:absolute;left:50%;top:50%;width:18px;height:18px;transform:translate3d(-50%,-50%,0);border-radius:50%;background:#00ffcc;border:2px solid #fff;"></div>
      `;
      document.body.appendChild(hud);
      joystickHudRefs = {
        hud,
        dot: hud.querySelector('#joy-head-dot'),
        stepRing: hud.querySelector('#joy-step-ring'),
        deadzoneRing: hud.querySelector('#joy-deadzone'),
        arrows: {
          up: hud.querySelector('#joy-arrow-up'),
          down: hud.querySelector('#joy-arrow-down'),
          left: hud.querySelector('#joy-arrow-left'),
          right: hud.querySelector('#joy-arrow-right')
        },
        lastCenterX: null,
        lastCenterY: null,
        lastX: null,
        lastY: null,
        lastDir: null
      };
    }

    const { hud, dot, stepRing, deadzoneRing, arrows } = joystickHudRefs;
    if (!visible) {
      if (hud.style.display !== 'none') hud.style.display = 'none';
      return;
    }

    const bounds = getMainGridBounds() || getGridBounds();
    const centerX = bounds ? (bounds.left + bounds.right) / 2 : window.innerWidth / 2;
    const centerY = bounds ? (bounds.top + bounds.bottom) / 2 : window.innerHeight / 2;
    if (joystickHudRefs.lastCenterX !== centerX || joystickHudRefs.lastCenterY !== centerY) {
      hud.style.transform = `translate3d(${centerX}px, ${centerY}px, 0) translate(-50%, -50%)`;
      joystickHudRefs.lastCenterX = centerX;
      joystickHudRefs.lastCenterY = centerY;
    }
    if (hud.style.display !== 'block') hud.style.display = 'block';

    const stepRadiusPx = 46;
    const scale = stepRadiusPx / Math.max(0.02, thresholdNorm);
    const pxX = Math.max(-64, Math.min(64, dx * scale));
    const pxY = Math.max(-64, Math.min(64, dy * scale));

    if (joystickHudRefs.lastX !== pxX || joystickHudRefs.lastY !== pxY) {
      dot.style.transform = `translate3d(calc(-50% + ${pxX}px), calc(-50% + ${pxY}px), 0)`;
      joystickHudRefs.lastX = pxX;
      joystickHudRefs.lastY = pxY;
    }

    stepRing.style.borderColor = nudgeReady ? 'rgba(0, 255, 204, 0.55)' : 'rgba(255, 200, 87, 0.45)';
    deadzoneRing.style.borderColor = dwellProgress > 0 ? '#00ffcc' : 'rgba(255, 255, 255, 0.55)';
    if (joystickHudRefs.lastDir !== activeDir) {
      ['up', 'down', 'left', 'right'].forEach(dir => {
        arrows[dir].style.opacity = activeDir === dir ? '1' : '0.22';
      });
      joystickHudRefs.lastDir = activeDir;
    }
  }

  function getDirectHeadNudge(now) {
    const pose = getCurrentHeadPose();
    if (!pose) return null;
    if (!baselineHeadPose) baselineHeadPose = pose;

    const rawDx = -((pose.centerX - baselineHeadPose.centerX) / pose.width);
    const rawDy = (pose.centerY - baselineHeadPose.centerY) / pose.width;

    const alpha = Math.max(0.25, Math.min(0.75, TUNING.smoothing * 0.7));
    smoothJoyDx += (rawDx - smoothJoyDx) * alpha;
    smoothJoyDy += (rawDy - smoothJoyDy) * alpha;

    const stepThreshold = Math.max(0.035, TUNING.joystickThreshold * 0.18);
    const neutralZone = stepThreshold * 0.42;
    const absX = Math.abs(smoothJoyDx);
    const absY = Math.abs(smoothJoyDy);
    const radialMag = Math.hypot(smoothJoyDx, smoothJoyDy);

    if (!directNudgeArmed) {
      if (radialMag > directPeakNudgeMag) directPeakNudgeMag = radialMag;
      if (radialMag <= Math.max(neutralZone, directPeakNudgeMag * 0.6)) {
        directNudgeArmed = true;
        directPeakNudgeMag = 0;
      }
    }

    if (directNudgeArmed && (now - directLastNudgeAt >= 300) && (absX > stepThreshold || absY > stepThreshold)) {
      directNudgeArmed = false;
      directPeakNudgeMag = radialMag;
      directLastNudgeAt = now;
      return absX > absY ? (smoothJoyDx > 0 ? 'right' : 'left') : (smoothJoyDy > 0 ? 'down' : 'up');
    }

    return null;
  }

  function processDirectGaze(state, now, optionsObj = {}) {
    const cellPool = optionsObj.cellPool || activeCells;
    const disableNudge = Boolean(optionsObj.disableNudge);

    if (!disableNudge) {
      const nudgeDir = getDirectHeadNudge(now);
      if (nudgeDir && state.activeTarget && state.activeTarget.isConnected) {
        const neighbor = findNeighbor(state.activeTarget, nudgeDir, cellPool);
        if (neighbor) {
          clearHighlight(state.activeTarget);
          clearHighlight(state.pendingTarget);
          state.activeTarget = neighbor;
          state.pendingTarget = null;
          state.pendingAt = 0;
          state.selectedTarget = null;
          state.dwellStartedAt = now;
          state.samples = 1;
          directSettledAt = now;
          directNudgeTarget = neighbor;
          directNudgeLockedUntil = now + 1500;
          highlight(neighbor);
          return;
        }
      }
    }

    let gazeSpeedPxPerMs = 0;
    if (typeof gazeX === 'number' && typeof gazeY === 'number' && lastDirectGazeX !== null && lastDirectGazeY !== null && now > lastDirectGazeAt) {
      gazeSpeedPxPerMs = Math.hypot(gazeX - lastDirectGazeX, gazeY - lastDirectGazeY) / (now - lastDirectGazeAt);
    }
    lastDirectGazeX = gazeX;
    lastDirectGazeY = gazeY;
    lastDirectGazeAt = now;

    const isSweepingFast = gazeSpeedPxPerMs > 1.05;
    const gazeCell = findCell(gazeX, gazeY, cellPool);
    const gazeCandidate = gazeCell ? gazeCell.element : null;

    if (directNudgeTarget && directNudgeTarget.isConnected && now < directNudgeLockedUntil) {
      if (!gazeCandidate || gazeCandidate === directNudgeTarget) {
        highlight(directNudgeTarget);
        state.activeTarget = directNudgeTarget;
        if (!state.dwellStartedAt) state.dwellStartedAt = now;
        state.samples++;
        if (state.selectedTarget !== directNudgeTarget && now - state.dwellStartedAt >= TUNING.dwellMs && state.samples >= Math.max(4, TUNING.minStableSamples)) {
          if (activateGazeTarget(directNudgeTarget, state, now)) {
            state.dwellStartedAt = now;
            directNudgeLockedUntil = 0;
          }
        }
        return;
      }
      directNudgeTarget = null;
      directNudgeLockedUntil = 0;
    }

    if (!gazeCandidate) {
      clearHighlight(state.pendingTarget);
      clearHighlight(state.activeTarget);
      state.pendingTarget = null;
      state.pendingAt = 0;
      directSettledAt = 0;
      if (state.activeTarget && !state.missingSince) state.missingSince = now;
      if (state.activeTarget && state.missingSince && now - state.missingSince >= 350) {
        clearHighlight(state.activeTarget);
        state.activeTarget = null;
        state.selectedTarget = null;
        state.dwellStartedAt = 0;
        state.samples = 0;
        state.missingSince = 0;
      }
      return;
    }

    state.missingSince = 0;
    const effectiveSwitchDelayMs = Math.max(120, TUNING.switchHysteresisMs);

    if (gazeCandidate !== state.activeTarget) {
      if (state.pendingTarget !== gazeCandidate) {
        clearHighlight(state.pendingTarget);
        clearHighlight(state.activeTarget);
        state.pendingTarget = gazeCandidate;
        state.pendingAt = now;
        directSettledAt = 0;
        highlight(gazeCandidate);
        return;
      }
      if (isSweepingFast) {
        state.pendingAt = now;
        return;
      }
      if (now - state.pendingAt < effectiveSwitchDelayMs) return;

      clearHighlight(state.activeTarget);
      state.activeTarget = gazeCandidate;
      state.selectedTarget = null;
      state.dwellStartedAt = 0;
      state.samples = 1;
      state.pendingTarget = null;
      state.pendingAt = 0;
      directSettledAt = now;
      highlight(gazeCandidate);
      return;
    }

    if (state.pendingTarget) {
      clearHighlight(state.pendingTarget);
      state.pendingTarget = null;
      state.pendingAt = 0;
    }
    highlight(gazeCandidate);

    if (!directSettledAt) directSettledAt = now;
    if (now - directSettledAt < 140) return;
    if (!state.dwellStartedAt) state.dwellStartedAt = now;
    if (isSweepingFast) {
      state.dwellStartedAt += TUNING.processingIntervalMs || 50;
      return;
    }

    state.samples++;
    if (state.selectedTarget !== gazeCandidate && now - state.dwellStartedAt >= TUNING.dwellMs && state.samples >= Math.max(4, TUNING.minStableSamples)) {
      if (activateGazeTarget(gazeCandidate, state, now)) {
        state.dwellStartedAt = now;
      }
    }
  }

  function processJoystickGaze(state, now) {
    const pose = getCurrentHeadPose();
    if (!pose) {
      updateJoystickHud(0, 0, 0.05, null, true, 0, false);
      return;
    }
    if (!baselineHeadPose) baselineHeadPose = pose;

    if (!state.activeTarget || !state.activeTarget.isConnected) {
      const startingCell = findCell(gazeX, gazeY) || activeCells[0];
      if (!startingCell) return;
      state.activeTarget = startingCell.element;
      state.dwellStartedAt = 0;
      nudgeArmed = true;
      highlight(state.activeTarget);
    }

    const rawDx = -((pose.centerX - baselineHeadPose.centerX) / pose.width);
    const rawDy = (pose.centerY - baselineHeadPose.centerY) / pose.width;
    const alpha = Math.max(0.25, Math.min(0.75, TUNING.smoothing * 0.7));
    smoothJoyDx += (rawDx - smoothJoyDx) * alpha;
    smoothJoyDy += (rawDy - smoothJoyDy) * alpha;

    const stepThreshold = Math.max(0.035, TUNING.joystickThreshold * 0.18);
    const neutralZone = stepThreshold * 0.42;
    const absX = Math.abs(smoothJoyDx);
    const absY = Math.abs(smoothJoyDy);
    const radialMag = Math.hypot(smoothJoyDx, smoothJoyDy);

    let activeDir = null;
    if (absX > stepThreshold || absY > stepThreshold) {
      activeDir = absX > absY ? (smoothJoyDx > 0 ? 'right' : 'left') : (smoothJoyDy > 0 ? 'down' : 'up');
    }

    if (!nudgeArmed) {
      if (radialMag > peakNudgeMag) peakNudgeMag = radialMag;
      if (radialMag <= Math.max(neutralZone, peakNudgeMag * 0.6)) {
        nudgeArmed = true;
        peakNudgeMag = 0;
      }
    }

    if (radialMag > neutralZone) {
      neutralSettledAt = 0;
      state.dwellStartedAt = 0;
      if (activeDir && nudgeArmed && (now - lastSteppedAt >= 260)) {
        const neighbor = findNeighbor(state.activeTarget, activeDir);
        if (neighbor) {
          clearHighlight(state.activeTarget);
          state.activeTarget = neighbor;
          state.selectedTarget = null;
          highlight(state.activeTarget);
        }
        nudgeArmed = false;
        peakNudgeMag = radialMag;
        lastSteppedAt = now;
      }
      updateJoystickHud(smoothJoyDx, smoothJoyDy, stepThreshold, activeDir, nudgeArmed, 0, true);
      return;
    }

    if (now - lastSteppedAt < 750) {
      state.dwellStartedAt = 0;
      updateJoystickHud(smoothJoyDx, smoothJoyDy, stepThreshold, null, nudgeArmed, 0, true);
      return;
    }

    if (!neutralSettledAt) {
      neutralSettledAt = now;
      state.dwellStartedAt = now;
    }

    const dwellElapsed = Math.max(0, now - state.dwellStartedAt);
    const dwellProgress = Math.min(1, dwellElapsed / Math.max(200, TUNING.dwellMs));
    updateJoystickHud(smoothJoyDx, smoothJoyDy, stepThreshold, null, nudgeArmed, dwellProgress, true);

    if (now >= joystickSelectCooldownUntil && state.activeTarget && dwellElapsed >= TUNING.dwellMs) {
      if (activateGazeTarget(state.activeTarget, state, now)) {
        joystickSelectCooldownUntil = now + Math.max(JOYSTICK_REPEAT_DELAY_MS, TUNING.repeatDelayMs);
      }
      state.dwellStartedAt = now;
    }
  }

  function activateQuadrant(nextGroup, state, now, autoSelectFirstButton = false) {
    if (!nextGroup) return;
    if (state.groupKey) setGroupHighlight(state.groupKey, 'gaze-group-active', false);
    if (state.pendingGroupKey) setGroupHighlight(state.pendingGroupKey, 'gaze-group-pending', false);

    state.groupKey = nextGroup;
    state.pendingGroupKey = null;
    state.pendingGroupAt = 0;
    state.pendingGroupLastSeen = 0;
    state.pendingGroupElapsed = 0;
    state.groupSamples = 0;
    state.groupOutSince = null;

    clearHighlight(state.activeTarget);
    clearHighlight(state.pendingTarget);
    state.activeTarget = null;
    state.pendingTarget = null;
    state.dwellStartedAt = 0;
    state.samples = 0;
    state.selectedTarget = null;

    setGroupHighlight(nextGroup, 'gaze-group-active', true);

    if (autoSelectFirstButton) {
      const firstBtn = getFirstCellInGroup(nextGroup);
      if (firstBtn) {
        state.activeTarget = firstBtn;
        state.dwellStartedAt = now;
        state.samples = 1;
        directSettledAt = now;
        directNudgeTarget = firstBtn;
        directNudgeLockedUntil = now + 1500;
        highlight(firstBtn);
      }
    }
    setGroupedStatus(`Active group: ${nextGroup.replace('-', ' ')}. Hold dwell or nudge to select.`);
  }

  function processGroupedGaze(state, now) {
    const groupSwitchGraceMs = 1000;
    const groupSwitchDwellMs = Math.max(TUNING.dwellMs * 1.8, 1500);
    const mainCells = getMainGridCells();
    const bounds = getMainGridBounds();

    if (mainCells.length <= 4) {
      if (state.groupKey || state.pendingGroupKey) clearGroupedState(state);
      processDirectGaze(state, now, { cellPool: mainCells.length ? mainCells : activeCells });
      return;
    }

    const nudgeDir = getDirectHeadNudge(now);
    if (nudgeDir) {
      if (state.groupKey) {
        const currentInGroup = state.activeTarget && state.activeTarget.isConnected && getCellGroup(state.activeTarget, bounds) === state.groupKey
          ? state.activeTarget
          : null;
        if (currentInGroup) {
          const neighbor = findNeighbor(currentInGroup, nudgeDir, mainCells);
          if (neighbor && getCellGroup(neighbor, bounds) === state.groupKey) {
            clearHighlight(state.activeTarget);
            state.activeTarget = neighbor;
            state.selectedTarget = null;
            state.dwellStartedAt = now;
            directNudgeTarget = neighbor;
            directNudgeLockedUntil = now + 1500;
            highlight(neighbor);
            return;
          }
        }
        const nextQuadrant = QUADRANT_NEIGHBORS[state.groupKey]?.[nudgeDir];
        if (nextQuadrant) {
          activateQuadrant(nextQuadrant, state, now, true);
          return;
        }
      } else {
        const baseQ = state.pendingGroupKey || getGroupAtPoint(gazeX, gazeY, bounds) || 'top-left';
        const targetQ = QUADRANT_NEIGHBORS[baseQ]?.[nudgeDir] || baseQ;
        activateQuadrant(targetQ, state, now, true);
        return;
      }
    }

    const candidateGroup = getGroupAtPoint(gazeX, gazeY, bounds, state.groupKey);
    if (!candidateGroup) {
      pauseGroupedTargetDwell(state, now);
      if (state.pendingGroupKey && now - state.pendingGroupLastSeen > groupSwitchGraceMs) {
        cancelPendingGroup(state);
      }
      return;
    }

    if (candidateGroup !== state.groupKey) {
      pauseGroupedTargetDwell(state, now);
      if (state.pendingGroupKey !== candidateGroup || (now - state.pendingGroupLastSeen > groupSwitchGraceMs)) {
        cancelPendingGroup(state);
        state.pendingGroupKey = candidateGroup;
        state.pendingGroupAt = now;
        state.pendingGroupLastSeen = now;
        state.pendingGroupElapsed = 0;
        state.groupSamples = 1;
        setGroupHighlight(candidateGroup, 'gaze-group-pending', true);
        setGroupedStatus(`Hold in ${candidateGroup.replace('-', ' ')} to activate group.`);
        return;
      }

      const gap = now - state.pendingGroupLastSeen;
      if (gap <= 250) state.pendingGroupElapsed += gap;
      state.pendingGroupLastSeen = now;
      state.groupSamples++;

      if (state.pendingGroupElapsed >= groupSwitchDwellMs && state.groupSamples >= TUNING.minStableSamples) {
        activateQuadrant(candidateGroup, state, now, false);
      }
      return;
    }

    resumeGroupedTargetDwell(state, now);
    if (state.pendingGroupKey) cancelPendingGroup(state);
    const groupCells = mainCells.filter(c => getCellGroupForCell(c, bounds) === state.groupKey);
    processDirectGaze(state, now, { cellPool: groupCells, disableNudge: true });
  }

  function getOrderedPatternCells() {
    const cells = getMainGridCells().slice();
    if (!cells.length) return [];
    cells.sort((a, b) => a.centerY - b.centerY);
    const rows = [];
    for (const cell of cells) {
      const lastRow = rows[rows.length - 1];
      if (!lastRow || Math.abs(cell.centerY - lastRow.avgY) > 28) {
        rows.push({ avgY: cell.centerY, items: [cell] });
      } else {
        lastRow.items.push(cell);
      }
    }
    const ordered = [];
    for (const row of rows) {
      row.items.sort((a, b) => a.centerX - b.centerX);
      ordered.push(...row.items);
    }
    return ordered;
  }

  function processPatternGaze(state, now) {
    const orderedCells = getOrderedPatternCells();
    if (!orderedCells.length) return;
    if (patternIndex >= orderedCells.length) patternIndex = 0;

    let currentCell = orderedCells[patternIndex];
    if (state.activeTarget && state.activeTarget.isConnected) {
      const idx = orderedCells.findIndex(c => c.element === state.activeTarget);
      if (idx !== -1) {
        patternIndex = idx;
        currentCell = orderedCells[patternIndex];
      }
    }

    state.activeTarget = currentCell.element;
    highlight(state.activeTarget);

    const bounds = getMainGridBounds();
    const insideGrid = bounds && typeof gazeX === 'number' && typeof gazeY === 'number' &&
      gazeX >= bounds.left && gazeX <= bounds.right && gazeY >= bounds.top && gazeY <= bounds.bottom;

    if (!insideGrid) {
      state.dwellStartedAt = 0;
      lastPatternStepAt = now;
      setGroupedStatus(`Pattern scan paused (gaze outside grid) — ${patternIndex + 1}/${orderedCells.length}.`);
      return;
    }

    const dist = Math.hypot(gazeX - currentCell.centerX, gazeY - currentCell.centerY);
    const activeRadius = Math.max(currentCell.width, currentCell.height) * 0.65;
    const approachRadius = activeRadius * 1.9;

    if (dist <= activeRadius) {
      if (!state.dwellStartedAt) {
        state.dwellStartedAt = now;
        state.samples = 1;
      } else {
        state.samples++;
      }
      const elapsed = now - state.dwellStartedAt;
      const pct = Math.min(100, Math.round((elapsed / Math.max(200, TUNING.dwellMs)) * 100));
      setGroupedStatus(`Pattern locked on ${patternIndex + 1}/${orderedCells.length} (${pct}%).`);

      if (state.selectedTarget !== state.activeTarget && elapsed >= TUNING.dwellMs && state.samples >= Math.max(3, TUNING.minStableSamples)) {
        if (activateGazeTarget(state.activeTarget, state, now)) {
          state.dwellStartedAt = now;
          patternHoldUntil = now + 900;
        }
      }
      return;
    }

    state.dwellStartedAt = 0;
    if (now < patternHoldUntil) return;

    const baseStepMs = Math.max(650, Math.min(2000, TUNING.dwellMs * 1.1));
    const effectiveStepMs = dist <= approachRadius ? baseStepMs * 1.8 : baseStepMs;
    if (!lastPatternStepAt) lastPatternStepAt = now;

    if (now - lastPatternStepAt >= effectiveStepMs) {
      clearHighlight(state.activeTarget);
      patternIndex = (patternIndex + 1) % orderedCells.length;
      state.activeTarget = orderedCells[patternIndex].element;
      state.selectedTarget = null;
      lastPatternStepAt = now;
      highlight(state.activeTarget);
    }

    setGroupedStatus(`Pattern ${dist <= approachRadius ? 'slowing near gaze' : 'scanning'}: ${patternIndex + 1}/${orderedCells.length}.`);
  }

  function addSettingsMenu(onCalibrateClick) {
    if (document.getElementById('gaze-settings-toggle')) return;

    const style = document.createElement('style');
    style.textContent = `
      #gaze-settings-toggle {
        position:fixed;top:12px;right:12px;z-index:99990;
        padding:9px 12px;border:1px solid #00c9a7;border-radius:6px;
        background:#172321;color:#fff;font:14px sans-serif;cursor:pointer
      }
      #gaze-settings-panel {
        position:fixed;top:58px;right:12px;z-index:99990;
        width:min(340px,calc(100vw - 24px));max-height:calc(100vh - 75px);
        overflow:auto;padding:14px;border:1px solid #00c9a7;border-radius:8px;
        background:rgba(15,20,20,.97);color:#fff;font:14px sans-serif;
        box-shadow:0 4px 18px rgba(0,0,0,.45)
      }
      #gaze-settings-panel[hidden]{display:none}
      .gaze-setting{margin:12px 0}
      .gaze-setting-heading{display:flex;justify-content:space-between;gap:12px;margin-bottom:5px}
      .gaze-setting input{width:100%;accent-color:#00ffcc}
      .gaze-setting input[type="checkbox"]{width:auto;margin-right:8px;vertical-align:middle}
      #gaze-settings-panel button,#gaze-settings-panel select {
        margin:4px;padding:7px 9px;border:1px solid #00c9a7;
        border-radius:5px;background:#172321;color:#fff;cursor:pointer
      }
    `;
    document.head.appendChild(style);

    const toggle = document.createElement('button');
    toggle.id = 'gaze-settings-toggle';
    toggle.type = 'button';
    toggle.textContent = 'Gaze settings';
    toggle.setAttribute('aria-expanded', 'false');

    const panel = document.createElement('section');
    panel.id = 'gaze-settings-panel';
    panel.hidden = true;
    settingsPanelEl = panel;

    const modeSelect = document.createElement('select');
    modeSelect.innerHTML = `
      <option value="direct">Direct gaze</option>
      <option value="joystick">Directional nudge</option>
      <option value="grouped">Coarse-to-fine (2×2 groups)</option>
      <option value="pattern">Pattern scan</option>
    `;
    modeSelect.value = interactionMode;
    modeSelect.addEventListener('change', () => {
      clearGroupedState(gazeState);
      interactionMode = modeSelect.value;
      localStorage.setItem(MODE_KEY, interactionMode);
      if (interactionMode !== 'joystick') {
        updateJoystickHud(0, 0, 0.05, null, true, 0, false);
      } else {
        resetHeadPoseBaseline();
      }
    });

    panel.append(document.createTextNode('Selection mode: '), modeSelect);

    const longBlinkLabel = document.createElement('label');
    longBlinkLabel.style.display = 'block';
    longBlinkLabel.style.margin = '10px 0';
    const longBlinkCb = document.createElement('input');
    longBlinkCb.type = 'checkbox';
    longBlinkCb.checked = Boolean(TUNING.longBlinkEnabled);
    longBlinkCb.addEventListener('change', () => {
      TUNING.longBlinkEnabled = longBlinkCb.checked;
      saveSettings();
    });
    longBlinkLabel.append(longBlinkCb, document.createTextNode('Long-blink click (0.5–1.1s pupil loss)'));
    panel.appendChild(longBlinkLabel);

    const sliders = [
      { key: 'dwellMs', label: 'Dwell time', min: 400, max: 2500, step: 100, fmt: v => `${(v / 1000).toFixed(1)}s` },
      { key: 'repeatDelayMs', label: 'Repeat delay', min: 300, max: 3500, step: 100, fmt: v => `${(v / 1000).toFixed(1)}s` },
      { key: 'directCursorSmoothing', label: 'Cursor smoothing', min: 0.1, max: 0.85, step: 0.05, fmt: v => Number(v).toFixed(2) },
      { key: 'switchHysteresisMs', label: 'Target switch delay', min: 50, max: 500, step: 25, fmt: v => `${v}ms` },
      { key: 'offsetX', label: 'Offset X', min: -150, max: 150, step: 1, fmt: v => `${v}px` },
      { key: 'offsetY', label: 'Offset Y', min: -150, max: 150, step: 1, fmt: v => `${v}px` }
    ];

    sliders.forEach(s => {
      const wrap = document.createElement('div');
      wrap.className = 'gaze-setting';
      const head = document.createElement('div');
      head.className = 'gaze-setting-heading';
      const out = document.createElement('output');
      out.textContent = s.fmt(TUNING[s.key]);
      const inp = document.createElement('input');
      inp.type = 'range';
      inp.min = String(s.min);
      inp.max = String(s.max);
      inp.step = String(s.step);
      inp.value = String(TUNING[s.key]);
      inp.addEventListener('input', () => {
        TUNING[s.key] = Number(inp.value);
        out.textContent = s.fmt(TUNING[s.key]);
        saveSettings();
      });
      head.append(document.createTextNode(s.label), out);
      wrap.append(head, inp);
      panel.appendChild(wrap);
    });

    if (typeof onCalibrateClick === 'function') {
      const calBtn = document.createElement('button');
      calBtn.type = 'button';
      calBtn.textContent = '9-Point Calibration';
      calBtn.addEventListener('click', () => {
        panel.hidden = true;
        onCalibrateClick(() => { panel.hidden = false; });
      });
      panel.appendChild(calBtn);
    }

    const rangeBtn = document.createElement('button');
    rangeBtn.type = 'button';
    rangeBtn.textContent = 'Comfort Range';
    rangeBtn.addEventListener('click', () => {
      panel.hidden = true;
      createComfortRangeOverlay(() => { panel.hidden = false; });
    });

    const clearRangeBtn = document.createElement('button');
    clearRangeBtn.type = 'button';
    clearRangeBtn.textContent = 'Clear Range';
    clearRangeBtn.addEventListener('click', () => {
      gazeRange = null;
      recenterOffset = { x: 0, y: 0 };
      saveRange();
    });

    panel.append(rangeBtn, clearRangeBtn);

    toggle.addEventListener('click', () => {
      panel.hidden = !panel.hidden;
      toggle.setAttribute('aria-expanded', String(!panel.hidden));
    });

    document.body.append(toggle, panel);
  }

  window.addEventListener('keydown', event => {
    const focused = document.activeElement;
    if (focused && focused.matches('input, textarea, select, [contenteditable="true"]')) return;
    if (document.querySelector('#eyetribe-cal-overlay, #gaze-range-overlay, #gaze-recenter-overlay')) return;

    if ((event.code === 'Space' || event.code === 'Enter') && !event.repeat) {
      const target = document.querySelector('.gaze-active-target') || gazeState?.activeTarget;
      if (!target) return;
      event.preventDefault();
      triggerSelection(target);
      clearHighlight(target);
    } else if (event.code === 'KeyC' && !event.repeat) {
      event.preventDefault();
      createCenterRecenterOverlay();
    }
  }, true);

  function start(onCalibrateClick = null) {
    loadSettings();
    loadRange();
    updateSpatialMap();
    observeSpatialMapChanges();
    addSettingsMenu(onCalibrateClick);
    window.setInterval(updateSpatialMap, TUNING.mapRefreshIntervalMs);

    if (!gazeState) {
      gazeState = {
        activeTarget: null,
        dwellStartedAt: 0,
        samples: 0,
        pendingTarget: null,
        pendingAt: 0,
        missingSince: 0,
        selectedTarget: null,
        groupKey: null,
        pendingGroupKey: null,
        pendingGroupAt: 0,
        pendingGroupLastSeen: 0,
        pendingGroupElapsed: 0,
        groupSamples: 0,
        groupOutSince: null
      };
    }

    tracker.setGazeListener((frame, now) => {
      if (!frame) return;
      latestFrame = frame;

      const eyeState = evaluateIrEyeState(frame, now);
      if (eyeState === 'blink' || eyeState === 'eye-loss') {
        isBlinkingOrLost = true;
        pauseDwellForBlinkOrLoss(gazeState, now);
        if (gazeX !== null && gazeY !== null) {
          setGazeDots(frame.x ?? gazeX, frame.y ?? gazeY, gazeX, gazeY, true);
        }
        return;
      }

      if (isBlinkingOrLost) {
        isBlinkingOrLost = false;
        resumeDwellAfterBlinkOrLoss(gazeState, now);
      }

      if (!Number.isFinite(frame.x) || !Number.isFinite(frame.y)) return;
      lastGazeAt = now;
      const rawX = frame.x;
      const rawY = frame.y;

      const rawAlpha = Math.max(0.15, Math.min(0.9, TUNING.smoothing));
      smoothedRawGazeX = smoothedRawGazeX === null ? rawX : smoothedRawGazeX + (rawX - smoothedRawGazeX) * rawAlpha;
      smoothedRawGazeY = smoothedRawGazeY === null ? rawY : smoothedRawGazeY + (rawY - smoothedRawGazeY) * rawAlpha;

      const mapped = applyComfortRange(rawX, rawY);
      const cursorAlpha = Math.max(0.1, Math.min(0.85, TUNING.directCursorSmoothing));
      gazeX = gazeX === null ? mapped.x : gazeX + (mapped.x - gazeX) * cursorAlpha;
      gazeY = gazeY === null ? mapped.y : gazeY + (mapped.y - gazeY) * cursorAlpha;

      recentGaze.push({ x: rawX, y: rawY, time: now });
      if (recentGaze.length > 60) recentGaze.shift();

      if (document.getElementById('eyetribe-cal-overlay') || document.getElementById('gaze-range-overlay') || document.getElementById('gaze-recenter-overlay')) {
        setGazeDots(rawX, rawY, gazeX, gazeY, false);
        return;
      }

      if (eyeState === 'long-blink-release' && TUNING.longBlinkEnabled && gazeState.activeTarget) {
        activateGazeTarget(gazeState.activeTarget, gazeState, now);
      }

      if (interactionMode === 'joystick') {
        processJoystickGaze(gazeState, now);
      } else if (interactionMode === 'grouped') {
        updateJoystickHud(0, 0, 0.05, null, true, 0, false);
        processGroupedGaze(gazeState, now);
      } else if (interactionMode === 'pattern') {
        updateJoystickHud(0, 0, 0.05, null, true, 0, false);
        processPatternGaze(gazeState, now);
      } else {
        updateJoystickHud(0, 0, 0.05, null, true, 0, false);
        setGroupedStatus('');
        processDirectGaze(gazeState, now);
      }

      setGazeDots(rawX, rawY, gazeX, gazeY, false);
    });
  }

  return {
    start,
    updateSpatialMap,
    resetHeadPoseBaseline,
    createCenterRecenterOverlay,
    createComfortRangeOverlay,
    TUNING
  };
}
