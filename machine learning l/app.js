// ============================================================
// Random Forest Classifier — Interactive Visualization Tool
// ============================================================
(function () {
  'use strict';
  // ==================== CANVAS / PLOT CONFIG ====================
  const canvas = document.getElementById('scatterPlot');
  const ctx = canvas.getContext('2d');
  const PLOT_PADDING = { top: 30, right: 30, bottom: 45, left: 55 };
  const COLORS = {
    class0: { point: '#e63946', boundary: 'rgba(230, 57, 70, 0.22)' },
    class1: { point: '#7b2d8e', boundary: 'rgba(123, 45, 142, 0.22)' },
    grid: '#d0d0d8',
    axis: '#555',
    bg: '#f0f0f5',
    text: '#444',
  };
  let dataset = [];
  let decisionBoundary = null; // 2D grid of predictions
  // Data range for the axes
  const AXIS = { xMin: -5, xMax: 8, yMin: -5, yMax: 9 };
  // ==================== DATA GENERATION ====================
  function gaussianRandom() {
    // Box-Muller transform
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }
  function generateDataset() {
    const points = [];
    const n = 200;
    // Class 0 — red cluster
    for (let i = 0; i < n; i++) {
      points.push({
        x: 1 + gaussianRandom() * 2.0,
        y: 1 + gaussianRandom() * 2.0,
        label: 0,
      });
    }
    // Class 1 — purple cluster
    for (let i = 0; i < n; i++) {
      points.push({
        x: 3 + gaussianRandom() * 2.0,
        y: 4 + gaussianRandom() * 2.0,
        label: 1,
      });
    }
    return points;
  }
  // ==================== DECISION TREE (CART) ====================
  function giniImpurity(labels) {
    if (labels.length === 0) return 0;
    const counts = {};
    for (const l of labels) counts[l] = (counts[l] || 0) + 1;
    let impurity = 1;
    for (const c in counts) {
      const p = counts[c] / labels.length;
      impurity -= p * p;
    }
    return impurity;
  }
  function bestSplit(data, featureIndices) {
    let bestGain = -Infinity;
    let bestFeature = null;
    let bestThreshold = null;
    const parentLabels = data.map(d => d.label);
    const parentGini = giniImpurity(parentLabels);
    for (const fi of featureIndices) {
      const values = data.map(d => (fi === 0 ? d.x : d.y));
      const sorted = [...new Set(values)].sort((a, b) => a - b);
      // Try midpoints between sorted unique values (sample for speed)
      const step = Math.max(1, Math.floor(sorted.length / 30));
      for (let i = 0; i < sorted.length - 1; i += step) {
        const threshold = (sorted[i] + sorted[i + 1]) / 2;
        const leftLabels = [];
        const rightLabels = [];
        for (const d of data) {
          const val = fi === 0 ? d.x : d.y;
          if (val <= threshold) leftLabels.push(d.label);
          else rightLabels.push(d.label);
        }
        if (leftLabels.length === 0 || rightLabels.length === 0) continue;
        const leftWeight = leftLabels.length / data.length;
        const rightWeight = rightLabels.length / data.length;
        const gain = parentGini - leftWeight * giniImpurity(leftLabels) - rightWeight * giniImpurity(rightLabels);
        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = fi;
          bestThreshold = threshold;
        }
      }
    }
    return { feature: bestFeature, threshold: bestThreshold, gain: bestGain };
  }
  function majorityClass(data) {
    const counts = {};
    for (const d of data) counts[d.label] = (counts[d.label] || 0) + 1;
    let maxCount = -1, maxClass = 0;
    for (const c in counts) {
      if (counts[c] > maxCount) { maxCount = counts[c]; maxClass = parseInt(c); }
    }
    return maxClass;
  }
  function buildTree(data, maxFeatures, depth = 0, maxDepth = 12) {
    // Stopping conditions
    const labels = data.map(d => d.label);
    const uniqueLabels = new Set(labels);
    if (uniqueLabels.size === 1 || data.length < 4 || depth >= maxDepth) {
      return { leaf: true, prediction: majorityClass(data) };
    }
    // Select random feature subset
    const allFeatures = [0, 1];
    let featureSubset;
    if (maxFeatures === 'sqrt' || maxFeatures === 'auto') {
      const k = Math.max(1, Math.round(Math.sqrt(allFeatures.length)));
      featureSubset = shuffleArray([...allFeatures]).slice(0, k);
    } else if (maxFeatures === 'log2') {
      const k = Math.max(1, Math.round(Math.log2(allFeatures.length)));
      featureSubset = shuffleArray([...allFeatures]).slice(0, k);
    } else {
      featureSubset = [...allFeatures];
    }
    const split = bestSplit(data, featureSubset);
    if (split.feature === null || split.gain <= 0) {
      return { leaf: true, prediction: majorityClass(data) };
    }
    const leftData = data.filter(d => (split.feature === 0 ? d.x : d.y) <= split.threshold);
    const rightData = data.filter(d => (split.feature === 0 ? d.x : d.y) > split.threshold);
    if (leftData.length === 0 || rightData.length === 0) {
      return { leaf: true, prediction: majorityClass(data) };
    }
    return {
      leaf: false,
      feature: split.feature,
      threshold: split.threshold,
      left: buildTree(leftData, maxFeatures, depth + 1, maxDepth),
      right: buildTree(rightData, maxFeatures, depth + 1, maxDepth),
    };
  }
  function predictTree(tree, point) {
    if (tree.leaf) return tree.prediction;
    const val = tree.feature === 0 ? point.x : point.y;
    if (val <= tree.threshold) return predictTree(tree.left, point);
    else return predictTree(tree.right, point);
  }
  // ==================== RANDOM FOREST ====================
  function shuffleArray(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }
  function bootstrapSample(data, maxSamples) {
    const n = Math.min(maxSamples, data.length);
    const sample = [];
    for (let i = 0; i < n; i++) {
      sample.push(data[Math.floor(Math.random() * data.length)]);
    }
    return sample;
  }
  function subsample(data, maxSamples) {
    const n = Math.min(maxSamples, data.length);
    const shuffled = shuffleArray([...data]);
    return shuffled.slice(0, n);
  }
  function trainRandomForest(data, nEstimators, maxFeatures, bootstrap, maxSamples) {
    const trees = [];
    for (let i = 0; i < nEstimators; i++) {
      let sample;
      if (bootstrap) {
        sample = bootstrapSample(data, maxSamples);
      } else {
        sample = subsample(data, maxSamples);
      }
      trees.push(buildTree(sample, maxFeatures));
    }
    return trees;
  }
  function predictForest(trees, point) {
    const votes = {};
    for (const tree of trees) {
      const pred = predictTree(tree, point);
      votes[pred] = (votes[pred] || 0) + 1;
    }
    let maxVote = -1, bestClass = 0;
    for (const c in votes) {
      if (votes[c] > maxVote) { maxVote = votes[c]; bestClass = parseInt(c); }
    }
    return bestClass;
  }
  // ==================== DECISION BOUNDARY ====================
  function computeDecisionBoundary(trees, resolution = 100) {
    const grid = [];
    const xStep = (AXIS.xMax - AXIS.xMin) / resolution;
    const yStep = (AXIS.yMax - AXIS.yMin) / resolution;
    for (let i = 0; i < resolution; i++) {
      const row = [];
      for (let j = 0; j < resolution; j++) {
        const x = AXIS.xMin + j * xStep + xStep / 2;
        const y = AXIS.yMax - i * yStep - yStep / 2; // top to bottom
        row.push(predictForest(trees, { x, y }));
      }
      grid.push(row);
    }
    return { grid, resolution, xStep, yStep };
  }
  // ==================== CANVAS RENDERING ====================
  function resizeCanvas() {
    const container = canvas.parentElement;
    const rect = container.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width: w, height: h };
  }
  function dataToCanvas(x, y, plotW, plotH) {
    const cx = PLOT_PADDING.left + ((x - AXIS.xMin) / (AXIS.xMax - AXIS.xMin)) * plotW;
    const cy = PLOT_PADDING.top + ((AXIS.yMax - y) / (AXIS.yMax - AXIS.yMin)) * plotH;
    return { cx, cy };
  }
  function drawPlot() {
    const { width, height } = resizeCanvas();
    const plotW = width - PLOT_PADDING.left - PLOT_PADDING.right;
    const plotH = height - PLOT_PADDING.top - PLOT_PADDING.bottom;
    // Background
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, width, height);
    // Plot region
    ctx.fillStyle = '#fff';
    ctx.fillRect(PLOT_PADDING.left, PLOT_PADDING.top, plotW, plotH);
    // Decision boundary
    if (decisionBoundary) {
      const { grid, resolution } = decisionBoundary;
      const cellW = plotW / resolution;
      const cellH = plotH / resolution;
      for (let i = 0; i < resolution; i++) {
        for (let j = 0; j < resolution; j++) {
          const pred = grid[i][j];
          ctx.fillStyle = pred === 0 ? COLORS.class0.boundary : COLORS.class1.boundary;
          ctx.fillRect(
            PLOT_PADDING.left + j * cellW,
            PLOT_PADDING.top + i * cellH,
            cellW + 0.5,
            cellH + 0.5
          );
        }
      }
    }
    // Grid lines
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 0.5;
    ctx.setLineDash([]);
    const xTicks = [];
    for (let v = Math.ceil(AXIS.xMin); v <= Math.floor(AXIS.xMax); v += 2) xTicks.push(v);
    const yTicks = [];
    for (let v = Math.ceil(AXIS.yMin); v <= Math.floor(AXIS.yMax); v += 2) yTicks.push(v);
    ctx.font = '11px Inter, sans-serif';
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const xv of xTicks) {
      const { cx } = dataToCanvas(xv, 0, plotW, plotH);
      ctx.beginPath();
      ctx.moveTo(cx, PLOT_PADDING.top);
      ctx.lineTo(cx, PLOT_PADDING.top + plotH);
      ctx.stroke();
      ctx.fillText(xv.toString(), cx, PLOT_PADDING.top + plotH + 8);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const yv of yTicks) {
      const { cy } = dataToCanvas(0, yv, plotW, plotH);
      ctx.beginPath();
      ctx.moveTo(PLOT_PADDING.left, cy);
      ctx.lineTo(PLOT_PADDING.left + plotW, cy);
      ctx.stroke();
      ctx.fillText(yv.toString(), PLOT_PADDING.left - 10, cy);
    }
    // Plot border
    ctx.strokeStyle = COLORS.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(PLOT_PADDING.left, PLOT_PADDING.top, plotW, plotH);
    // Data points
    for (const pt of dataset) {
      const { cx, cy } = dataToCanvas(pt.x, pt.y, plotW, plotH);
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 0 ? COLORS.class0.point : COLORS.class1.point;
      ctx.fill();
      ctx.strokeStyle = 'rgba(0,0,0,0.15)';
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }
  }
  // ==================== UI CONTROLS ====================
  const numEstInput = document.getElementById('numEstimators');
  const maxFeatSelect = document.getElementById('maxFeatures');
  const bootstrapSelect = document.getElementById('bootstrap');
  const maxSamplesSlider = document.getElementById('maxSamples');
  const maxSamplesValue = document.getElementById('maxSamplesValue');
  const btnMinus = document.getElementById('btnMinus');
  const btnPlus = document.getElementById('btnPlus');
  const runBtn = document.getElementById('runBtn');
  const statusOverlay = document.getElementById('statusOverlay');
  btnMinus.addEventListener('click', () => {
    const val = parseInt(numEstInput.value) || 0;
    numEstInput.value = Math.max(1, val - 1);
  });
  btnPlus.addEventListener('click', () => {
    const val = parseInt(numEstInput.value) || 0;
    numEstInput.value = Math.min(200, val + 1);
  });
  // Update slider fill and value display
  function updateSlider() {
    const val = parseInt(maxSamplesSlider.value);
    maxSamplesValue.textContent = val;
    const pct = ((val - 1) / (375 - 1)) * 100;
    maxSamplesSlider.style.background = `linear-gradient(to right, #e63946 0%, #e63946 ${pct}%, #2a2a4a ${pct}%, #2a2a4a 100%)`;
  }
  maxSamplesSlider.addEventListener('input', updateSlider);
  // ==================== RUN ALGORITHM ====================
  runBtn.addEventListener('click', () => {
    const nEstimators = Math.max(1, Math.min(200, parseInt(numEstInput.value) || 10));
    const maxFeatures = maxFeatSelect.value;
    const bootstrap = bootstrapSelect.value === 'True';
    const maxSamples = parseInt(maxSamplesSlider.value);
    numEstInput.value = nEstimators;
    // Show loading state
    runBtn.classList.add('running');
    runBtn.textContent = 'Training...';
    statusOverlay.classList.add('visible');
    // Use setTimeout to allow UI to update
    setTimeout(() => {
      const trees = trainRandomForest(dataset, nEstimators, maxFeatures, bootstrap, maxSamples);
      decisionBoundary = computeDecisionBoundary(trees, 80);
      drawPlot();
      runBtn.classList.remove('running');
      runBtn.textContent = 'Run Algorithm';
      statusOverlay.classList.remove('visible');
    }, 50);
  });
  // ==================== SIDEBAR TOGGLE ====================
  const sidebar = document.getElementById('sidebar');
  const closeBtn = document.getElementById('closeBtn');
  closeBtn.addEventListener('click', () => {
    sidebar.style.display = sidebar.style.display === 'none' ? 'flex' : 'none';
    // Redraw after layout change
    setTimeout(drawPlot, 50);
  });
  // ==================== REGENERATE DATA ====================
  const regenBtn = document.getElementById('regenBtn');
  if (regenBtn) {
    regenBtn.addEventListener('click', () => {
      dataset = generateDataset();
      decisionBoundary = null;
      drawPlot();
    });
  }
  // ==================== INIT ====================
  function init() {
    dataset = generateDataset();
    updateSlider();
    drawPlot();
  }
  window.addEventListener('resize', drawPlot);
  init();
})();
