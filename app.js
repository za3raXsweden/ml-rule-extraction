"use strict";

// Independent seeded streams keep the data and the forest reproducible.
function randomFrom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function generateData(count, noise, random) {
  return Array.from({ length: count }, () => {
    const x = random() * 2 - 1;
    const y = random() * 2 - 1;
    const inside = x * x + y * y < 0.64;
    const flip = random() < noise / 100;
    return { x, y, label: Number(inside !== flip) };
  });
}

function majority(points) {
  return Number(points.reduce((sum, point) => sum + point.label, 0) > points.length / 2);
}

function gini(ones, count) {
  const proportion = ones / count;
  return 2 * proportion * (1 - proportion);
}

// Scan sorted feature values once per node to find the best Gini split.
function trainTree(points, maxDepth, minLeaf, random = null) {
  const prediction = majority(points);
  const ones = points.reduce((sum, point) => sum + point.label, 0);
  if (!maxDepth || points.length < 2 * minLeaf || ones === 0 || ones === points.length) {
    return { prediction };
  }

  const features = random ? [random() < 0.5 ? "x" : "y"] : ["x", "y"];
  let best = null;
  let bestScore = gini(ones, points.length) * points.length - 1e-10;
  for (const feature of features) {
    const sorted = [...points].sort((a, b) => a[feature] - b[feature]);
    let leftOnes = 0;
    for (let i = 1; i < sorted.length; i++) {
      leftOnes += sorted[i - 1].label;
      const rightCount = sorted.length - i;
      if (i < minLeaf || rightCount < minLeaf || sorted[i - 1][feature] === sorted[i][feature]) continue;
      const score = i * gini(leftOnes, i) + rightCount * gini(ones - leftOnes, rightCount);
      if (score < bestScore) {
        bestScore = score;
        best = { feature, threshold: (sorted[i - 1][feature] + sorted[i][feature]) / 2 };
      }
    }
  }

  if (!best) return { prediction };
  const left = points.filter(point => point[best.feature] <= best.threshold);
  const right = points.filter(point => point[best.feature] > best.threshold);
  return {
    ...best,
    left: trainTree(left, maxDepth - 1, minLeaf, random),
    right: trainTree(right, maxDepth - 1, minLeaf, random)
  };
}

function predictTree(tree, point) {
  while (tree.feature) tree = point[tree.feature] <= tree.threshold ? tree.left : tree.right;
  return tree.prediction;
}

function trainForest(points, random) {
  const trees = Array.from({ length: 25 }, () => {
    // Bootstrap sampling draws training rows with replacement.
    const sample = points.map(() => points[Math.floor(random() * points.length)]);
    return trainTree(sample, 8, 3, random);
  });
  return point => Number(trees.reduce((votes, tree) => votes + predictTree(tree, point), 0) > trees.length / 2);
}

function treeRules(tree, conditions = []) {
  if (!tree.feature) return [{ conditions, prediction: tree.prediction }];
  const { feature, threshold } = tree;
  return [
    ...treeRules(tree.left, [...conditions, { feature, threshold, upper: true }]),
    ...treeRules(tree.right, [...conditions, { feature, threshold, upper: false }])
  ];
}

function matches(conditions, point) {
  return conditions.every(({ feature, threshold, upper }) =>
    upper ? point[feature] <= threshold : point[feature] > threshold
  );
}

// Grow conjunctions on the remaining rows, then remove rows assigned by
// the chosen rule. The resulting rule list is evaluated in first-match order.
function mineRules(points, minPrecision, minCoverage) {
  const candidates = [];
  for (const feature of ["x", "y"]) {
    const values = points.map(point => point[feature]).sort((a, b) => a - b);
    for (let i = 1; i < 16; i++) {
      const threshold = values[Math.floor(i * values.length / 16)];
      candidates.push({ feature, threshold, upper: true }, { feature, threshold, upper: false });
    }
  }
  const minimum = Math.ceil(minCoverage * points.length);
  const rules = [];
  let remaining = points;
  while (remaining.length >= minimum && rules.length < 12) {
    let best = null;
    for (const prediction of [0, 1]) {
      let subset = remaining;
      const conditions = [];
      let precision = subset.filter(point => point.label === prediction).length / subset.length;
      for (let step = 0; step < 4; step++) {
        let next = null;
        for (const condition of candidates) {
          const covered = subset.filter(point => matches([condition], point));
          if (covered.length < minimum) continue;
          const correct = covered.filter(point => point.label === prediction).length;
          const score = correct / covered.length;
          if (score <= precision) continue;
          if (!next || score > next.precision || (score === next.precision && correct > next.correct)) {
            next = { condition, covered, correct, precision: score };
          }
        }
        if (!next) break;
        subset = next.covered;
        precision = next.precision;
        conditions.push(next.condition);
        if (precision >= minPrecision && (!best || next.correct > best.correct)) {
          best = { conditions: [...conditions], prediction, correct: next.correct };
        }
      }
    }
    if (!best) break;
    rules.push({ conditions: best.conditions, prediction: best.prediction });
    remaining = remaining.filter(point => !matches(best.conditions, point));
  }
  return { rules, fallback: majority(remaining.length ? remaining : points) };
}

function predictRules(method, point) {
  return method.rules.find(rule => matches(rule.conditions, point))?.prediction ?? method.fallback;
}

// Coverage counts assigned evaluation rows. Support counts correct assignments
// out of all evaluation rows. Each row contributes to at most one rule.
function evaluate(method, points) {
  const counts = method.rules.map(() => ({ covered: 0, correct: 0 }));
  let agreements = 0;
  for (const point of points) {
    const index = method.rules.findIndex(rule => matches(rule.conditions, point));
    const prediction = index === -1 ? method.fallback : method.rules[index].prediction;
    if (prediction === point.label) agreements++;
    if (index === -1) continue;
    counts[index].covered++;
    if (prediction === point.label) counts[index].correct++;
  }
  return {
    ...method,
    fidelity: agreements / points.length,
    coverage: counts.reduce((sum, count) => sum + count.covered, 0) / points.length,
    rules: method.rules.map((rule, index) => {
      const { covered, correct } = counts[index];
      return {
        ...rule, coverage: covered / points.length, support: correct / points.length,
        precision: covered ? correct / covered : null
      };
    })
  };
}

function runExperiment(config) {
  const data = generateData(config.count, config.noise, randomFrom(config.seed));
  const split = Math.floor(data.length * 0.7);
  const originalTraining = data.slice(0, split);
  const forest = trainForest(originalTraining, randomFrom(config.seed ^ 0x9e3779b9));
  const labelWithForest = point => ({ ...point, actual: point.label, label: forest(point) });
  const training = originalTraining.map(labelWithForest);
  const evaluation = data.slice(split).map(labelWithForest);
  const surrogate = trainTree(training, config.depth, config.leaf);
  const greedy = mineRules(training, config.precision / 100, config.coverage / 100);
  return { training, evaluation, forest, methods: [
    evaluate({ rules: treeRules(surrogate) }, evaluation),
    evaluate(greedy, evaluation)
  ] };
}

// Browser UI. Keep the plot and rule cards in sync with the current experiment.
if (typeof document !== "undefined") startPlayground();

function startPlayground() {
  const get = id => document.getElementById(id);
  const canvas = get("chart");
  const ctx = canvas.getContext("2d");
  const tooltip = get("tooltip");
  const view = get("view");
  const methods = get("methods");
  const clear = get("clear");
  const palette = ["#70a5ff", "#bc9aff"];
  const descriptions = {
    forest: "Random Forest predictions across the feature space.",
    actual: "Generated labels on held-out points, including any flipped labels.",
    0: "Regions predicted by the surrogate tree’s leaf rules.",
    1: "Regions predicted by the first matching rule or the fallback class."
  };
  const names = ["Decision Tree Surrogate", "Greedy Rule Mining"];
  const settings = ["count", "noise", "seed", "depth", "leaf", "precision", "coverage"];
  const percentSettings = ["noise", "precision", "coverage"];
  const percent = value => value === null ? "—" : (value * 100).toFixed(1) + "%";
  let experiment;
  let selected = null;
  let plotPoints = [];

  function updateSelection() {
    for (const button of methods.querySelectorAll(".rule")) {
      button.setAttribute("aria-pressed", String(
        selected !== null && Number(button.dataset.method) === selected.method &&
        Number(button.dataset.rule) === selected.rule
      ));
    }
    clear.hidden = selected === null;
    draw();
  }

  function renderMethods() {
    methods.innerHTML = experiment.methods.map((method, index) => {
      const description = index === 0
        ? "Read each path from the tree’s root to a leaf."
        : "Apply rules in order. If none matches, predict class " + method.fallback + ".";
      const rules = method.rules.map((rule, ruleIndex) => {
        const conditions = rule.conditions.map(({ feature, upper, threshold }) =>
          feature + (upper ? " ≤ " : " &gt; ") + Number(threshold.toFixed(4))
        ).join(" AND ");
        return '<button type="button" class="rule" data-method="' + index +
          '" data-rule="' + ruleIndex + '" aria-pressed="false"><code>IF ' +
          (conditions || "always") + " THEN class " + rule.prediction + "</code><small>" +
          "Precision " + percent(rule.precision) + " · Coverage " + percent(rule.coverage) +
          " · Support " + percent(rule.support) + "</small></button>";
      }).join("");
      return '<article class="card method"><h3>' + names[index] + '</h3><p>' + description +
        '</p><dl class="metrics"><div><dt>Fidelity</dt><dd>' + percent(method.fidelity) +
        '</dd></div><div><dt>Coverage</dt><dd>' + percent(method.coverage) +
        '</dd></div><div><dt>Rules</dt><dd>' + method.rules.length +
        '</dd></div></dl><div class="rule-list">' +
        (rules || "<p>No rules met the training thresholds.</p>") + "</div></article>";
    }).join("");
  }

  function draw() {
    tooltip.hidden = true;
    const { width, height } = canvas.getBoundingClientRect();
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    const left = 43;
    const top = 14;
    const plotWidth = width - left - 18;
    const plotHeight = height - top - 42;
    if (!experiment || plotWidth <= 0 || plotHeight <= 0) return;

    const mode = view.value;
    const predict = mode === "forest" ? experiment.forest :
      point => predictRules(experiment.methods[Number(mode)], point);
    const activeMethod = selected && experiment.methods[selected.method];
    const inRule = point => activeMethod &&
      activeMethod.rules.findIndex(rule => matches(rule.conditions, point)) === selected.rule;
    get("chart-description").textContent = descriptions[mode];
    get("plot-note").textContent = selected ? "Highlight shows where the selected rule applies" : "Points show held-out data";

    // Predict at the center of each tile to show decision regions.
    const columns = Math.ceil(plotWidth / 9);
    const rows = Math.ceil(plotHeight / 9);
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < columns; col++) {
        const point = { x: (col + 0.5) * 2 / columns - 1, y: 1 - (row + 0.5) * 2 / rows };
        if (mode === "actual" && !selected) continue;
        const color = mode === "actual" ? "#d4d8ff" : palette[predict(point)];
        const opacity = selected ? (inRule(point) ? "66" : "0c") : "29";
        ctx.fillStyle = color + opacity;
        const x = Math.round(left + col * plotWidth / columns);
        const y = Math.round(top + row * plotHeight / rows);
        ctx.fillRect(x, y, Math.round(left + (col + 1) * plotWidth / columns) - x,
          Math.round(top + (row + 1) * plotHeight / rows) - y);
      }
    }

    ctx.font = "11px system-ui";
    ctx.fillStyle = "#a4acc5";
    ctx.strokeStyle = "#69718b59";
    for (let i = 0; i <= 4; i++) {
      const x = left + i * plotWidth / 4;
      const y = top + i * plotHeight / 4;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + plotHeight);
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotWidth, y);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(i / 2 - 1), x, top + plotHeight + 15);
      ctx.textAlign = "right";
      ctx.fillText(String(1 - i / 2), left - 6, y + 4);
    }
    ctx.textAlign = "center";
    ctx.fillText("Feature x", left + plotWidth / 2, height - 7);
    ctx.save();
    ctx.translate(13, top + plotHeight / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Feature y", 0, 0);
    ctx.restore();

    plotPoints = experiment.evaluation.map(point => {
      const x = left + (point.x + 1) * plotWidth / 2;
      const y = top + (1 - point.y) * plotHeight / 2;
      const label = mode === "actual" ? point.actual : predict(point);
      ctx.fillStyle = palette[label];
      ctx.globalAlpha = selected && !inRule(point) ? 0.24 : 0.9;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
      return { x, y, point, prediction: label };
    });
    ctx.globalAlpha = 1;
  }

  function run() {
    const config = Object.fromEntries(settings.map(name => [name, get(name).valueAsNumber]));
    experiment = runExperiment(config);
    selected = null;
    renderMethods();
    updateSelection();
    get("status").textContent = experiment.training.length + " training · " +
      experiment.evaluation.length + " held out";
  }

  get("settings").addEventListener("input", event => {
    const output = get(event.target.id + "-value");
    if (output) output.value = event.target.value + (percentSettings.includes(event.target.id) ? "%" : "");
    get("status").textContent = "Run to apply your settings.";
  });
  get("settings").addEventListener("submit", event => {
    event.preventDefault();
    run();
  });
  view.addEventListener("change", () => {
    selected = null;
    updateSelection();
  });
  clear.addEventListener("click", () => {
    selected = null;
    updateSelection();
    view.focus();
  });
  methods.addEventListener("click", event => {
    const button = event.target.closest(".rule");
    if (!button) return;
    const method = Number(button.dataset.method);
    const rule = Number(button.dataset.rule);
    selected = selected?.method === method && selected.rule === rule ? null : { method, rule };
    view.value = button.dataset.method;
    updateSelection();
  });
  canvas.addEventListener("pointermove", event => {
    let nearest = null;
    let distance = 9;
    for (const item of plotPoints) {
      const current = Math.hypot(event.offsetX - item.x, event.offsetY - item.y);
      if (current < distance) {
        nearest = item;
        distance = current;
      }
    }
    tooltip.hidden = nearest === null;
    if (!nearest) return;
    const { point, prediction } = nearest;
    tooltip.textContent = "x " + point.x.toFixed(2) + " · y " + point.y.toFixed(2) +
      "\nDataset " + point.actual + " · Forest " + point.label +
      (view.value === "0" || view.value === "1" ? " · Rule set " + prediction : "");
    tooltip.style.left = Math.max(0, Math.min(canvas.clientWidth - tooltip.offsetWidth, event.offsetX + 10)) + "px";
    tooltip.style.top = Math.max(0, event.offsetY - tooltip.offsetHeight - 8) + "px";
  });
  canvas.addEventListener("pointerleave", () => { tooltip.hidden = true; });
  new ResizeObserver(draw).observe(canvas);
  run();
}
