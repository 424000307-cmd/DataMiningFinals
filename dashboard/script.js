const DATA_URL = "dashboard_data.json";
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const SEGMENT_TABS = [
  { key: "Product_Category", label: "Category", title: "Product Category" },
  { key: "Shipping_Method", label: "Shipping", title: "Shipping Method" },
  { key: "Payment_Method", label: "Payment", title: "Payment Method" },
  { key: "Discount_Band", label: "Discount", title: "Discount Band" },
  { key: "Age_Group", label: "Age", title: "Customer Age Group" },
];

const IMPORTANCE_TABS = [
  {
    key: "model",
    label: "Model importance",
    axis: "Share of impurity reduction",
    caption:
      "Impurity-based importance: how much each feature reduced uncertainty across all trees. It tends to favour continuous columns, so read it next to the permutation view.",
  },
  {
    key: "permutation",
    label: "Permutation (ROC-AUC drop)",
    axis: "Drop in ROC-AUC when the feature is shuffled",
    caption:
      "Each original feature is shuffled on the unseen test set and the loss in ROC-AUC is measured. The ± value is one standard deviation across repeated shuffles; a score no larger than its ± is indistinguishable from noise.",
  },
];

const REASON_COLORS = {
  Defective: "--coral",
  "Changed Mind": "--indigo",
  "Wrong Item": "--amber",
  "Size Issue": "--teal",
};

const FEATURE_PREFIXES = [
  ["Product_Category_", "Category · "],
  ["Shipping_Method_", "Shipping · "],
  ["Payment_Method_", "Payment · "],
  ["User_Gender_", "Gender · "],
];

const state = {
  data: null,
  charts: {},
  segment: "Product_Category",
  reasonScope: "All",
  importance: "model",
};

const revealHandlers = {};

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function formatNumber(value, decimals = 0) {
  return value.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function prettyFeature(name) {
  for (const [prefix, label] of FEATURE_PREFIXES) {
    if (name.startsWith(prefix)) {
      return label + name.slice(prefix.length);
    }
  }
  return name.replace(/_/g, " ");
}

function el(html) {
  const template = document.createElement("template");
  template.innerHTML = html.trim();
  return template.content.firstElementChild;
}

class Spring {
  constructor(initial, config = {}, onUpdate = () => {}) {
    this.value = initial;
    this.target = initial;
    this.velocity = 0;
    this.stiffness = config.stiffness ?? 170;
    this.damping = config.damping ?? 14;
    this.mass = config.mass ?? 1;
    this.precision = config.precision ?? 0.005;
    this.onUpdate = onUpdate;
    this.frame = null;
    this.lastTime = 0;
    this.tick = this.tick.bind(this);
  }

  jump(value) {
    if (this.frame !== null) {
      cancelAnimationFrame(this.frame);
      this.frame = null;
    }
    this.value = value;
    this.target = value;
    this.velocity = 0;
    this.onUpdate(value);
  }

  set(target) {
    if (reduceMotion) {
      this.jump(target);
      return;
    }
    this.target = target;
    if (this.frame === null) {
      this.lastTime = performance.now();
      this.frame = requestAnimationFrame(this.tick);
    }
  }

  tick(now) {
    const dt = Math.min((now - this.lastTime) / 1000, 0.032);
    this.lastTime = now;
    const force = -this.stiffness * (this.value - this.target) - this.damping * this.velocity;
    this.velocity += (force / this.mass) * dt;
    this.value += this.velocity * dt;

    const settled =
      Math.abs(this.velocity) < this.precision && Math.abs(this.value - this.target) < this.precision;
    if (settled) {
      this.value = this.target;
      this.velocity = 0;
      this.frame = null;
      this.onUpdate(this.value);
      return;
    }
    this.onUpdate(this.value);
    this.frame = requestAnimationFrame(this.tick);
  }
}

function animateNumber(node) {
  const target = Number(node.dataset.count);
  const decimals = Number(node.dataset.decimals || 0);
  const suffix = node.dataset.suffix || "";
  const duration = 1500;
  const render = (value) => {
    node.textContent = formatNumber(value, decimals) + suffix;
  };

  if (reduceMotion) {
    render(target);
    return;
  }

  const start = performance.now();
  const step = (now) => {
    const progress = Math.min((now - start) / duration, 1);
    render(target * (1 - Math.pow(1 - progress, 4)));
    if (progress < 1) {
      requestAnimationFrame(step);
    }
  };
  requestAnimationFrame(step);
}

function countHtml(value, decimals = 0, suffix = "") {
  return `<span data-count="${value}" data-decimals="${decimals}" data-suffix="${suffix}">0${suffix}</span>`;
}

function attachPress(button) {
  const spring = new Spring(1, { stiffness: 380, damping: 11, precision: 0.0008 }, (value) => {
    button.style.transform = `scale(${value})`;
  });
  button.addEventListener("pointerdown", () => spring.set(0.88));
  ["pointerup", "pointerleave", "pointercancel"].forEach((type) => {
    button.addEventListener(type, () => spring.set(1));
  });
}

function createTabs(container, items, activeKey, onSelect) {
  container.innerHTML = "";
  const indicator = document.createElement("span");
  indicator.className = "tab-indicator";
  container.appendChild(indicator);

  const buttons = new Map();
  const xSpring = new Spring(0, { stiffness: 260, damping: 18 }, (value) => {
    indicator.style.transform = `translateX(${value}px)`;
  });
  const wSpring = new Spring(0, { stiffness: 260, damping: 20 }, (value) => {
    indicator.style.width = `${value}px`;
  });

  function select(key, notify) {
    buttons.forEach((button, buttonKey) => {
      const active = buttonKey === key;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
    });
    const target = buttons.get(key);
    xSpring.set(target.offsetLeft);
    wSpring.set(target.offsetWidth);
    if (notify) {
      onSelect(key);
    }
  }

  function place() {
    const active = container.querySelector(".tab.is-active");
    xSpring.jump(active.offsetLeft);
    wSpring.jump(active.offsetWidth);
  }

  items.forEach((item, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab";
    button.setAttribute("role", "tab");
    button.textContent = item.label;
    button.addEventListener("click", () => select(item.key, true));
    button.addEventListener("keydown", (event) => {
      const offset = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
      if (!offset) {
        return;
      }
      const next = items[(index + offset + items.length) % items.length];
      select(next.key, true);
      buttons.get(next.key).focus();
    });
    attachPress(button);
    container.appendChild(button);
    buttons.set(item.key, button);
  });

  select(activeKey, false);
  place();
  window.addEventListener("resize", place);
  window.addEventListener("load", place);
}

function createChips(container, items, activeKey, onSelect) {
  container.innerHTML = "";
  items.forEach((item) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = item;
    chip.dataset.key = item;
    chip.addEventListener("click", () => {
      container.querySelectorAll(".chip").forEach((other) => {
        const active = other === chip;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-pressed", String(active));
      });
      onSelect(item);
    });
    attachPress(chip);
    container.appendChild(chip);
  });
  const initial = container.querySelector(`[data-key="${activeKey}"]`);
  initial.classList.add("is-active");
  initial.setAttribute("aria-pressed", "true");
}

function setupKpiCard(card) {
  const inner = card.querySelector(".kpi-inner");
  const pose = { tiltX: 0, tiltY: 0, flip: 0 };

  const paint = () => {
    inner.style.transform = `rotateX(${pose.tiltX}deg) rotateY(${pose.flip + pose.tiltY}deg)`;
  };

  const tiltX = new Spring(0, { stiffness: 170, damping: 20, precision: 0.01 }, (value) => {
    pose.tiltX = value;
    paint();
  });
  const tiltY = new Spring(0, { stiffness: 170, damping: 20, precision: 0.01 }, (value) => {
    pose.tiltY = value;
    paint();
  });
  const flip = new Spring(0, { stiffness: 140, damping: 14, precision: 0.05 }, (value) => {
    pose.flip = value;
    paint();
  });

  let flipped = false;

  card.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch") {
      return;
    }
    const rect = card.getBoundingClientRect();
    const px = (event.clientX - rect.left) / rect.width;
    const py = (event.clientY - rect.top) / rect.height;
    tiltY.set((px - 0.5) * 14);
    tiltX.set((0.5 - py) * 14);
    card.style.setProperty("--mx", `${px * 100}%`);
    card.style.setProperty("--my", `${py * 100}%`);
    card.style.setProperty("--glow", "1");
  });

  card.addEventListener("pointerleave", () => {
    tiltX.set(0);
    tiltY.set(0);
    card.style.setProperty("--glow", "0");
  });

  const toggle = () => {
    flipped = !flipped;
    flip.set(flipped ? 180 : 0);
    card.setAttribute("aria-pressed", String(flipped));
  };

  card.addEventListener("click", toggle);
  card.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      toggle();
    }
  });
}

function growBars(section) {
  const bars = section.querySelectorAll("[data-width]");
  if (reduceMotion) {
    bars.forEach((bar) => {
      bar.style.width = bar.dataset.width;
    });
    return;
  }
  bars.forEach((bar) => {
    bar.style.width = "0%";
  });
  void section.offsetWidth;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      bars.forEach((bar) => {
        bar.style.width = bar.dataset.width;
      });
    });
  });
}

function activate(section) {
  if (section.dataset.active) {
    return;
  }
  section.dataset.active = "true";
  section.querySelectorAll("[data-count]").forEach(animateNumber);
  growBars(section);
  const handler = revealHandlers[section.id];
  if (handler) {
    handler();
  }
}

function setupReveal() {
  const sections = [...document.querySelectorAll(".reveal")];
  if (reduceMotion || !("IntersectionObserver" in window)) {
    sections.forEach(activate);
    return;
  }

  const targets = new Map();
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) {
          return;
        }
        const section = targets.get(entry.target);
        section.classList.add("is-visible");
        activate(section);
        observer.unobserve(entry.target);
      });
    },
    { threshold: 0, rootMargin: "100000px 0px -12% 0px" }
  );

  sections.forEach((section) => {
    section.classList.add("is-armed");
    const sentinel = document.createElement("span");
    sentinel.className = "reveal-sentinel";
    section.before(sentinel);
    targets.set(sentinel, section);
    observer.observe(sentinel);
  });
}

const valueLabels = {
  id: "valueLabels",
  afterDatasetsDraw(chart, _args, options) {
    if (!options || !options.format) {
      return;
    }
    const { ctx } = chart;
    const horizontal = chart.options.indexAxis === "y";
    chart.data.datasets.forEach((dataset, datasetIndex) => {
      const meta = chart.getDatasetMeta(datasetIndex);
      if (meta.type !== "bar" || meta.hidden) {
        return;
      }
      meta.data.forEach((bar, index) => {
        const value = dataset.data[index];
        if (value === null || value === undefined) {
          return;
        }
        const text = options.format(value, index);
        ctx.save();
        ctx.fillStyle = cssVar("--ink");
        ctx.font = `600 12px ${Chart.defaults.font.family}`;
        ctx.lineWidth = 4;
        ctx.lineJoin = "round";
        ctx.strokeStyle = cssVar("--surface");
        if (horizontal) {
          const x = Math.max(bar.x, bar.base) + 8;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.strokeText(text, x, bar.y);
          ctx.fillText(text, x, bar.y);
        } else {
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.strokeText(text, bar.x, bar.y - 8);
          ctx.fillText(text, bar.x, bar.y - 8);
        }
        ctx.restore();
      });
    });
  },
};

function configureChartDefaults() {
  Chart.register(valueLabels);
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.font.size = 12;
  Chart.defaults.color = cssVar("--muted");
  Chart.defaults.animation.duration = reduceMotion ? 0 : 900;
  Chart.defaults.animation.easing = "easeOutQuart";
}

function gridColor() {
  return "rgba(28, 35, 48, 0.07)";
}

function mountChart(key, canvasId, config) {
  if (state.charts[key]) {
    state.charts[key].destroy();
  }
  state.charts[key] = new Chart(document.getElementById(canvasId), config);
}

function ensureChart(key, build) {
  if (!state.charts[key]) {
    build();
  }
}

function refreshChart(key, apply) {
  const chart = state.charts[key];
  if (!chart) {
    return;
  }
  apply(chart);
  chart.update();
}

function segmentColors(rows, overall) {
  return rows.map((row) => (row.return_rate > overall ? cssVar("--coral") : cssVar("--teal")));
}

function segmentRows() {
  return state.data.segments[state.segment];
}

function segmentMax() {
  return Math.max(...segmentRows().map((row) => row.return_rate)) + 8;
}

function syncSegmentMeta() {
  const meta = SEGMENT_TABS.find((tab) => tab.key === state.segment);
  document.getElementById("segment-title").textContent = `Return rate by ${meta.title}`;
}

function buildSegmentChart() {
  const overall = state.data.overview.return_rate;
  const rows = segmentRows();
  const labels = rows.map((row) => row.label);

  mountChart("segment", "segment-chart", {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          type: "bar",
          label: "Return rate",
          data: rows.map((row) => row.return_rate),
          backgroundColor: segmentColors(rows, overall),
          borderRadius: 10,
          maxBarThickness: 64,
        },
        {
          type: "line",
          label: "Overall rate",
          data: labels.map(() => overall),
          borderColor: cssVar("--coral"),
          borderDash: [6, 6],
          borderWidth: 2,
          pointRadius: 0,
          pointHitRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { top: 26 } },
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false } },
        y: {
          beginAtZero: true,
          suggestedMax: segmentMax(),
          grid: { color: gridColor() },
          ticks: { callback: (value) => `${value}%` },
        },
      },
      plugins: {
        legend: { display: false },
        valueLabels: { format: (value) => `${value.toFixed(1)}%` },
        tooltip: {
          filter: (item) => item.datasetIndex === 0,
          callbacks: {
            label: (item) => {
              const row = segmentRows()[item.dataIndex];
              return [
                `${row.return_rate.toFixed(1)}% returned`,
                `${formatNumber(row.returned)} of ${formatNumber(row.orders)} orders`,
              ];
            },
          },
        },
      },
    },
  });
}

function refreshSegmentChart() {
  const overall = state.data.overview.return_rate;
  const rows = segmentRows();
  refreshChart("segment", (chart) => {
    chart.data.labels = rows.map((row) => row.label);
    chart.data.datasets[0].data = rows.map((row) => row.return_rate);
    chart.data.datasets[0].backgroundColor = segmentColors(rows, overall);
    chart.data.datasets[1].data = rows.map(() => overall);
    chart.options.scales.y.suggestedMax = segmentMax();
  });
}

function reasonRows() {
  return state.data.return_reasons[state.reasonScope];
}

function reasonColors(rows) {
  return rows.map((row) => cssVar(REASON_COLORS[row.reason] || "--slate"));
}

function syncReasonMeta() {
  const rows = reasonRows();
  const total = rows.reduce((sum, row) => sum + row.count, 0);
  const scopeLabel = state.reasonScope === "All" ? "all categories" : state.reasonScope;
  document.getElementById("reason-title").textContent = `Return reasons · ${scopeLabel}`;
  document.getElementById("reason-caption").textContent =
    `${formatNumber(total)} returned orders. Reasons are only recorded for returns, so bars show how returns split rather than a return rate.`;
}

function buildReasonChart() {
  const rows = reasonRows();
  mountChart("reason", "reason-chart", {
    type: "bar",
    data: {
      labels: rows.map((row) => row.reason),
      datasets: [
        {
          data: rows.map((row) => row.count),
          backgroundColor: reasonColors(rows),
          borderRadius: 10,
          maxBarThickness: 46,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { right: 84 } },
      scales: {
        x: { beginAtZero: true, grid: { color: gridColor() } },
        y: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        valueLabels: {
          format: (value, index) => `${formatNumber(value)} (${reasonRows()[index].share.toFixed(1)}%)`,
        },
        tooltip: {
          callbacks: {
            label: (item) => {
              const row = reasonRows()[item.dataIndex];
              return `${formatNumber(row.count)} returns · ${row.share.toFixed(1)}% of returns`;
            },
          },
        },
      },
    },
  });
}

function refreshReasonChart() {
  const rows = reasonRows();
  refreshChart("reason", (chart) => {
    chart.data.labels = rows.map((row) => row.reason);
    chart.data.datasets[0].data = rows.map((row) => row.count);
    chart.data.datasets[0].backgroundColor = reasonColors(rows);
  });
}

function importanceRows() {
  return state.data.feature_importance[state.importance].slice(0, 12);
}

function importanceMeta() {
  return IMPORTANCE_TABS.find((tab) => tab.key === state.importance);
}

function hasSpread() {
  return state.importance === "permutation";
}

function spreadAt(index) {
  const row = importanceRows()[index];
  return hasSpread() && row ? row.std || 0 : 0;
}

function importanceColors(rows) {
  return rows.map((row, index) => {
    if (row.importance <= 0) {
      return cssVar("--slate");
    }
    return index === 0 ? cssVar("--coral") : cssVar("--teal");
  });
}

function signedImportance(value) {
  const rounded = Number(value.toFixed(3));
  if (rounded === 0) {
    return "0.000";
  }
  return `${hasSpread() && rounded > 0 ? "+" : ""}${rounded.toFixed(3)}`;
}

function formatImportance(value, index) {
  const base = signedImportance(value);
  const spread = spreadAt(index);
  return spread ? `${base} ± ${spread.toFixed(3)}` : base;
}

function importancePadding() {
  return hasSpread() ? 130 : 56;
}

function syncImportanceMeta() {
  const meta = importanceMeta();
  const rows = importanceRows();
  let caption = meta.caption;
  if (hasSpread()) {
    const noisy = rows.filter((row) => Math.abs(row.importance) <= (row.std || 0)).length;
    caption += ` Here ${noisy} of the top ${rows.length} features have a score no larger than their ±.`;
  }
  document.getElementById("importance-title").textContent = `Top features · ${meta.label}`;
  document.getElementById("importance-caption").textContent = caption;
}

function buildImportanceChart() {
  const rows = importanceRows();
  mountChart("importance", "importance-chart", {
    type: "bar",
    data: {
      labels: rows.map((row) => prettyFeature(row.feature)),
      datasets: [
        {
          data: rows.map((row) => row.importance),
          backgroundColor: importanceColors(rows),
          borderRadius: 8,
          maxBarThickness: 26,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      layout: { padding: { right: importancePadding() } },
      scales: {
        x: {
          grid: { color: gridColor() },
          ticks: { includeBounds: false },
          title: { display: true, text: importanceMeta().axis },
        },
        y: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        valueLabels: { format: formatImportance },
        tooltip: {
          callbacks: {
            label: (item) => {
              const spread = spreadAt(item.dataIndex);
              const lines = [signedImportance(item.parsed.x)];
              if (spread) {
                lines.push(`± ${spread.toFixed(3)} std across shuffles`);
              }
              return lines;
            },
          },
        },
      },
    },
  });
}

function refreshImportanceChart() {
  const rows = importanceRows();
  refreshChart("importance", (chart) => {
    chart.data.labels = rows.map((row) => prettyFeature(row.feature));
    chart.data.datasets[0].data = rows.map((row) => row.importance);
    chart.data.datasets[0].backgroundColor = importanceColors(rows);
    chart.options.layout.padding.right = importancePadding();
    chart.options.scales.x.title.text = importanceMeta().axis;
  });
}

function renderHero(overview, model) {
  document.getElementById("hero-chips").innerHTML = [
    `<span class="pill"><strong>${formatNumber(overview.total_orders)}</strong> orders</span>`,
    `<span class="pill"><strong>${overview.total_columns}</strong> columns</span>`,
    `<span class="pill">${overview.date_start} → ${overview.date_end}</span>`,
    `<span class="pill">${model.name}</span>`,
  ].join("");
}

function renderOverview(overview) {
  const cards = [
    {
      label: "Total orders",
      value: countHtml(overview.total_orders),
      note: `${overview.date_start} to ${overview.date_end}`,
    },
    {
      label: "Return rate",
      value: countHtml(overview.return_rate, 1, "%"),
      note: `${formatNumber(overview.returned_orders)} returned orders`,
    },
    {
      label: "Customers",
      value: countHtml(overview.customers),
      note: `${(overview.total_orders / overview.customers).toFixed(1)} orders per customer`,
    },
    {
      label: "Products",
      value: countHtml(overview.products),
      note: `${overview.avg_days_to_return} days average to return`,
    },
  ];

  document.getElementById("overview-cards").innerHTML = cards
    .map(
      (card) => `
      <article class="stat-card">
        <div class="stat-label">${card.label}</div>
        <div class="stat-value">${card.value}</div>
        <div class="stat-note">${card.note}</div>
      </article>`
    )
    .join("");

  const keptShare = 100 - overview.return_rate;
  document.getElementById("balance").innerHTML = `
    <div class="balance-head">
      <strong>Class balance · Return_Status</strong>
      <span>The target is imbalanced, so accuracy alone can mislead.</span>
    </div>
    <div class="balance-bar" role="img" aria-label="${keptShare.toFixed(1)}% not returned, ${overview.return_rate}% returned">
      <span class="seg-kept" data-width="${keptShare}%"></span>
      <span class="seg-returned" data-width="${overview.return_rate}%"></span>
    </div>
    <div class="balance-legend">
      <span><span class="dot dot-teal"></span>Not returned · ${formatNumber(overview.not_returned_orders)} (${keptShare.toFixed(1)}%)</span>
      <span><span class="dot dot-coral"></span>Returned · ${formatNumber(overview.returned_orders)} (${overview.return_rate.toFixed(1)}%)</span>
    </div>`;
}

function renderKpis(model) {
  const { tp, fp, fn, tn } = model.confusion_matrix;
  const total = tp + fp + fn + tn;
  const aucMeter = Math.min(Math.max((model.roc_auc - 0.5) / 0.5, 0), 1) * 100;
  const cards = [
    {
      label: "Accuracy",
      value: model.accuracy,
      decimals: 1,
      suffix: "%",
      meter: model.accuracy,
      display: `${model.accuracy}%`,
      note: `Majority baseline ${model.baseline_accuracy.toFixed(1)}%`,
      definition: "Share of all predictions that were correct.",
      formula: `(${tp} + ${tn}) / ${formatNumber(total)}`,
    },
    {
      label: "Precision",
      value: model.precision,
      decimals: 1,
      suffix: "%",
      meter: model.precision,
      display: `${model.precision}%`,
      note: `${tp} of ${tp + fp} flagged orders were returned`,
      definition: "When the model flags an order as a return, how often it is right.",
      formula: `${tp} / (${tp} + ${fp})`,
    },
    {
      label: "Recall",
      value: model.recall,
      decimals: 1,
      suffix: "%",
      meter: model.recall,
      display: `${model.recall}%`,
      note: `${tp} of ${tp + fn} real returns caught`,
      definition: "Share of actual returns the model manages to catch.",
      formula: `${tp} / (${tp} + ${fn})`,
    },
    {
      label: "F1-Score",
      value: model.f1,
      decimals: 1,
      suffix: "%",
      meter: model.f1,
      display: `${model.f1}%`,
      note: "Balance of precision and recall",
      definition: "Harmonic mean of precision and recall, useful on imbalanced classes.",
      formula: "2 × P × R / (P + R)",
    },
    {
      label: "ROC-AUC",
      value: model.roc_auc,
      decimals: 3,
      suffix: "",
      meter: aucMeter,
      display: model.roc_auc.toFixed(3),
      wide: true,
      note: "0.5 is random guessing · 1.0 is a perfect ranking · meter spans 0.5 to 1.0",
      definition: "Chance that a randomly chosen returned order is scored higher than a randomly chosen kept one.",
      formula: "Area under the ROC curve",
    },
  ];

  const grid = document.getElementById("kpi-cards");
  grid.innerHTML = cards
    .map(
      (card) => `
      <div class="kpi${card.wide ? " kpi-wide" : ""}" role="button" tabindex="0" aria-pressed="false" aria-label="${card.label} ${card.display}. Press to flip for the formula.">
        <div class="kpi-inner">
          <div class="kpi-face kpi-front">
            <div class="kpi-top"><span>${card.label}</span><span class="kpi-flip-hint">↻ formula</span></div>
            <div class="kpi-value">${countHtml(card.value, card.decimals, card.suffix)}</div>
            <div>
              <div class="kpi-note">${card.note}</div>
              <div class="kpi-meter"><span data-width="${card.meter}%"></span></div>
            </div>
          </div>
          <div class="kpi-face kpi-back">
            <div>
              <h4>${card.label}</h4>
              <p>${card.definition}</p>
            </div>
            <div class="kpi-formula">${card.formula}</div>
          </div>
        </div>
      </div>`
    )
    .join("");

  grid.querySelectorAll(".kpi").forEach(setupKpiCard);
}

function renderMatrix(model) {
  const { tn, fp, fn, tp } = model.confusion_matrix;
  const peak = Math.max(tn, fp, fn, tp);
  const cell = (value, label, good) => {
    const strength = 0.14 + 0.4 * (value / peak);
    const color = good ? `rgba(15, 118, 110, ${strength})` : `rgba(228, 87, 46, ${strength})`;
    return `<div class="matrix-cell" style="background:${color}"><strong>${countHtml(value)}</strong><span>${label}</span></div>`;
  };

  document.getElementById("matrix-card").innerHTML = `
    <h3>Confusion matrix</h3>
    <div class="matrix">
      <div></div>
      <div class="matrix-label">Predicted<br>not returned</div>
      <div class="matrix-label">Predicted<br>returned</div>
      <div class="matrix-label">Actual<br>not returned</div>
      ${cell(tn, "true negatives", true)}
      ${cell(fp, "false positives", false)}
      <div class="matrix-label">Actual<br>returned</div>
      ${cell(fn, "false negatives", false)}
      ${cell(tp, "true positives", true)}
    </div>`;
}

function renderModelNote(model) {
  const belowBaseline = model.accuracy < model.baseline_accuracy;
  const parts = [
    `Evaluated on the newest ${formatNumber(model.test_size)} orders, which the model never saw during training.`,
    `ROC-AUC is ${model.roc_auc.toFixed(3)} (0.5 is random guessing), so the available features carry only a modest signal about returns.`,
  ];
  if (belowBaseline) {
    parts.push(
      `Accuracy sits below the ${model.baseline_accuracy.toFixed(1)}% majority baseline because the model uses balanced class weights to catch more real returns (recall ${model.recall.toFixed(1)}%) instead of defaulting to "not returned".`
    );
  }
  document.getElementById("model-note").textContent = parts.join(" ");
}

function renderAccordion(items) {
  const container = document.getElementById("accordion");
  container.style.setProperty("--acc-count", items.length);
  container.innerHTML = items
    .map(
      (item, index) => `
      <article class="acc-card${index === 0 ? " is-open" : ""}">
        <button class="acc-toggle" type="button" aria-expanded="${index === 0}" aria-controls="acc-panel-${index}">
          <span class="acc-num">${String(index + 1).padStart(2, "0")}</span>
          <span class="acc-title">${item.title}</span>
          <span class="acc-rail" aria-hidden="true">${item.title}</span>
        </button>
        <div class="acc-panel" id="acc-panel-${index}">
          <div class="acc-content">
            <ul>${item.points.map((point) => `<li>${point}</li>`).join("")}</ul>
          </div>
        </div>
      </article>`
    )
    .join("");

  const cards = [...container.querySelectorAll(".acc-card")];
  cards.forEach((card) => {
    card.querySelector(".acc-toggle").addEventListener("click", () => {
      cards.forEach((other) => {
        const open = other === card;
        other.classList.toggle("is-open", open);
        other.querySelector(".acc-toggle").setAttribute("aria-expanded", String(open));
      });
    });
  });
}

function setupInteractiveControls() {
  document.getElementById("overall-rate-label").textContent =
    `Overall rate ${state.data.overview.return_rate.toFixed(1)}%`;

  createTabs(document.getElementById("segment-tabs"), SEGMENT_TABS, state.segment, (key) => {
    state.segment = key;
    syncSegmentMeta();
    refreshSegmentChart();
  });

  createChips(document.getElementById("reason-chips"), Object.keys(state.data.return_reasons), state.reasonScope, (key) => {
    state.reasonScope = key;
    syncReasonMeta();
    refreshReasonChart();
  });

  createTabs(document.getElementById("importance-tabs"), IMPORTANCE_TABS, state.importance, (key) => {
    state.importance = key;
    syncImportanceMeta();
    refreshImportanceChart();
  });

  syncSegmentMeta();
  syncReasonMeta();
  syncImportanceMeta();
}

function registerRevealHandlers() {
  revealHandlers.patterns = () => {
    ensureChart("segment", buildSegmentChart);
    ensureChart("reason", buildReasonChart);
  };
  revealHandlers.importance = () => {
    ensureChart("importance", buildImportanceChart);
  };
}

async function loadData() {
  const response = await fetch(DATA_URL, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

async function init() {
  try {
    state.data = await loadData();
  } catch (error) {
    document.getElementById("load-error").hidden = false;
    console.error("Failed to load dashboard data:", error);
    return;
  }

  const { overview, model, methodology } = state.data;
  const chartsAvailable = typeof Chart !== "undefined";
  if (chartsAvailable) {
    configureChartDefaults();
  } else {
    document.getElementById("chart-error").hidden = false;
  }
  renderHero(overview, model);
  renderOverview(overview);
  renderKpis(model);
  renderMatrix(model);
  renderModelNote(model);
  renderAccordion(methodology);
  setupInteractiveControls();
  if (chartsAvailable) {
    registerRevealHandlers();
  }
  setupReveal();
}

document.addEventListener("DOMContentLoaded", init);