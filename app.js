const CONFIG = {
  Ls: 4,
  rightPadding: 20,
  extendMargin: 3,
  extendBy: 20,
  timeoutMs: 15000,
  yieldEvery: 128,
  minCell: 4,
  maxCell: 24,
  topPad: 28,
  leftPad: 56,
  tickColor: "#ddd",
  originColor: "#1a8f4b",
};

const COLORS = ["#ffffff", "#000000", "#ff2222", "#1665c1"];
const TASK_LABELS = {
  mod2c: "x(1+x%2)",
  mod4: "x%4",
  rounddiv3: "round(x/3)",
  plus1: "x+1",
  x2: "2x",
  sq: "x²",
};

const state = {
  genomes: [],
  tasks: [],
  selectedTask: null,
  selectedRun: null,
  running: false,
  lastTrajectory: null,
  lastX0: 0,
};

const el = {
  task: document.getElementById("task-select"),
  run: document.getElementById("run-select"),
  input: document.getElementById("input-value"),
  zoom: document.getElementById("zoom"),
  runButton: document.getElementById("run-button"),
  status: document.getElementById("status"),
  wrap: document.getElementById("wrap"),
  out: document.getElementById("out"),
  tooltip: document.getElementById("tooltip"),
  canvas: document.getElementById("cv"),
  program: document.getElementById("program-view"),
  rule: document.getElementById("rule-view"),
};

const ctx = el.canvas.getContext("2d");

function clampInput(value) {
  const n = Number.parseInt(value, 10);
  return Number.isFinite(n) && n >= 0 ? n : 0;
}

function currentCell() {
  const v = Number.parseInt(el.zoom.value, 10);
  return Math.min(CONFIG.maxCell, Math.max(CONFIG.minCell, v));
}

function setStatus(text) {
  el.status.textContent = text;
}

function selectedGenome() {
  return state.genomes.find(
    (item) => item.task === state.selectedTask && item.run === state.selectedRun,
  );
}

function genomesForTask(task) {
  return state.genomes
    .filter((item) => item.task === task)
    .sort((a, b) => a.run - b.run);
}

function populateTasks() {
  el.task.innerHTML = "";
  state.tasks.forEach((task) => {
    const option = document.createElement("option");
    option.value = task;
    option.textContent = TASK_LABELS[task] || task;
    el.task.appendChild(option);
  });
}

function populateRuns(task) {
  el.run.innerHTML = "";
  genomesForTask(task).forEach((item) => {
    const option = document.createElement("option");
    option.value = String(item.run);
    option.textContent = String(item.run).padStart(3, "0");
    el.run.appendChild(option);
  });
}

function enforceImmutables(rule) {
  const out = Uint8Array.from(rule);
  out[0] = 0;
  out[2] = 0;
  out[8] = 2;
  out[32] = 0;
  return out;
}

function buildEncoding(x) {
  const enc = new Uint8Array(x + 1);
  enc[x] = 2;
  return enc;
}

function buildInitialTape(program, enc) {
  let encLenUsed = enc.length;
  for (let i = enc.length - 1; i >= 0; i -= 1) {
    if (enc[i] !== 0) {
      encLenUsed = i + 1;
      break;
    }
  }

  const usableLen = program.length + CONFIG.Ls + encLenUsed + CONFIG.rightPadding;
  const tape = new Uint8Array(usableLen);
  const x0 = program.length + CONFIG.Ls;
  tape.set(program, 0);
  tape.set(enc, x0);
  return tape;
}

function countLiveCtrl(tape) {
  let live = 0;
  let ctrl = 0;
  for (let i = 0; i < tape.length; i += 1) {
    if (tape[i] !== 0) {
      live += 1;
      if (tape[i] === 3) {
        ctrl += 1;
      }
    }
  }
  return { live, ctrl };
}

function shouldHalt(tape) {
  const { live, ctrl } = countLiveCtrl(tape);
  return live > 0 && ctrl * 2 >= live;
}

function rightmostActive(tape) {
  for (let i = tape.length - 1; i >= 0; i -= 1) {
    if (tape[i] !== 0) {
      return i;
    }
  }
  return null;
}

function extendIfNeeded(tape) {
  const last = rightmostActive(tape);
  if (last == null) {
    return tape;
  }
  if ((tape.length - 1) - last > CONFIG.extendMargin) {
    return tape;
  }
  const extended = new Uint8Array(tape.length + CONFIG.extendBy);
  extended.set(tape, 0);
  return extended;
}

function stepOnce(rule, tape) {
  const next = new Uint8Array(tape.length);
  for (let i = 0; i < tape.length; i += 1) {
    const l = i === 0 ? 0 : tape[i - 1];
    const c = tape[i];
    const r = i === tape.length - 1 ? 0 : tape[i + 1];
    const idx = (l * 4 + c) * 4 + r;
    next[i] = rule[idx];
  }
  return next;
}

function decodePrediction(tape, x0) {
  for (let i = tape.length - 1; i >= x0; i -= 1) {
    if (tape[i] === 2) {
      return i - x0;
    }
  }
  return null;
}

function yieldToBrowser() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

async function runInference(genome, inputValue) {
  const x = clampInput(inputValue);
  const program = Uint8Array.from(genome.prog);
  const rule = enforceImmutables(genome.rule);
  const enc = buildEncoding(x);
  const x0 = program.length + CONFIG.Ls;

  let tape = buildInitialTape(program, enc);
  const trajectory = [tape.slice()];
  let nExtensions = 0;
  const start = performance.now();

  if (shouldHalt(tape)) {
    return {
      pred: decodePrediction(tape, x0),
      valid: decodePrediction(tape, x0) != null,
      halted: true,
      timedOut: false,
      haltTime: 0,
      nExtensions,
      finalWidth: tape.length,
      trajectory,
      x,
      x0,
    };
  }

  for (let t = 1; ; t += 1) {
    if (performance.now() - start > CONFIG.timeoutMs) {
      return {
        pred: null,
        valid: false,
        halted: false,
        timedOut: true,
        haltTime: null,
        nExtensions,
        finalWidth: tape.length,
        trajectory,
        x,
        x0,
      };
    }

    const maybeExtended = extendIfNeeded(tape);
    if (maybeExtended.length !== tape.length) {
      tape = maybeExtended;
      nExtensions += 1;
    }

    tape = stepOnce(rule, tape);
    trajectory.push(tape.slice());

    if (shouldHalt(tape)) {
      const pred = decodePrediction(tape, x0);
      return {
        pred,
        valid: pred != null,
        halted: true,
        timedOut: false,
        haltTime: t,
        nExtensions,
        finalWidth: tape.length,
        trajectory,
        x,
        x0,
      };
    }

    if (t % CONFIG.yieldEvery === 0) {
      await yieldToBrowser();
    }
  }
}

function niceStep(span, target) {
  const raw = Math.max(1, Math.ceil(span / Math.max(1, target)));
  const choices = [1, 2, 5, 10];
  let mag = 1;
  while (mag * 10 < raw) {
    mag *= 10;
  }
  for (const c of choices) {
    if (c * mag >= raw) {
      return c * mag;
    }
  }
  return 10 * mag;
}

function drawTrajectory() {
  const trace = state.lastTrajectory;
  if (!trace || trace.length === 0) {
    el.wrap.style.display = "none";
    return;
  }

  const cell = currentCell();
  const W = trace.reduce((m, row) => Math.max(m, row.length), 0);
  const H = trace.length;
  const x0 = state.lastX0;
  const topPad = CONFIG.topPad;
  const leftPad = CONFIG.leftPad;

  el.canvas.width = leftPad + W * cell;
  el.canvas.height = topPad + H * cell;

  ctx.fillStyle = "#fafafa";
  ctx.fillRect(0, 0, el.canvas.width, el.canvas.height);

  ctx.fillStyle = "#333";
  ctx.font = `${Math.max(10, cell - 1)}px monospace`;
  ctx.textBaseline = "top";

  for (let x = x0; x < W; x += 5) {
    const px = leftPad + x * cell;
    ctx.strokeStyle = CONFIG.tickColor;
    ctx.beginPath();
    ctx.moveTo(px, topPad);
    ctx.lineTo(px, el.canvas.height);
    ctx.stroke();
    ctx.fillText(String(x - x0), px + 2, 4);
  }

  const yStep = niceStep(Math.max(1, H - 1), 10);
  for (let y = 0; y < H; y += yStep) {
    const py = topPad + y * cell;
    ctx.strokeStyle = CONFIG.tickColor;
    ctx.beginPath();
    ctx.moveTo(leftPad, py);
    ctx.lineTo(el.canvas.width, py);
    ctx.stroke();
    ctx.fillText(String(y), 4, py + 2);
  }

  for (let y = 0; y < H; y += 1) {
    const row = trace[y];
    const py = topPad + y * cell;
    for (let x = 0; x < W; x += 1) {
      const value = x < row.length ? row[x] : 0;
      ctx.fillStyle = COLORS[value];
      ctx.fillRect(leftPad + x * cell, py, cell, cell);
    }
  }

  ctx.strokeStyle = "#ececec";
  ctx.lineWidth = 0.5;
  for (let x = 0; x <= W; x += 1) {
    const px = leftPad + x * cell;
    ctx.beginPath();
    ctx.moveTo(px, topPad);
    ctx.lineTo(px, topPad + H * cell);
    ctx.stroke();
  }
  for (let y = 0; y <= H; y += 1) {
    const py = topPad + y * cell;
    ctx.beginPath();
    ctx.moveTo(leftPad, py);
    ctx.lineTo(leftPad + W * cell, py);
    ctx.stroke();
  }
  ctx.lineWidth = 1;

  const originPx = leftPad + x0 * cell;
  ctx.strokeStyle = CONFIG.originColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(originPx, 0);
  ctx.lineTo(originPx, el.canvas.height);
  ctx.stroke();
  ctx.lineWidth = 1;

  ctx.strokeStyle = "#555";
  ctx.strokeRect(leftPad, topPad, W * cell, H * cell);

  el.wrap.style.display = "block";
}

function renderSelection() {
  const genome = selectedGenome();
  if (!genome) {
    return;
  }

  const input = clampInput(el.input.value);
  el.input.value = String(input);
  el.program.textContent = JSON.stringify(genome.prog);
  el.rule.textContent = JSON.stringify(genome.rule);
  el.out.textContent =
`task       : ${TASK_LABELS[genome.task] || genome.task}
input      : ${input}`;
}

function syncSelection() {
  state.selectedTask = el.task.value;
  state.selectedRun = Number.parseInt(el.run.value, 10);
  state.lastTrajectory = null;
  state.lastX0 = 0;
  renderSelection();
  el.wrap.style.display = "none";
  setStatus("ready");
}

function updateTooltip(event) {
  const trace = state.lastTrajectory;
  if (!trace || trace.length === 0) {
    el.tooltip.style.display = "none";
    return;
  }

  const rect = el.canvas.getBoundingClientRect();
  const cell = currentCell();
  const x = Math.floor((event.clientX - rect.left - CONFIG.leftPad) / cell);
  const y = Math.floor((event.clientY - rect.top - CONFIG.topPad) / cell);
  const W = trace.reduce((m, row) => Math.max(m, row.length), 0);
  const H = trace.length;

  if (x < 0 || y < 0 || x >= W || y >= H) {
    el.tooltip.style.display = "none";
    return;
  }

  const row = trace[y];
  const value = x < row.length ? row[x] : 0;
  el.tooltip.textContent = `x ${x - state.lastX0}, t ${y}, v ${value}`;
  el.tooltip.style.left = `${event.clientX + 12}px`;
  el.tooltip.style.top = `${event.clientY + 12}px`;
  el.tooltip.style.display = "block";
}

function loadGenomes() {
  if (!Array.isArray(window.EM43_GENOMES) || window.EM43_GENOMES.length === 0) {
    throw new Error("Genome bank missing.");
  }

  state.genomes = window.EM43_GENOMES;
  state.tasks = [...new Set(state.genomes.map((g) => g.task))];

  populateTasks();
  state.selectedTask = state.tasks[0];
  el.task.value = state.selectedTask;

  populateRuns(state.selectedTask);
  state.selectedRun = Number.parseInt(el.run.value, 10);
  renderSelection();
}

el.task.addEventListener("change", () => {
  populateRuns(el.task.value);
  syncSelection();
});

el.run.addEventListener("change", syncSelection);
el.input.addEventListener("input", renderSelection);
el.zoom.addEventListener("input", drawTrajectory);
el.canvas.addEventListener("mousemove", updateTooltip);
el.canvas.addEventListener("mouseout", () => {
  el.tooltip.style.display = "none";
});

el.runButton.addEventListener("click", async () => {
  if (state.running) {
    return;
  }

  const genome = selectedGenome();
  if (!genome) {
    return;
  }

  state.running = true;
  setStatus("running");
  el.tooltip.style.display = "none";

  try {
    const result = await runInference(genome, el.input.value);
    state.lastTrajectory = result.trajectory;
    state.lastX0 = result.x0;
    drawTrajectory();

    el.out.textContent =
`task       : ${TASK_LABELS[genome.task] || genome.task}
input      : ${result.x}
pred       : ${result.pred == null ? "NA" : result.pred}
steps      : ${result.trajectory.length}
width      : ${result.finalWidth}`;

    if (result.timedOut) {
      setStatus("timeout");
    } else if (result.halted) {
      setStatus("done");
    } else {
      setStatus("stopped");
    }
  } catch (error) {
    console.error(error);
    setStatus("error");
    el.out.textContent = error.message;
  } finally {
    state.running = false;
  }
});

try {
  loadGenomes();
  setStatus("ready");
} catch (error) {
  console.error(error);
  setStatus("error");
  el.out.textContent = error.message;
}
