const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d", { alpha: false, desynchronized: true });

const controls = {
  resolution: document.getElementById("resolution"),
  timeStep: document.getElementById("timeStep"),
  viscosity: document.getElementById("viscosity"),
  diffusion: document.getElementById("diffusion"),
  buoyancy: document.getElementById("buoyancy"),
  vorticity: document.getElementById("vorticity"),
  smokeDecay: document.getElementById("smokeDecay"),
  tempDecay: document.getElementById("tempDecay"),
  emission: document.getElementById("emission"),
  wind: document.getElementById("wind"),
  iterations: document.getElementById("iterations"),
  toggle: document.getElementById("toggle"),
  reset: document.getElementById("reset"),
  ignite: document.getElementById("ignite"),
};

const outputs = {
  timeStep: document.getElementById("timeStepVal"),
  viscosity: document.getElementById("viscosityVal"),
  diffusion: document.getElementById("diffusionVal"),
  buoyancy: document.getElementById("buoyancyVal"),
  vorticity: document.getElementById("vorticityVal"),
  smokeDecay: document.getElementById("smokeDecayVal"),
  tempDecay: document.getElementById("tempDecayVal"),
  emission: document.getElementById("emissionVal"),
  wind: document.getElementById("windVal"),
  iterations: document.getElementById("iterationsVal"),
};

function clamp(value, lo, hi) {
  return Math.max(lo, Math.min(hi, value));
}

class FluidSim {
  constructor(cols, rows) {
    this.cols = cols;
    this.rows = rows;
    this.size = (cols + 2) * (rows + 2);
    this.maxDim = Math.max(cols, rows);

    this.u = new Float32Array(this.size);
    this.v = new Float32Array(this.size);
    this.uPrev = new Float32Array(this.size);
    this.vPrev = new Float32Array(this.size);

    this.density = new Float32Array(this.size);
    this.densityPrev = new Float32Array(this.size);
    this.temperature = new Float32Array(this.size);
    this.temperaturePrev = new Float32Array(this.size);

    this.pressure = new Float32Array(this.size);
    this.divergence = new Float32Array(this.size);
    this.curl = new Float32Array(this.size);
  }

  idx(i, j) {
    return i + (this.cols + 2) * j;
  }

  clear() {
    this.u.fill(0);
    this.v.fill(0);
    this.uPrev.fill(0);
    this.vPrev.fill(0);
    this.density.fill(0);
    this.densityPrev.fill(0);
    this.temperature.fill(0);
    this.temperaturePrev.fill(0);
    this.pressure.fill(0);
    this.divergence.fill(0);
    this.curl.fill(0);
  }

  addSource(target, source, dt) {
    for (let i = 0; i < this.size; i += 1) {
      target[i] += source[i] * dt;
    }
  }

  setBoundary(type, field) {
    const cols = this.cols;
    const rows = this.rows;

    for (let i = 1; i <= cols; i += 1) {
      field[this.idx(i, 0)] = type === 2 ? -field[this.idx(i, 1)] : field[this.idx(i, 1)];
      field[this.idx(i, rows + 1)] = type === 2 ? -field[this.idx(i, rows)] : field[this.idx(i, rows)];
    }

    for (let j = 1; j <= rows; j += 1) {
      field[this.idx(0, j)] = type === 1 ? -field[this.idx(1, j)] : field[this.idx(1, j)];
      field[this.idx(cols + 1, j)] = type === 1 ? -field[this.idx(cols, j)] : field[this.idx(cols, j)];
    }

    field[this.idx(0, 0)] = 0.5 * (field[this.idx(1, 0)] + field[this.idx(0, 1)]);
    field[this.idx(0, rows + 1)] = 0.5 * (field[this.idx(1, rows + 1)] + field[this.idx(0, rows)]);
    field[this.idx(cols + 1, 0)] = 0.5 * (field[this.idx(cols, 0)] + field[this.idx(cols + 1, 1)]);
    field[this.idx(cols + 1, rows + 1)] =
      0.5 * (field[this.idx(cols, rows + 1)] + field[this.idx(cols + 1, rows)]);
  }

  linSolve(type, field, prevField, a, c, iterations) {
    const cols = this.cols;
    const rows = this.rows;
    const cInv = 1 / c;

    for (let k = 0; k < iterations; k += 1) {
      for (let j = 1; j <= rows; j += 1) {
        for (let i = 1; i <= cols; i += 1) {
          field[this.idx(i, j)] =
            (prevField[this.idx(i, j)] +
              a *
                (field[this.idx(i - 1, j)] +
                  field[this.idx(i + 1, j)] +
                  field[this.idx(i, j - 1)] +
                  field[this.idx(i, j + 1)])) *
            cInv;
        }
      }
      this.setBoundary(type, field);
    }
  }

  diffuse(type, field, prevField, amount, dt, iterations) {
    const a = dt * amount * this.maxDim * this.maxDim;
    this.linSolve(type, field, prevField, a, 1 + 4 * a, iterations);
  }

  advect(type, field, prevField, u, v, dt) {
    const cols = this.cols;
    const rows = this.rows;
    const dtX = dt * cols;
    const dtY = dt * rows;

    for (let j = 1; j <= rows; j += 1) {
      for (let i = 1; i <= cols; i += 1) {
        let x = i - dtX * u[this.idx(i, j)];
        let y = j - dtY * v[this.idx(i, j)];

        x = clamp(x, 0.5, cols + 0.5);
        y = clamp(y, 0.5, rows + 0.5);

        const i0 = Math.floor(x);
        const i1 = i0 + 1;
        const j0 = Math.floor(y);
        const j1 = j0 + 1;
        const s1 = x - i0;
        const s0 = 1 - s1;
        const t1 = y - j0;
        const t0 = 1 - t1;

        field[this.idx(i, j)] =
          s0 * (t0 * prevField[this.idx(i0, j0)] + t1 * prevField[this.idx(i0, j1)]) +
          s1 * (t0 * prevField[this.idx(i1, j0)] + t1 * prevField[this.idx(i1, j1)]);
      }
    }

    this.setBoundary(type, field);
  }

  project(u, v, pressure, divergence, iterations) {
    const cols = this.cols;
    const rows = this.rows;
    const scale = this.maxDim;

    for (let j = 1; j <= rows; j += 1) {
      for (let i = 1; i <= cols; i += 1) {
        divergence[this.idx(i, j)] =
          (-0.5 *
            (u[this.idx(i + 1, j)] -
              u[this.idx(i - 1, j)] +
              v[this.idx(i, j + 1)] -
              v[this.idx(i, j - 1)])) /
          scale;
        pressure[this.idx(i, j)] = 0;
      }
    }

    this.setBoundary(0, divergence);
    this.setBoundary(0, pressure);
    this.linSolve(0, pressure, divergence, 1, 4, iterations);

    for (let j = 1; j <= rows; j += 1) {
      for (let i = 1; i <= cols; i += 1) {
        u[this.idx(i, j)] -= 0.5 * scale * (pressure[this.idx(i + 1, j)] - pressure[this.idx(i - 1, j)]);
        v[this.idx(i, j)] -= 0.5 * scale * (pressure[this.idx(i, j + 1)] - pressure[this.idx(i, j - 1)]);
      }
    }

    this.setBoundary(1, u);
    this.setBoundary(2, v);
  }

  applyBuoyancy(dt, buoyancy) {
    const cols = this.cols;
    const rows = this.rows;
    for (let j = 1; j <= rows; j += 1) {
      for (let i = 1; i <= cols; i += 1) {
        const index = this.idx(i, j);
        const temperature = this.temperature[index];
        const smoke = this.density[index];
        const forceY = -buoyancy * temperature + 0.08 * smoke;
        this.v[index] += forceY * dt;
      }
    }
    this.setBoundary(2, this.v);
  }

  applyVorticity(dt, epsilon) {
    const cols = this.cols;
    const rows = this.rows;

    for (let j = 1; j <= rows; j += 1) {
      for (let i = 1; i <= cols; i += 1) {
        const dvdx = 0.5 * (this.v[this.idx(i + 1, j)] - this.v[this.idx(i - 1, j)]);
        const dudy = 0.5 * (this.u[this.idx(i, j + 1)] - this.u[this.idx(i, j - 1)]);
        this.curl[this.idx(i, j)] = dvdx - dudy;
      }
    }

    for (let j = 2; j < rows; j += 1) {
      for (let i = 2; i < cols; i += 1) {
        const index = this.idx(i, j);
        const left = Math.abs(this.curl[this.idx(i - 1, j)]);
        const right = Math.abs(this.curl[this.idx(i + 1, j)]);
        const down = Math.abs(this.curl[this.idx(i, j - 1)]);
        const up = Math.abs(this.curl[this.idx(i, j + 1)]);

        let gradX = 0.5 * (right - left);
        let gradY = 0.5 * (up - down);
        const gradLen = Math.hypot(gradX, gradY) + 1e-5;
        gradX /= gradLen;
        gradY /= gradLen;

        const force = this.curl[index] * epsilon;
        this.u[index] += gradY * force * dt;
        this.v[index] -= gradX * force * dt;
      }
    }

    this.setBoundary(1, this.u);
    this.setBoundary(2, this.v);
  }

  decay(field, rate, dt) {
    const factor = Math.max(0, 1 - rate * dt);
    for (let i = 0; i < this.size; i += 1) {
      field[i] *= factor;
    }
  }

  addImpulseNormalized(nx, ny, impulse) {
    const cx = clamp(nx, 0, 1) * this.cols + 1;
    const cy = clamp(ny, 0, 1) * this.rows + 1;
    const radius = clamp(impulse.radius ?? 0.035, 0.005, 0.25) * this.maxDim;
    const radiusSq = radius * radius;
    const iMin = Math.max(1, Math.floor(cx - radius - 1));
    const iMax = Math.min(this.cols, Math.ceil(cx + radius + 1));
    const jMin = Math.max(1, Math.floor(cy - radius - 1));
    const jMax = Math.min(this.rows, Math.ceil(cy + radius + 1));

    const smoke = impulse.density ?? 0;
    const heat = impulse.temperature ?? 0;
    const velX = impulse.u ?? 0;
    const velY = impulse.v ?? 0;

    for (let j = jMin; j <= jMax; j += 1) {
      for (let i = iMin; i <= iMax; i += 1) {
        const dx = i - cx;
        const dy = j - cy;
        const distSq = dx * dx + dy * dy;
        if (distSq > radiusSq) {
          continue;
        }

        const influence = Math.exp(-distSq / (radiusSq * 0.5));
        const index = this.idx(i, j);
        this.densityPrev[index] += smoke * influence;
        this.temperaturePrev[index] += heat * influence;
        this.uPrev[index] += velX * influence;
        this.vPrev[index] += velY * influence;
      }
    }
  }

  addUniformWind(force) {
    const cols = this.cols;
    const rows = this.rows;
    for (let j = 1; j <= rows; j += 1) {
      for (let i = 1; i <= cols; i += 1) {
        this.uPrev[this.idx(i, j)] += force;
      }
    }
  }

  sampleField(field, nx, ny) {
    const cols = this.cols;
    const rows = this.rows;
    const x = clamp(nx, 0, 1) * cols + 1;
    const y = clamp(ny, 0, 1) * rows + 1;
    const i0 = clamp(Math.floor(x), 1, cols);
    const i1 = clamp(i0 + 1, 1, cols);
    const j0 = clamp(Math.floor(y), 1, rows);
    const j1 = clamp(j0 + 1, 1, rows);
    const sx = x - i0;
    const sy = y - j0;

    return (
      (1 - sx) * ((1 - sy) * field[this.idx(i0, j0)] + sy * field[this.idx(i0, j1)]) +
      sx * ((1 - sy) * field[this.idx(i1, j0)] + sy * field[this.idx(i1, j1)])
    );
  }

  sampleVelocity(nx, ny) {
    return {
      x: this.sampleField(this.u, nx, ny),
      y: this.sampleField(this.v, nx, ny),
    };
  }

  step(dt, params) {
    const iterations = params.iterations;

    this.addSource(this.u, this.uPrev, dt);
    this.addSource(this.v, this.vPrev, dt);

    [this.uPrev, this.u] = [this.u, this.uPrev];
    this.diffuse(1, this.u, this.uPrev, params.viscosity, dt, iterations);
    [this.vPrev, this.v] = [this.v, this.vPrev];
    this.diffuse(2, this.v, this.vPrev, params.viscosity, dt, iterations);
    this.project(this.u, this.v, this.pressure, this.divergence, iterations);

    [this.uPrev, this.u] = [this.u, this.uPrev];
    [this.vPrev, this.v] = [this.v, this.vPrev];
    this.advect(1, this.u, this.uPrev, this.uPrev, this.vPrev, dt);
    this.advect(2, this.v, this.vPrev, this.uPrev, this.vPrev, dt);
    this.project(this.u, this.v, this.pressure, this.divergence, iterations);

    this.applyBuoyancy(dt, params.buoyancy);
    this.applyVorticity(dt, params.vorticity);
    this.project(this.u, this.v, this.pressure, this.divergence, iterations);

    this.addSource(this.density, this.densityPrev, dt);
    [this.densityPrev, this.density] = [this.density, this.densityPrev];
    this.diffuse(0, this.density, this.densityPrev, params.diffusion, dt, iterations);
    [this.densityPrev, this.density] = [this.density, this.densityPrev];
    this.advect(0, this.density, this.densityPrev, this.u, this.v, dt);
    this.decay(this.density, params.smokeDecay, dt);

    this.addSource(this.temperature, this.temperaturePrev, dt);
    [this.temperaturePrev, this.temperature] = [this.temperature, this.temperaturePrev];
    this.diffuse(0, this.temperature, this.temperaturePrev, params.diffusion * 0.8, dt, iterations);
    [this.temperaturePrev, this.temperature] = [this.temperature, this.temperaturePrev];
    this.advect(0, this.temperature, this.temperaturePrev, this.u, this.v, dt);
    this.decay(this.temperature, params.tempDecay, dt);

    this.uPrev.fill(0);
    this.vPrev.fill(0);
    this.densityPrev.fill(0);
    this.temperaturePrev.fill(0);
  }
}

class TracerField {
  constructor(count) {
    this.count = count;
    this.x = new Float32Array(count);
    this.y = new Float32Array(count);
    this.prevX = new Float32Array(count);
    this.prevY = new Float32Array(count);
    this.reset();
  }

  reset() {
    for (let i = 0; i < this.count; i += 1) {
      this.x[i] = Math.random();
      this.y[i] = Math.random();
      this.prevX[i] = this.x[i];
      this.prevY[i] = this.y[i];
    }
  }

  step(sim, dt) {
    for (let i = 0; i < this.count; i += 1) {
      this.prevX[i] = this.x[i];
      this.prevY[i] = this.y[i];

      const vel = sim.sampleVelocity(this.x[i], this.y[i]);
      this.x[i] += vel.x * dt * 0.85;
      this.y[i] += vel.y * dt * 0.85;

      if (this.x[i] < 0 || this.x[i] > 1 || this.y[i] < 0 || this.y[i] > 1) {
        this.x[i] = Math.random();
        this.y[i] = 0.94 + 0.05 * Math.random();
        this.prevX[i] = this.x[i];
        this.prevY[i] = this.y[i];
      }
    }
  }
}

let fluid;
let tracers;
let offscreen;
let offCtx;
let pixelData;

let running = true;
let lastFrame = performance.now();
let simTime = 0;

let pointerDown = false;
let pointerPrevX = 0;
let pointerPrevY = 0;

function updateOutputValues() {
  outputs.timeStep.value = Number(controls.timeStep.value).toFixed(3);
  outputs.viscosity.value = Number(controls.viscosity.value).toFixed(5);
  outputs.diffusion.value = Number(controls.diffusion.value).toFixed(5);
  outputs.buoyancy.value = Number(controls.buoyancy.value).toFixed(1);
  outputs.vorticity.value = Number(controls.vorticity.value).toFixed(0);
  outputs.smokeDecay.value = Number(controls.smokeDecay.value).toFixed(2);
  outputs.tempDecay.value = Number(controls.tempDecay.value).toFixed(2);
  outputs.emission.value = Number(controls.emission.value).toFixed(0);
  outputs.wind.value = Number(controls.wind.value).toFixed(2);
  outputs.iterations.value = Number(controls.iterations.value).toFixed(0);
}

function readParams() {
  return {
    dt: Number(controls.timeStep.value),
    viscosity: Number(controls.viscosity.value),
    diffusion: Number(controls.diffusion.value),
    buoyancy: Number(controls.buoyancy.value),
    vorticity: Number(controls.vorticity.value),
    smokeDecay: Number(controls.smokeDecay.value),
    tempDecay: Number(controls.tempDecay.value),
    emission: Number(controls.emission.value),
    wind: Number(controls.wind.value),
    iterations: Number(controls.iterations.value),
  };
}

function fitCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
}

function rebuildSimulation() {
  const longAxis = Number(controls.resolution.value);
  const aspect = canvas.width / canvas.height || 1;
  let cols = longAxis;
  let rows = Math.max(42, Math.round(longAxis / aspect));

  if (aspect < 1) {
    rows = longAxis;
    cols = Math.max(42, Math.round(longAxis * aspect));
  }

  fluid = new FluidSim(cols, rows);
  tracers = new TracerField(Math.max(1200, Math.round(cols * rows * 0.1)));

  offscreen = document.createElement("canvas");
  offscreen.width = cols;
  offscreen.height = rows;
  offCtx = offscreen.getContext("2d", { alpha: true });
  pixelData = offCtx.createImageData(cols, rows);
}

function emitBasePlumes(t, params) {
  const intensity = params.emission;
  const wind = params.wind;
  const wobble = 0.18 * Math.sin(t * 0.22);
  const coreX = 0.5 + wobble;

  fluid.addImpulseNormalized(coreX, 0.92, {
    density: intensity,
    temperature: intensity * 1.45,
    u: wind * 0.6,
    v: -2.9,
    radius: 0.048,
  });

  fluid.addImpulseNormalized(0.23, 0.89, {
    density: intensity * 0.65,
    temperature: intensity * 0.95,
    u: 0.85 + wind * 0.5,
    v: -1.95,
    radius: 0.038,
  });

  fluid.addImpulseNormalized(0.77, 0.89, {
    density: intensity * 0.65,
    temperature: intensity * 0.95,
    u: -0.85 + wind * 0.5,
    v: -1.95,
    radius: 0.038,
  });
}

function igniteBurst() {
  const emission = Number(controls.emission.value);
  for (let k = 0; k < 7; k += 1) {
    fluid.addImpulseNormalized(0.5 + (Math.random() - 0.5) * 0.12, 0.9, {
      density: emission * 1.5,
      temperature: emission * 2.25,
      u: (Math.random() - 0.5) * 1.2,
      v: -3.8 - Math.random() * 1.4,
      radius: 0.03 + Math.random() * 0.018,
    });
  }
}

function applyPointerImpulse(x, y, dx, dy) {
  const rect = canvas.getBoundingClientRect();
  const nx = (x - rect.left) / rect.width;
  const ny = (y - rect.top) / rect.height;
  const vx = (dx / rect.width) * 25;
  const vy = (dy / rect.height) * 25;
  const emission = Number(controls.emission.value);

  fluid.addImpulseNormalized(nx, ny, {
    density: emission * 0.95,
    temperature: emission * 1.35,
    u: vx,
    v: vy,
    radius: 0.04,
  });
}

function renderFluid(params) {
  const cols = fluid.cols;
  const rows = fluid.rows;
  const pixels = pixelData.data;

  let ptr = 0;
  for (let j = 1; j <= rows; j += 1) {
    for (let i = 1; i <= cols; i += 1) {
      const index = fluid.idx(i, j);
      const smoke = 1 - Math.exp(-fluid.density[index] * 0.03);
      const heat = 1 - Math.exp(-Math.max(0, fluid.temperature[index]) * 0.035);
      const speed = Math.hypot(fluid.u[index], fluid.v[index]);
      const turbulence = clamp(speed * 0.3, 0, 1);

      const r = clamp(10 + 245 * heat + 75 * smoke, 0, 255);
      const g = clamp(18 + 155 * heat + 115 * smoke, 0, 255);
      const b = clamp(30 + 190 * smoke + 70 * turbulence, 0, 255);
      const a = clamp((0.86 * smoke + 0.38 * heat) * 255, 0, 255);

      pixels[ptr] = r;
      pixels[ptr + 1] = g;
      pixels[ptr + 2] = b;
      pixels[ptr + 3] = a;
      ptr += 4;
    }
  }

  offCtx.putImageData(pixelData, 0, 0);

  const w = canvas.width;
  const h = canvas.height;

  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "#071120");
  bg.addColorStop(0.5, "#0c1f36");
  bg.addColorStop(1, "#050b14");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  ctx.globalAlpha = 1;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(offscreen, 0, 0, w, h);

  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = clamp(0.65 + params.vorticity / 160, 0.3, 0.96);
  ctx.strokeStyle = "rgba(161, 224, 255, 0.26)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let p = 0; p < tracers.count; p += 1) {
    const x0 = tracers.prevX[p] * w;
    const y0 = tracers.prevY[p] * h;
    const x1 = tracers.x[p] * w;
    const y1 = tracers.y[p] * h;
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
  }
  ctx.stroke();

  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
}

function animate(now) {
  const realDt = Math.min(0.05, (now - lastFrame) / 1000);
  lastFrame = now;
  const params = readParams();

  if (running) {
    const steps = Math.max(1, Math.round(realDt / params.dt));
    const subDt = realDt / steps;
    for (let k = 0; k < steps; k += 1) {
      simTime += subDt;
      emitBasePlumes(simTime, params);
      fluid.addUniformWind(params.wind * 0.0025);
      fluid.step(subDt, params);
      tracers.step(fluid, subDt);
    }
  }

  renderFluid(params);
  requestAnimationFrame(animate);
}

function attachControls() {
  const sliders = [
    controls.timeStep,
    controls.viscosity,
    controls.diffusion,
    controls.buoyancy,
    controls.vorticity,
    controls.smokeDecay,
    controls.tempDecay,
    controls.emission,
    controls.wind,
    controls.iterations,
  ];

  for (const slider of sliders) {
    slider.addEventListener("input", updateOutputValues);
  }

  controls.resolution.addEventListener("change", () => {
    rebuildSimulation();
  });

  controls.toggle.addEventListener("click", () => {
    running = !running;
    controls.toggle.textContent = running ? "Pause" : "Resume";
  });

  controls.reset.addEventListener("click", () => {
    rebuildSimulation();
  });

  controls.ignite.addEventListener("click", () => {
    igniteBurst();
  });
}

function attachPointerInput() {
  canvas.addEventListener("pointerdown", (event) => {
    pointerDown = true;
    pointerPrevX = event.clientX;
    pointerPrevY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
    applyPointerImpulse(event.clientX, event.clientY, 0, 0);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!pointerDown) {
      return;
    }
    const dx = event.clientX - pointerPrevX;
    const dy = event.clientY - pointerPrevY;
    applyPointerImpulse(event.clientX, event.clientY, dx, dy);
    pointerPrevX = event.clientX;
    pointerPrevY = event.clientY;
  });

  const release = (event) => {
    pointerDown = false;
    if (event.pointerId !== undefined && canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", () => {
    pointerDown = false;
  });
}

function boot() {
  fitCanvas();
  rebuildSimulation();
  updateOutputValues();
  attachControls();
  attachPointerInput();

  window.addEventListener("resize", () => {
    fitCanvas();
    rebuildSimulation();
  });

  requestAnimationFrame(animate);
}

boot();
