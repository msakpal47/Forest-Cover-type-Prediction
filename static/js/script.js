const BASE_COLUMNS = Array.isArray(window.__BASE_COLUMNS__) ? window.__BASE_COLUMNS__ : [];

function el(id) {
  return document.getElementById(id);
}

function setBadge(state, text) {
  const badge = el("statusBadge");
  badge.textContent = text;
  badge.className = `badge ${state}`;
}

function groupColumns(cols) {
  const continuous = [];
  const wilderness = [];
  const soil = [];
  for (const c of cols) {
    if (c.startsWith("Wilderness_Area_")) wilderness.push(c);
    else if (c.startsWith("Soil_Type_")) soil.push(c);
    else continuous.push(c);
  }
  return { continuous, wilderness, soil };
}

function makeNumberField(name, placeholder = "") {
  const wrap = document.createElement("div");
  wrap.className = "field";

  const label = document.createElement("div");
  label.className = "field__label";
  label.textContent = name;

  const inputWrap = document.createElement("div");
  inputWrap.className = "field__input";

  const input = document.createElement("input");
  input.className = "input";
  input.type = "number";
  input.step = "any";
  input.placeholder = placeholder;
  input.setAttribute("data-key", name);

  inputWrap.appendChild(input);
  wrap.appendChild(label);
  wrap.appendChild(inputWrap);
  return wrap;
}

function makeCheckboxField(name) {
  const wrap = document.createElement("label");
  wrap.className = "field check";

  const input = document.createElement("input");
  input.type = "checkbox";
  input.setAttribute("data-key", name);

  const text = document.createElement("div");
  text.className = "field__label";
  text.textContent = name;

  wrap.appendChild(input);
  wrap.appendChild(text);
  return wrap;
}

function setActiveTab(tabName) {
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".panel");
  tabs.forEach((t) => t.classList.toggle("tab--active", t.getAttribute("data-tab") === tabName));
  panels.forEach((p) => p.classList.toggle("panel--active", p.getAttribute("data-panel") === tabName));
}

function attachTabs() {
  const tabs = document.querySelectorAll(".tab");
  tabs.forEach((t) => {
    t.addEventListener("click", () => setActiveTab(t.getAttribute("data-tab")));
  });
}

function fillExample() {
  const defaults = {
    Elevation: 2800,
    Aspect: 160,
    Slope: 12,
    Horizontal_Distance_To_Hydrology: 240,
    Vertical_Distance_To_Hydrology: 30,
    Horizontal_Distance_To_Roadways: 800,
    Hillshade_9am: 220,
    Hillshade_Noon: 230,
    Hillshade_3pm: 180,
    Horizontal_Distance_To_Fire_Points: 1200,
  };

  for (const k of Object.keys(defaults)) {
    const input = document.querySelector(`[data-key="${CSS.escape(k)}"]`);
    if (input && input.type === "number") input.value = String(defaults[k]);
  }

  const wilderness = ["Wilderness_Area_0", "Wilderness_Area_1", "Wilderness_Area_2", "Wilderness_Area_3"];
  wilderness.forEach((k, i) => {
    const input = document.querySelector(`[data-key="${CSS.escape(k)}"]`);
    if (input && input.type === "checkbox") input.checked = i === 1;
  });

  const soil = "Soil_Type_10";
  const soilInput = document.querySelector(`[data-key="${CSS.escape(soil)}"]`);
  if (soilInput && soilInput.type === "checkbox") soilInput.checked = true;
}

function resetForm() {
  el("predictForm").reset();
  el("resultValue").textContent = "—";
  el("resultMeta").textContent = "";
}

function collectRow() {
  const row = {};
  const inputs = document.querySelectorAll("[data-key]");
  inputs.forEach((inp) => {
    const key = inp.getAttribute("data-key");
    if (inp.type === "checkbox") row[key] = inp.checked ? 1 : 0;
    else row[key] = inp.value === "" ? 0 : Number(inp.value);
  });
  return row;
}

async function fetchMetadata() {
  const res = await fetch("/api/metadata");
  if (!res.ok) throw new Error("Failed to load metadata");
  return await res.json();
}

async function predict(row) {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(row),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = data && data.error ? data.error : `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

function renderFields(cols) {
  const { continuous, wilderness, soil } = groupColumns(cols);

  const continuousRoot = el("continuousFields");
  const wildernessRoot = el("wildernessFields");
  const soilRoot = el("soilFields");
  continuousRoot.innerHTML = "";
  wildernessRoot.innerHTML = "";
  soilRoot.innerHTML = "";

  continuous.forEach((c) => continuousRoot.appendChild(makeNumberField(c)));
  wilderness.forEach((c) => wildernessRoot.appendChild(makeCheckboxField(c)));
  soil.forEach((c) => soilRoot.appendChild(makeCheckboxField(c)));
}

function renderMeta(meta) {
  el("acc").textContent = typeof meta.accuracy === "number" ? meta.accuracy.toFixed(4) : "—";
  el("f1").textContent = typeof meta.macro_f1 === "number" ? meta.macro_f1.toFixed(4) : "—";

  el("modelFile").textContent = meta.model_available ? "models/model.pkl" : "missing (placeholder used)";
  el("metadataFile").textContent = meta.metadata_available ? "models/metadata.json" : "missing";

  if (meta.model_available) setBadge("badge--ok", "Model loaded");
  else setBadge("badge--warn", "Model missing (placeholder)");
}

async function main() {
  attachTabs();

  el("fillExample").addEventListener("click", fillExample);
  el("resetForm").addEventListener("click", resetForm);

  setBadge("badge--loading", "Loading…");

  let meta;
  try {
    meta = await fetchMetadata();
  } catch (e) {
    setBadge("badge--warn", "Metadata error");
    el("resultMeta").textContent = String(e && e.message ? e.message : e);
    renderFields(BASE_COLUMNS);
    return;
  }

  renderFields(Array.isArray(meta.base_columns) && meta.base_columns.length ? meta.base_columns : BASE_COLUMNS);
  renderMeta(meta);

  el("predictForm").addEventListener("submit", async (evt) => {
    evt.preventDefault();
    const btn = el("predictBtn");
    btn.disabled = true;
    el("resultMeta").textContent = "Predicting…";
    el("resultValue").textContent = "—";

    try {
      const row = collectRow();
      const out = await predict(row);
      const pred = Array.isArray(out.predictions) ? out.predictions[0] : null;
      el("resultValue").textContent = pred == null ? "—" : String(pred);
      el("resultMeta").textContent = out.model_available ? "Prediction from model.pkl" : "Prediction from placeholder (add model.pkl)";
    } catch (e) {
      el("resultMeta").textContent = String(e && e.message ? e.message : e);
    } finally {
      btn.disabled = false;
    }
  });
}

main();
