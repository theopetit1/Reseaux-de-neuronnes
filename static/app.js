const CLASSES_WANG = [
  "Afrique",
  "Plages",
  "Monuments",
  "Bus",
  "Dinosaures",
  "Éléphants",
  "Fleurs",
  "Chevaux",
  "Montagnes",
  "Plats",
];

const MODEL_TFLITE_URL = "./static/model_wang_quant.tflite";
const CACHE_NAME = "neurovision-wang-v2";

const form = document.getElementById("upload-form");
const fileInput = document.getElementById("image-input");
const previewWrapper = document.getElementById("preview-wrapper");
const previewImg = document.getElementById("preview-img");
const previewCaption = document.getElementById("preview-caption");
const submitBtn = document.getElementById("submit-btn");
const resultBox = document.getElementById("result-box");
const sampleButtons = document.querySelectorAll(".photo-frame[data-sample]");

let currentObjectUrl = null;
let selectedBlob = null;
let selectedName = "";
let tfliteModelPromise = null;
let backendMode = null; // "flask" ou "browser"

function showStatusMessage(text) {
  resultBox.hidden = false;
  resultBox.replaceChildren();
  const p = document.createElement("p");
  p.textContent = text;
  resultBox.appendChild(p);
}

function showErrorMessage(text) {
  resultBox.hidden = false;
  resultBox.replaceChildren();
  const p = document.createElement("p");
  p.className = "error-text";
  p.textContent = text;
  resultBox.appendChild(p);
}

function renderResult(data, engineLabel) {
  resultBox.hidden = false;
  resultBox.replaceChildren();

  const mainP = document.createElement("p");
  mainP.className = "prediction-main";
  mainP.append("Classe prédite : ");
  const strong = document.createElement("strong");
  strong.textContent = data.class_name;
  mainP.append(strong, ` (${data.confidence} %)`);
  resultBox.appendChild(mainP);

  if (Array.isArray(data.top3) && data.top3.length > 0) {
    const list = document.createElement("ul");
    list.className = "top3-list";
    for (const item of data.top3) {
      const li = document.createElement("li");
      li.textContent = `${item.class_name} — ${item.confidence} %`;
      list.appendChild(li);
    }
    resultBox.appendChild(list);
  }

  const modeP = document.createElement("p");
  modeP.className = "result-mode";
  modeP.textContent = engineLabel;
  resultBox.appendChild(modeP);
}

async function fetchModelWithCache(url) {
  if ("caches" in window) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        return await cached.arrayBuffer();
      }
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      await cache.put(url, resp.clone());
      return await resp.arrayBuffer();
    } catch {
      // Fallback direct fetch if Cache API unavailable
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return await resp.arrayBuffer();
}

const LITERT_ESM_URL = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/+esm";
const LITERT_WASM_URL = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";

async function getBrowserTFLiteModel() {
  if (!tfliteModelPromise) {
    tfliteModelPromise = (async () => {
      showStatusMessage("Chargement du modèle ResNet50 dans votre navigateur (1re fois : ~23 Mo)...");
      const litert = await import(LITERT_ESM_URL);
      await litert.loadLiteRt(LITERT_WASM_URL);
      const modelBytes = await fetchModelWithCache(MODEL_TFLITE_URL);
      const compiledModel = await litert.loadAndCompile(new Uint8Array(modelBytes), {
        accelerator: "wasm",
      });
      return { compiledModel, Tensor: litert.Tensor };
    })().catch((err) => {
      tfliteModelPromise = null;
      throw err;
    });
  }
  return await tfliteModelPromise;
}

async function predictInBrowser(blob) {
  const { compiledModel, Tensor } = await getBrowserTFLiteModel();
  showStatusMessage("Classification en cours...");

  const imgBitmap = await createImageBitmap(blob);
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgBitmap, 0, 0, 224, 224);
  imgBitmap.close();

  const rgba = ctx.getImageData(0, 0, 224, 224).data;
  const rgb = new Float32Array(224 * 224 * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }

  const inputTensor = new Tensor(rgb, [1, 224, 224, 3]);
  let outputs = [];
  let probs;
  try {
    outputs = await compiledModel.run(inputTensor);
    probs = Array.from(await outputs[0].data());
  } finally {
    inputTensor.delete();
    for (const out of outputs) {
      out.delete();
    }
  }

  const indexed = probs.map((p, i) => ({
    class_id: i,
    class_name: CLASSES_WANG[i],
    confidence: Math.round(p * 10000) / 100,
  }));
  indexed.sort((a, b) => b.confidence - a.confidence);
  return {
    class_id: indexed[0].class_id,
    class_name: indexed[0].class_name,
    confidence: indexed[0].confidence,
    top3: indexed.slice(0, 3),
  };
}

async function classifyBlob(blob, filename) {
  submitBtn.disabled = true;
  submitBtn.textContent = "Classification en cours...";
  showStatusMessage("Analyse de l'image en cours...");

  try {
    // 1) Si un serveur Flask local tourne, on utilise /api/predict
    if (backendMode !== "browser") {
      try {
        const fd = new FormData();
        fd.append("image", blob, filename || "image.jpg");
        const resp = await fetch("/api/predict", { method: "POST", body: fd });
        if (resp.ok) {
          backendMode = "flask";
          const data = await resp.json();
          renderResult(data, "Inférence exécutée via serveur Python Flask (ResNet50 Keras).");
          return;
        }
        if (resp.status === 404 || resp.status === 405 || resp.status === 501) {
          backendMode = "browser";
        } else {
          const errData = await resp.json().catch(() => ({}));
          showErrorMessage(errData.error || "Erreur lors de la classification.");
          return;
        }
      } catch {
        backendMode = "browser";
      }
    }

    // 2) Mode 100 % statique (GitHub Pages) via TensorFlow Lite WebAssembly
    const data = await predictInBrowser(blob);
    renderResult(data, "Inférence exécutée localement dans votre navigateur (ResNet50 TFLite).");
  } catch (err) {
    showErrorMessage(`Impossible de classifier cette image (${err.message}).`);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Lancer la classification";
  }
}

function setPreviewFromBlob(blob, captionText) {
  if (currentObjectUrl) {
    URL.revokeObjectURL(currentObjectUrl);
  }
  currentObjectUrl = URL.createObjectURL(blob);
  previewImg.src = currentObjectUrl;
  previewCaption.textContent = captionText;
  previewWrapper.hidden = false;
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) {
    previewWrapper.hidden = true;
    selectedBlob = null;
    return;
  }
  selectedBlob = file;
  selectedName = file.name;
  setPreviewFromBlob(file, file.name);
  resultBox.hidden = true;
  fileInput.setCustomValidity("");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedBlob) {
    fileInput.setCustomValidity("Veuillez importer une image ou cliquer sur un exemple à droite.");
    fileInput.reportValidity();
    return;
  }
  await classifyBlob(selectedBlob, selectedName);
});

for (const btn of sampleButtons) {
  btn.addEventListener("click", async () => {
    const sampleUrl = btn.dataset.sample;
    const sampleLabel = btn.dataset.label;
    try {
      const resp = await fetch(sampleUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      selectedBlob = blob;
      selectedName = `${sampleLabel.toLowerCase()}.jpg`;
      setPreviewFromBlob(blob, `Exemple test : ${sampleLabel}`);
      await classifyBlob(blob, selectedName);
    } catch (err) {
      showErrorMessage(`Impossible de charger l'exemple (${err.message}).`);
    }
  });
}
