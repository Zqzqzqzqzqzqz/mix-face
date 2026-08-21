import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/+esm";
import { OUTPUT_SIZE, similarityFromEyes, transformPoint, averagePointSets, delaunay, affineFromTriangles, uploadLimitForHostname } from "./core.js";

const MAX_FILES = uploadLimitForHostname(window.location.hostname);
const IS_LOCAL_MODE = !Number.isFinite(MAX_FILES);
const MAX_FILE_SIZE = 15 * 1024 * 1024;
const MAX_INPUT_EDGE = 1600;
const LANDMARK_COUNT = 468;
const BOUNDARY_POINTS = [
  { x: 0, y: 0 }, { x: OUTPUT_SIZE / 2, y: 0 }, { x: OUTPUT_SIZE - 1, y: 0 },
  { x: OUTPUT_SIZE - 1, y: OUTPUT_SIZE / 2 }, { x: OUTPUT_SIZE - 1, y: OUTPUT_SIZE - 1 },
  { x: OUTPUT_SIZE / 2, y: OUTPUT_SIZE - 1 }, { x: 0, y: OUTPUT_SIZE - 1 }, { x: 0, y: OUTPUT_SIZE / 2 },
];

const elements = {
  fileInput: document.querySelector("#file-input"),
  modeLabel: document.querySelector("#mode-label"),
  uploadDescription: document.querySelector("#upload-description"),
  dropZone: document.querySelector("#drop-zone"),
  fileCount: document.querySelector("#file-count"),
  emptyHint: document.querySelector("#empty-hint"),
  previewList: document.querySelector("#preview-list"),
  generateButton: document.querySelector("#generate-button"),
  resultState: document.querySelector("#result-state"),
  resultCanvas: document.querySelector("#result-canvas"),
  resultPlaceholder: document.querySelector("#result-placeholder"),
  processingOverlay: document.querySelector("#processing-overlay"),
  processingLabel: document.querySelector("#processing-label"),
  progressBar: document.querySelector("#progress-bar"),
  progressDetail: document.querySelector("#progress-detail"),
  resultActions: document.querySelector("#result-actions"),
  resultSummary: document.querySelector("#result-summary"),
  resetButton: document.querySelector("#reset-button"),
  downloadButton: document.querySelector("#download-button"),
  toast: document.querySelector("#toast"),
};

let files = [];
let faceLandmarker = null;
let busy = false;
let toastTimer = null;

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => elements.toast.classList.remove("show"), 2800);
}

function updateUI() {
  elements.fileCount.textContent = `${files.length} / ${IS_LOCAL_MODE ? "∞" : MAX_FILES}`;
  elements.emptyHint.hidden = files.length > 0;
  elements.generateButton.disabled = files.length < 2 || busy;
  elements.previewList.innerHTML = "";
  files.forEach((item, index) => {
    const wrapper = document.createElement("div");
    wrapper.className = `preview-item${item.status === "failed" ? " failed" : ""}`;
    const image = document.createElement("img");
    image.src = item.url;
    image.alt = `第 ${index + 1} 张：${item.file.name}`;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.setAttribute("aria-label", `移除 ${item.file.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => removeFile(item.id));
    wrapper.append(image, remove);
    if (item.status && item.status !== "idle") {
      const status = document.createElement("span");
      status.className = "status-badge";
      status.textContent = item.status === "failed" ? "未检测到正脸" : item.status === "ready" ? "已对齐" : "检测中";
      wrapper.append(status);
    }
    elements.previewList.append(wrapper);
  });
}

function addFiles(inputFiles) {
  const available = IS_LOCAL_MODE ? Infinity : MAX_FILES - files.length;
  if (available <= 0) return showToast(`最多只能选择 ${MAX_FILES} 张照片`);
  const accepted = [];
  const selectedFiles = IS_LOCAL_MODE ? [...inputFiles] : [...inputFiles].slice(0, available);
  for (const file of selectedFiles) {
    if (!/^image\/(jpeg|png|webp)$/.test(file.type)) {
      showToast(`${file.name} 不是支持的图片格式`);
      continue;
    }
    if (file.size > MAX_FILE_SIZE) {
      showToast(`${file.name} 超过 15 MB`);
      continue;
    }
    accepted.push({ id: crypto.randomUUID(), file, url: URL.createObjectURL(file), status: "idle" });
  }
  files.push(...accepted);
  if (!IS_LOCAL_MODE && inputFiles.length > available) showToast(`已保留前 ${MAX_FILES} 张照片`);
  updateUI();
}

function removeFile(id) {
  if (busy) return;
  const item = files.find((candidate) => candidate.id === id);
  if (item) URL.revokeObjectURL(item.url);
  files = files.filter((candidate) => candidate.id !== id);
  updateUI();
}

async function initializeLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm",
  );
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "IMAGE",
    numFaces: 1,
    minFaceDetectionConfidence: 0.55,
    minFacePresenceConfidence: 0.55,
  });
  return faceLandmarker;
}

async function fileToCanvas(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const ratio = Math.min(1, MAX_INPUT_EDGE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * ratio);
  canvas.height = Math.round(bitmap.height * ratio);
  canvas.getContext("2d", { alpha: false }).drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas;
}

function averageLandmarks(landmarks, indices) {
  return indices.reduce((sum, index) => ({ x: sum.x + landmarks[index].x, y: sum.y + landmarks[index].y }), { x: 0, y: 0 });
}

function normalizedFace(sourceCanvas, landmarks) {
  const pixelPoints = landmarks.slice(0, LANDMARK_COUNT).map((point) => ({ x: point.x * sourceCanvas.width, y: point.y * sourceCanvas.height }));
  const eyeA = averageLandmarks(pixelPoints, [33, 133, 159, 145]);
  const eyeB = averageLandmarks(pixelPoints, [362, 263, 386, 374]);
  for (const eye of [eyeA, eyeB]) { eye.x /= 4; eye.y /= 4; }
  const [leftEye, rightEye] = eyeA.x < eyeB.x ? [eyeA, eyeB] : [eyeB, eyeA];
  const transform = similarityFromEyes(leftEye, rightEye, { x: OUTPUT_SIZE * 0.34, y: OUTPUT_SIZE * 0.41 }, { x: OUTPUT_SIZE * 0.66, y: OUTPUT_SIZE * 0.41 });
  const aligned = document.createElement("canvas");
  aligned.width = aligned.height = OUTPUT_SIZE;
  const context = aligned.getContext("2d", { alpha: false, willReadFrequently: true });
  context.fillStyle = "#d8d1c4";
  context.fillRect(0, 0, OUTPUT_SIZE, OUTPUT_SIZE);
  context.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
  context.drawImage(sourceCanvas, 0, 0);
  context.resetTransform();
  return { canvas: aligned, points: [...pixelPoints.map((point) => transformPoint(point, transform)), ...BOUNDARY_POINTS] };
}

function drawWarpedTriangle(context, image, source, target) {
  const matrix = affineFromTriangles(source, target);
  if (!matrix) return;
  context.save();
  context.beginPath();
  context.moveTo(target[0].x, target[0].y);
  context.lineTo(target[1].x, target[1].y);
  context.lineTo(target[2].x, target[2].y);
  context.closePath();
  context.clip();
  context.setTransform(matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f);
  context.drawImage(image, 0, 0);
  context.restore();
}

async function warpAndAverage(faces, updateProgress) {
  const averagePoints = averagePointSets(faces.map((face) => face.points));
  const triangles = delaunay(averagePoints);
  if (!triangles.length) throw new Error("无法建立人脸融合网格");
  const pixelCount = OUTPUT_SIZE * OUTPUT_SIZE;
  const red = new Float64Array(pixelCount);
  const green = new Float64Array(pixelCount);
  const blue = new Float64Array(pixelCount);
  const warped = document.createElement("canvas");
  warped.width = warped.height = OUTPUT_SIZE;
  const context = warped.getContext("2d", { alpha: false, willReadFrequently: true });

  for (let faceIndex = 0; faceIndex < faces.length; faceIndex += 1) {
    context.fillStyle = "#d8d1c4";
    context.fillRect(0, 0, OUTPUT_SIZE, OUTPUT_SIZE);
    for (const triangle of triangles) {
      drawWarpedTriangle(
        context,
        faces[faceIndex].canvas,
        triangle.map((index) => faces[faceIndex].points[index]),
        triangle.map((index) => averagePoints[index]),
      );
    }
    const data = context.getImageData(0, 0, OUTPUT_SIZE, OUTPUT_SIZE).data;
    for (let pixel = 0, offset = 0; pixel < pixelCount; pixel += 1, offset += 4) {
      red[pixel] += data[offset]; green[pixel] += data[offset + 1]; blue[pixel] += data[offset + 2];
    }
    updateProgress(faceIndex + 1, faces.length);
    await new Promise((resolve) => requestAnimationFrame(resolve));
  }

  const output = context.createImageData(OUTPUT_SIZE, OUTPUT_SIZE);
  for (let pixel = 0, offset = 0; pixel < pixelCount; pixel += 1, offset += 4) {
    output.data[offset] = red[pixel] / faces.length;
    output.data[offset + 1] = green[pixel] / faces.length;
    output.data[offset + 2] = blue[pixel] / faces.length;
    output.data[offset + 3] = 255;
  }
  return output;
}

function setProgress(percent, label, detail) {
  elements.progressBar.style.width = `${percent}%`;
  elements.processingLabel.textContent = label;
  elements.progressDetail.textContent = detail;
}

async function generateAverageFace() {
  if (busy || files.length < 2) return;
  busy = true;
  files.forEach((item) => { item.status = "idle"; });
  updateUI();
  elements.resultPlaceholder.hidden = true;
  elements.resultCanvas.classList.remove("is-visible");
  elements.resultActions.hidden = true;
  elements.processingOverlay.hidden = false;
  elements.resultState.textContent = "处理中";
  elements.resultState.className = "result-state";
  setProgress(4, "正在准备人脸模型…", "第一次运行需要下载约 4 MB 模型");

  try {
    const detector = await initializeLandmarker();
    const faces = [];
    for (let index = 0; index < files.length; index += 1) {
      const item = files[index];
      item.status = "processing";
      updateUI();
      setProgress(8 + (index / files.length) * 48, `正在识别第 ${index + 1} 张照片…`, item.file.name);
      try {
        const source = await fileToCanvas(item.file);
        const result = detector.detect(source);
        const landmarks = result.faceLandmarks?.[0];
        if (!landmarks || landmarks.length < LANDMARK_COUNT) throw new Error("未检测到清晰的正脸");
        faces.push(normalizedFace(source, landmarks));
        item.status = "ready";
      } catch (error) {
        console.warn(`Skipping ${item.file.name}:`, error);
        item.status = "failed";
      }
      updateUI();
      await new Promise((resolve) => requestAnimationFrame(resolve));
    }

    if (faces.length < 2) throw new Error("成功识别的人脸少于 2 张，请换用更清晰的正脸照片");
    setProgress(60, "正在计算平均结构…", `${faces.length} 张人脸已完成对齐`);
    const imageData = await warpAndAverage(faces, (done, total) => {
      setProgress(60 + (done / total) * 37, "正在进行网格融合…", `融合 ${done} / ${total}`);
    });
    const outputContext = elements.resultCanvas.getContext("2d", { alpha: false });
    outputContext.putImageData(imageData, 0, 0);
    elements.downloadButton.href = elements.resultCanvas.toDataURL("image/png");
    elements.downloadButton.download = `mixface-${new Date().toISOString().slice(0, 10)}.png`;
    setProgress(100, "融合完成", "正在呈现结果");
    await new Promise((resolve) => setTimeout(resolve, 350));

    elements.processingOverlay.hidden = true;
    elements.resultCanvas.classList.add("is-visible");
    elements.resultActions.hidden = false;
    elements.resultSummary.textContent = `已融合 ${faces.length} 张照片${faces.length < files.length ? ` · 跳过 ${files.length - faces.length} 张` : ""}`;
    elements.resultState.textContent = "已生成";
    elements.resultState.className = "result-state is-ready";
    elements.resultCanvas.scrollIntoView({ behavior: "smooth", block: "center" });
  } catch (error) {
    console.error(error);
    elements.processingOverlay.hidden = true;
    elements.resultPlaceholder.hidden = false;
    elements.resultState.textContent = "生成失败";
    elements.resultState.className = "result-state is-error";
    showToast(error.message || "生成失败，请稍后重试");
  } finally {
    busy = false;
    updateUI();
  }
}

elements.fileInput.addEventListener("change", (event) => {
  addFiles(event.target.files);
  event.target.value = "";
});
["dragenter", "dragover"].forEach((type) => elements.dropZone.addEventListener(type, (event) => {
  event.preventDefault();
  elements.dropZone.classList.add("is-dragging");
}));
["dragleave", "drop"].forEach((type) => elements.dropZone.addEventListener(type, (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("is-dragging");
}));
elements.dropZone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));
elements.generateButton.addEventListener("click", generateAverageFace);
elements.resetButton.addEventListener("click", generateAverageFace);

elements.modeLabel.textContent = IS_LOCAL_MODE ? "本地模式 · 照片数量不限" : "照片仅在本机处理";
elements.uploadDescription.textContent = IS_LOCAL_MODE
  ? "上传至少 2 张正脸照片，数量不限。程序会在本机浏览器中识别人脸、校准五官并融合成一张平均脸。"
  : `上传 2–${MAX_FILES} 张正脸照片。程序会在你的浏览器中识别人脸、校准五官并融合成一张平均脸。`;
updateUI();
