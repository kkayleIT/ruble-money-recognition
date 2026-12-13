const input = document.querySelector("#photo-input");
const dropzone = document.querySelector("#dropzone");
const chooseButton = document.querySelector("#choose-button");
const clearButton = document.querySelector("#clear-button");
const prompt = document.querySelector("#drop-prompt");
const preview = document.querySelector("#preview");
const status = document.querySelector("#upload-status");
const result = document.querySelector("#result-content");
const maxBytes = 16 * 1024 * 1024;
let previewUrl = "";

function showStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
}

function chooseFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showStatus("Выберите файл изображения.", true);
    return;
  }
  if (file.size > maxBytes) {
    showStatus("Файл больше 16 МБ. Уменьшите фото и попробуйте снова.", true);
    return;
  }

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  prompt.hidden = true;
  clearButton.hidden = false;
  showStatus("Распознаём номинал…");
  result.replaceChildren();
  const waiting = document.createElement("div");
  waiting.className = "empty-result";
  waiting.innerHTML = '<span class="empty-emblem" aria-hidden="true">₽</span><p>Модель анализирует<br>фотографию.</p>';
  result.append(waiting);
  classify(file);
}

async function classify(file) {
  chooseButton.disabled = true;
  try {
    const response = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": file.type || "application/octet-stream" },
      body: file,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Не удалось обработать фото.");
    drawResult(payload);
    showStatus("Готово.");
  } catch (error) {
    showStatus(error.message || "Не удалось связаться с программой. Запустите её снова.", true);
    result.replaceChildren();
    const message = document.createElement("p");
    message.className = "result-message";
    message.textContent = error.message || "Не удалось обработать фото.";
    result.append(message);
  } finally {
    chooseButton.disabled = false;
  }
}

function drawResult(data) {
  result.replaceChildren();
  const winner = document.createElement("div");
  winner.className = `result-winner${data.uncertain ? " is-uncertain" : ""}`;
  const title = document.createElement("p");
  title.className = "result-label";
  title.textContent = data.uncertain ? "Не удалось определить уверенно" : "Похоже на";
  const name = document.createElement("h3");
  name.className = "result-name";
  name.textContent = data.label;
  const score = document.createElement("p");
  score.className = "result-score";
  score.textContent = `Оценка модели: ${(data.score * 100).toFixed(1).replace(".", ",")}%`;
  winner.append(title, name, score);
  if (data.uncertain) {
    const note = document.createElement("p");
    note.className = "result-message";
    note.textContent = "Попробуйте снять предмет ближе, ровно и без блика.";
    winner.append(note);
  }
  result.append(winner);

  const list = document.createElement("ul");
  list.className = "score-list";
  for (const item of data.scores) {
    const row = document.createElement("li");
    const head = document.createElement("div");
    head.className = "score-head";
    const label = document.createElement("span");
    label.textContent = item.label;
    const value = document.createElement("span");
    value.textContent = `${(item.score * 100).toFixed(1).replace(".", ",")}%`;
    head.append(label, value);
    const track = document.createElement("div");
    track.className = "score-track";
    const bar = document.createElement("span");
    bar.style.setProperty("--score", `${item.score * 100}%`);
    track.append(bar);
    row.append(head, track);
    list.append(row);
  }
  result.append(list);
}

chooseButton.addEventListener("click", () => input.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    input.click();
  }
});
input.addEventListener("change", () => chooseFile(input.files?.[0]));
for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("is-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-over");
  });
}
dropzone.addEventListener("drop", (event) => chooseFile(event.dataTransfer.files?.[0]));
clearButton.addEventListener("click", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = "";
  preview.removeAttribute("src");
  preview.hidden = true;
  prompt.hidden = false;
  input.value = "";
  clearButton.hidden = true;
  result.innerHTML = '<div class="empty-result"><span class="empty-emblem" aria-hidden="true">₽</span><p>Загрузите фотографию,<br>чтобы увидеть результат.</p></div>';
  showStatus("Фотография обрабатывается на этом компьютере.");
});
