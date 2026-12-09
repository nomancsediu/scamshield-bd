// ScamShield BD frontend.
// User er text sobsomoy textContent diye bosano hoy.
// Raw user input HTML hishebe bosano hoy na (safety er jonno).

const messageInput = document.getElementById("message");
const checkBtn = document.getElementById("checkBtn");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");
const resultLabel = document.getElementById("resultLabel");
const confidenceFill = document.getElementById("confidenceFill");
const confidenceText = document.getElementById("confidenceText");
const probabilitiesBox = document.getElementById("probabilities");
const highlightedBox = document.getElementById("highlighted");
const topWordsList = document.getElementById("topWords");
const safetyTip = document.getElementById("safetyTip");

// Theme toggle: light ar dark er moddhe bodlai
const themeToggle = document.getElementById("themeToggle");

function syncThemeButton() {
  const isDark = document.documentElement.dataset.theme === "dark";
  themeToggle.setAttribute("aria-pressed", String(isDark));
}

themeToggle.addEventListener("click", () => {
  const nextTheme =
    document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = nextTheme;
  syncThemeButton();
  try {
    localStorage.setItem("theme", nextTheme);
  } catch (error) {}
});

syncThemeButton();

// Example chip e click korle oi message ta box e boshe jay
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    messageInput.value = button.dataset.example;
    messageInput.focus();
  });
});

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function hideError() {
  errorBox.textContent = "";
  errorBox.hidden = true;
}

// User er message theke highlighted word gula alada kore bosai.
// Token gula textContent diye bosano hoy, tai <script> likhleo
// seta text hishebei dekhabe, code hishebe cholbe na.
function showHighlighted(text, topWords) {
  highlightedBox.textContent = "";

  const highlightedWords = new Set(
    topWords.filter((item) => item.weight > 0).map((item) => item.word)
  );

  const parts = text.split(/(\s+)/);
  for (const part of parts) {
    if (!part) continue;
    if (part.trim() && highlightedWords.has(part)) {
      const mark = document.createElement("mark");
      mark.textContent = part;
      highlightedBox.appendChild(mark);
    } else {
      highlightedBox.appendChild(document.createTextNode(part));
    }
  }
}

function showProbabilities(probabilities) {
  probabilitiesBox.textContent = "";
  const topValue = Math.max(...Object.values(probabilities));

  for (const [label, value] of Object.entries(probabilities)) {
    const row = document.createElement("div");
    row.className =
      value === topValue ? "prob-row is-top" : "prob-row";

    const name = document.createElement("span");
    name.textContent = label;

    const track = document.createElement("span");
    track.className = "prob-track";
    const fill = document.createElement("span");
    fill.className = "prob-fill";
    fill.style.width = Math.round(value * 100) + "%";
    track.appendChild(fill);

    const percent = document.createElement("span");
    percent.textContent = (value * 100).toFixed(1) + "%";

    row.appendChild(name);
    row.appendChild(track);
    row.appendChild(percent);
    probabilitiesBox.appendChild(row);
  }
}

function showTopWords(topWords) {
  topWordsList.textContent = "";

  for (const item of topWords) {
    const li = document.createElement("li");
    li.className = item.weight >= 0 ? "positive" : "negative";
    const sign = item.weight >= 0 ? "+" : "";
    li.textContent =
      item.word + "  " + sign + item.weight.toFixed(3);
    topWordsList.appendChild(li);
  }
}

async function checkMessage() {
  const text = messageInput.value;

  if (!text.trim()) {
    showError("Please write a message first.");
    return;
  }

  hideError();
  checkBtn.disabled = true;
  checkBtn.setAttribute("aria-busy", "true");
  checkBtn.textContent = "Checking...";

  try {
    const response = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text }),
    });

    if (!response.ok) {
      showError("Server error (" + response.status + ").");
      return;
    }

    const data = await response.json();

    resultLabel.textContent = data.label;
    resultLabel.className =
      "result-label result-" + data.label.toLowerCase();
    confidenceText.textContent =
      "Confidence: " + (data.confidence * 100).toFixed(1) + "%";
    confidenceFill.style.width = Math.round(data.confidence * 100) + "%";

    showProbabilities(data.probabilities);
    showHighlighted(text, data.top_words);
    showTopWords(data.top_words);

    if (data.safety_tip) {
      safetyTip.textContent = data.safety_tip;
      safetyTip.hidden = false;
    } else {
      safetyTip.textContent = "";
      safetyTip.hidden = true;
    }

    resultBox.hidden = false;
  } catch (error) {
    showError("Could not connect to the server.");
  } finally {
    checkBtn.disabled = false;
    checkBtn.removeAttribute("aria-busy");
    checkBtn.textContent = "Check";
  }
}

checkBtn.addEventListener("click", checkMessage);
