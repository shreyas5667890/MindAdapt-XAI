const textInput = document.getElementById("textInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const charCount = document.getElementById("charCount");
const results = document.getElementById("results");
const loading = document.getElementById("loading");
const errorBox = document.getElementById("errorBox");

const detectionLabel = document.getElementById("detectionLabel");
const detectionConfidence = document.getElementById("detectionConfidence");
const detectionProgress = document.getElementById("detectionProgress");

const severityLabel = document.getElementById("severityLabel");
const severityConfidence = document.getElementById("severityConfidence");
const severityProgress = document.getElementById("severityProgress");

const dsm5Grid = document.getElementById("dsm5Grid");

textInput.addEventListener("input", () => {
    charCount.textContent =
        `${textInput.value.length.toLocaleString()} characters`;
});

analyzeBtn.addEventListener("click", analyzeText);

textInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        analyzeText();
    }
});

async function analyzeText() {
    const text = textInput.value.trim();

    clearError();

    if (!text) {
        showError("Please enter some text first.");
        return;
    }

    setLoading(true);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ text }),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        renderResults(data);
    } catch (error) {
        showError(error.message);
    } finally {
        setLoading(false);
    }
}

function renderResults(data) {
    results.classList.remove("hidden");

    detectionLabel.textContent = data.detection.label;
    detectionConfidence.textContent =
        `${formatPercent(data.detection.confidence)} confidence`;
    detectionProgress.style.width =
        `${data.detection.confidence * 100}%`;

    severityLabel.textContent = data.severity.label;
    severityConfidence.textContent =
        `${formatPercent(data.severity.confidence)} confidence`;
    severityProgress.style.width =
        `${data.severity.confidence * 100}%`;

    dsm5Grid.innerHTML = "";

    data.dsm5.forEach((symptom) => {
        const card = document.createElement("div");
        card.className = "symptom";

        const statusClass = symptom.present ? "present" : "absent";
        const statusText = symptom.present
            ? "PRESENT"
            : "NOT DETECTED";

        card.innerHTML = `
            <div class="symptom-top">
                <div class="symptom-name">
                    ${escapeHtml(symptom.label)}
                </div>
                <div class="symptom-status ${statusClass}">
                    ${statusText}
                </div>
            </div>
            <div class="symptom-probability">
                Probability: ${formatPercent(symptom.probability)}
            </div>
            <div class="symptom-bar">
                <div
                    class="symptom-fill"
                    style="width:${symptom.probability * 100}%"
                ></div>
            </div>
        `;

        dsm5Grid.appendChild(card);
    });

    results.scrollIntoView({
        behavior: "smooth",
        block: "start",
    });
}

function setLoading(value) {
    loading.classList.toggle("hidden", !value);
    analyzeBtn.disabled = value;
    analyzeBtn.textContent = value
        ? "Analyzing..."
        : "Analyze Text";
}

function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
}

function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
}

function formatPercent(value) {
    return `${(value * 100).toFixed(2)}%`;
}

function escapeHtml(value) {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}
