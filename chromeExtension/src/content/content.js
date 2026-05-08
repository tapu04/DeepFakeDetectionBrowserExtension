const BADGE_CLASS = "dfd-badge";
const BADGE_TEXT_CLASS = "dfd-badge-text";
const BADGE_SCORE_CLASS = "dfd-badge-score";
const HEATMAP_CLASS = "dfd-heatmap";

let currentSettings = null;

async function fetchSettings() {
    const response = await chrome.runtime.sendMessage({ type: "get_settings" });
    currentSettings = response.settings;
}

function ensureBadge(image) {
    let badge = image.parentElement?.querySelector(`.${BADGE_CLASS}`);
    if (!badge) {
        const wrapper = image.parentElement;
        if (!wrapper) {
            return null;
        }

        if (getComputedStyle(wrapper).position === "static") {
            wrapper.style.position = "relative";
        }

        badge = document.createElement("div");
        badge.className = BADGE_CLASS;

        const text = document.createElement("div");
        text.className = BADGE_TEXT_CLASS;
        text.textContent = "Deepfake?";

        const score = document.createElement("div");
        score.className = BADGE_SCORE_CLASS;
        score.textContent = "Analyzing...";

        badge.append(text, score);
        wrapper.appendChild(badge);
    }

    return badge;
}

function ensureHeatmap(image) {
    const wrapper = image.parentElement;
    if (!wrapper) {
        return null;
    }

    if (getComputedStyle(wrapper).position === "static") {
        wrapper.style.position = "relative";
    }

    let heatmap = wrapper.querySelector(`.${HEATMAP_CLASS}`);
    if (!heatmap) {
        heatmap = document.createElement("img");
        heatmap.className = HEATMAP_CLASS;
        heatmap.alt = "Deepfake heatmap";
        wrapper.appendChild(heatmap);
    }

    return heatmap;
}

function updateBadge(badge, result) {
    const scoreEl = badge.querySelector(`.${BADGE_SCORE_CLASS}`);
    const textEl = badge.querySelector(`.${BADGE_TEXT_CLASS}`);
    if (!scoreEl) {
        return;
    }

    if (result.status !== "ok") {
        scoreEl.textContent = "Error";
        badge.dataset.state = "error";
        return;
    }

    const percentage = Math.round(result.score * 100);
    scoreEl.textContent = `${percentage}%`;
    if (textEl) {
        textEl.textContent = result.label ? result.label.toUpperCase() : "Deepfake?";
    }
    badge.dataset.state = percentage >= 60 ? "high" : percentage >= 30 ? "medium" : "low";
}

function updateHeatmap(image, result) {
    if (!result?.heatmap) {
        return;
    }

    const heatmap = ensureHeatmap(image);
    if (!heatmap) {
        return;
    }

    heatmap.src = `data:image/png;base64,${result.heatmap}`;
}

async function analyzeUrl(url, badge, image) {
    try {
        const response = await chrome.runtime.sendMessage({
            type: "analyze_image_url",
            url
        });
        if (badge) {
            updateBadge(badge, response.result);
        }
        if (image) {
            updateHeatmap(image, response.result);
        }
    } catch (error) {
        if (badge) {
            updateBadge(badge, { status: "error" });
        }
    }
}

function shouldAnalyzeImage(image) {
    const minSize = currentSettings?.minImageSize ?? 160;
    return image.naturalWidth >= minSize && image.naturalHeight >= minSize;
}

async function analyzeImageElement(image) {
    if (!shouldAnalyzeImage(image)) {
        return;
    }

    const badge = currentSettings?.showBadges ? ensureBadge(image) : null;
    const url = image.currentSrc || image.src;
    if (!url) {
        return;
    }

    await analyzeUrl(url, badge, image);
}

function scanImages() {
    const images = Array.from(document.images);
    images.forEach((image) => {
        if (image.complete) {
            analyzeImageElement(image);
        } else {
            image.addEventListener("load", () => analyzeImageElement(image), { once: true });
        }
    });
}

chrome.runtime.onMessage.addListener((message) => {
    if (message.type === "analyze_url" && message.url) {
        analyzeUrl(message.url, null, null);
    }

    if (message.type === "scan_page") {
        scanImages();
    }

    if (message.type === "settings_updated") {
        currentSettings = message.settings;
        if (currentSettings.autoScan) {
            scanImages();
        }
    }
});

(async function init() {
    await fetchSettings();
    if (currentSettings.autoScan) {
        scanImages();
    }
})();
