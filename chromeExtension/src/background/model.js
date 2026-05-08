function clampScore(value) {
    return Math.max(0, Math.min(1, value));
}

function calculateVariance(pixels) {
    let sum = 0;
    let sumSq = 0;
    const total = pixels.length / 4;

    for (let i = 0; i < pixels.length; i += 4) {
        const gray = (pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3;
        sum += gray;
        sumSq += gray * gray;
    }

    const mean = sum / total;
    const variance = sumSq / total - mean * mean;
    return variance;
}

export async function analyzeImageUrl(url, settings) {
    if (!url) {
        return {
            status: "error",
            score: 0,
            reason: "Missing image URL"
        };
    }

    if (!settings?.useBackend || !settings?.apiUrl) {
        return {
            status: "error",
            score: 0,
            reason: "Backend disabled"
        };
    }

    const response = await fetch(url, { mode: "cors" });
    if (!response.ok) {
        return {
            status: "error",
            score: 0,
            reason: "Unable to fetch image"
        };
    }

    const blob = await response.blob();
    const form = new FormData();
    form.append("file", blob, "image.jpg");

    const apiResponse = await fetch(settings.apiUrl, {
        method: "POST",
        body: form
    });

    if (!apiResponse.ok) {
        return {
            status: "error",
            score: 0,
            reason: "Backend error"
        };
    }

    const data = await apiResponse.json();
    const score = typeof data.score === "number" ? clampScore(data.score) : 0;

    return {
        status: "ok",
        score,
        label: data.label || "unknown",
        heatmap: data.heatmap || null,
        reason: data.label || "backend"
    };
}

export function analyzeImageData(payload) {
    if (!payload || !payload.data || !payload.width || !payload.height) {
        return {
            status: "error",
            score: 0,
            reason: "Missing image data"
        };
    }

    // Placeholder heuristic until an on-device model is wired in.
    const variance = calculateVariance(payload.data);
    const normalized = clampScore(variance / 5000);

    return {
        status: "ok",
        score: normalized,
        reason: "Heuristic placeholder (replace with model inference)"
    };
}
