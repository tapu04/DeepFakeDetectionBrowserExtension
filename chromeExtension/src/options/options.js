const maxImageSizeInput = document.getElementById("maxImageSize");
const thresholdInput = document.getElementById("threshold");
const apiUrlInput = document.getElementById("apiUrl");
const useBackendInput = document.getElementById("useBackend");
const saveButton = document.getElementById("save");
const statusEl = document.getElementById("status");

async function loadSettings() {
    const response = await chrome.runtime.sendMessage({ type: "get_settings" });
    maxImageSizeInput.value = response.settings.maxImageSize || 768;
    thresholdInput.value = response.settings.threshold || 0.6;
    apiUrlInput.value = response.settings.apiUrl || "http://localhost:8000/predict";
    useBackendInput.checked = response.settings.useBackend !== false;
}

async function saveSettings() {
    const response = await chrome.runtime.sendMessage({
        type: "set_settings",
        settings: {
            maxImageSize: Number(maxImageSizeInput.value) || 768,
            threshold: Number(thresholdInput.value) || 0.6,
            apiUrl: apiUrlInput.value || "http://localhost:8000/predict",
            useBackend: useBackendInput.checked
        }
    });

    statusEl.textContent = "Saved";
    setTimeout(() => {
        statusEl.textContent = "";
    }, 1500);

    chrome.tabs.query({}, (tabs) => {
        tabs.forEach((tab) => {
            if (tab.id) {
                chrome.tabs.sendMessage(tab.id, {
                    type: "settings_updated",
                    settings: response.settings
                });
            }
        });
    });
}

saveButton.addEventListener("click", saveSettings);

loadSettings();
