const autoScanInput = document.getElementById("autoScan");
const showBadgesInput = document.getElementById("showBadges");
const minImageSizeInput = document.getElementById("minImageSize");
const statusEl = document.getElementById("status");
const openOptions = document.getElementById("openOptions");
const scanPageButton = document.getElementById("scanPage");

function setStatus(message) {
    statusEl.textContent = message;
    setTimeout(() => {
        statusEl.textContent = "";
    }, 1500);
}

async function loadSettings() {
    const response = await chrome.runtime.sendMessage({ type: "get_settings" });
    autoScanInput.checked = response.settings.autoScan;
    showBadgesInput.checked = response.settings.showBadges;
    minImageSizeInput.value = response.settings.minImageSize;
}

async function saveSettings() {
    const settings = {
        autoScan: autoScanInput.checked,
        showBadges: showBadgesInput.checked,
        minImageSize: Number(minImageSizeInput.value) || 160
    };

    const response = await chrome.runtime.sendMessage({
        type: "set_settings",
        settings
    });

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

    setStatus("Saved");
}

[autoScanInput, showBadgesInput, minImageSizeInput].forEach((input) => {
    input.addEventListener("change", saveSettings);
});

openOptions.addEventListener("click", () => {
    chrome.runtime.openOptionsPage();
});

scanPageButton.addEventListener("click", () => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        const tab = tabs[0];
        if (!tab?.id) {
            setStatus("No active tab");
            return;
        }

        chrome.tabs.sendMessage(tab.id, { type: "scan_page" });
        setStatus("Scanning...");
    });
});

loadSettings();
