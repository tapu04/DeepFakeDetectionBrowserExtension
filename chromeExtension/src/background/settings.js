export const DEFAULT_SETTINGS = {
    autoScan: true,
    showBadges: true,
    minImageSize: 160,
    apiUrl: "http://localhost:8000/predict",
    useBackend: true
};

export function getSettings() {
    return new Promise((resolve) => {
        chrome.storage.sync.get(["settings"], (result) => {
            resolve({ ...DEFAULT_SETTINGS, ...(result.settings || {}) });
        });
    });
}

export function setSettings(settings) {
    return new Promise((resolve) => {
        const merged = { ...DEFAULT_SETTINGS, ...(settings || {}) };
        chrome.storage.sync.set({ settings: merged }, () => resolve(merged));
    });
}
