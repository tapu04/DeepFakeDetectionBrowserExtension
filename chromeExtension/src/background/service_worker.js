import { DEFAULT_SETTINGS, getSettings, setSettings } from "./settings.js";
import { analyzeImageData, analyzeImageUrl } from "./model.js";

chrome.runtime.onInstalled.addListener(() => {
    chrome.contextMenus.create({
        id: "dfd-analyze-image",
        title: "Analyze image for deepfake",
        contexts: ["image"]
    });

    chrome.storage.sync.get(["settings"], (result) => {
        if (!result.settings) {
            chrome.storage.sync.set({ settings: DEFAULT_SETTINGS });
        }
    });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
    if (info.menuItemId !== "dfd-analyze-image") {
        return;
    }

    if (!tab || !tab.id || !info.srcUrl) {
        return;
    }

    chrome.tabs.sendMessage(tab.id, {
        type: "analyze_url",
        url: info.srcUrl
    });
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === "get_settings") {
        getSettings().then((settings) => sendResponse({ settings }));
        return true;
    }

    if (message.type === "set_settings") {
        setSettings(message.settings).then((settings) => sendResponse({ settings }));
        return true;
    }

    if (message.type === "analyze_image_data") {
        const result = analyzeImageData(message.payload);
        sendResponse({ result });
        return false;
    }

    if (message.type === "analyze_image_url") {
        getSettings().then((settings) =>
            analyzeImageUrl(message.url, settings).then((result) => sendResponse({ result }))
        );
        return true;
    }

    return false;
});
