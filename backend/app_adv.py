import base64
import io
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from torchvision import models, transforms
from torch.nn import functional as F


MODEL_PATH = os.path.join("models", "deepfake_efficientnet_b0_best_adv.pth")
MAPPING_PATH = os.path.join("models", "class_mapping_adv.json")
IMAGE_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SRM_KERNELS = torch.tensor(
    [
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    ],
    dtype=torch.float32,
).unsqueeze(1)

app = FastAPI(title="Deepfake Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_class_mapping() -> Dict[str, int]:
    if not os.path.exists(MAPPING_PATH):
        return {"fake": 0, "real": 1}

    with open(MAPPING_PATH, "r", encoding="utf-8") as mapping_file:
        return json.load(mapping_file)


def build_model(num_classes: int) -> torch.nn.Module:
    model = models.efficientnet_b0(weights=None)
    out_features = 1 if num_classes == 2 else num_classes
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, out_features)
    model = adapt_first_conv(model, in_channels=7)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def adapt_first_conv(model: torch.nn.Module, in_channels: int) -> torch.nn.Module:
    first_conv = model.features[0][0]
    if first_conv.in_channels == in_channels:
        return model

    new_conv = torch.nn.Conv2d(
        in_channels,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=first_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :3] = first_conv.weight
        if in_channels > 3:
            extra = first_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, 3:] = extra.repeat(1, in_channels - 3, 1, 1)
        if first_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(first_conv.bias)

    model.features[0][0] = new_conv
    return model


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            AddFftAndSrm(),
            NormalizeSevenChannels(),
        ]
    )


class AddFftAndSrm:
    def __init__(self) -> None:
        self.srm_kernels = SRM_KERNELS

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        r, g, b = tensor[0], tensor[1], tensor[2]
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

        fft = torch.fft.fft2(gray)
        fft_shift = torch.fft.fftshift(fft)
        magnitude = torch.log1p(torch.abs(fft_shift))
        magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-6)
        fft_channel = magnitude.unsqueeze(0)

        gray_batch = gray.unsqueeze(0).unsqueeze(0)
        srm = torch.nn.functional.conv2d(gray_batch, self.srm_kernels, padding=2)
        srm = srm.squeeze(0)
        srm_mean = srm.mean(dim=(1, 2), keepdim=True)
        srm_std = srm.std(dim=(1, 2), keepdim=True)
        srm = (srm - srm_mean) / (srm_std + 1e-6)

        return torch.cat([tensor, fft_channel, srm], dim=0)


class NormalizeSevenChannels:
    def __init__(self) -> None:
        self.rgb_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.rgb_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        rgb = (tensor[:3] - self.rgb_mean) / self.rgb_std
        extra = tensor[3:]
        extra_mean = extra.mean(dim=(1, 2), keepdim=True)
        extra_std = extra.std(dim=(1, 2), keepdim=True)
        extra = (extra - extra_mean) / (extra_std + 1e-6)
        return torch.cat([rgb, extra], dim=0)


class GradCam:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.target_layer.register_forward_hook(self._capture_activations)
        self.target_layer.register_full_backward_hook(self._capture_gradients)

    def _capture_activations(self, _module, _input, output):
        self.activations = output

    def _capture_gradients(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, logits: torch.Tensor, class_idx: int, output_size: Tuple[int, int]) -> torch.Tensor:
        score = logits[:, class_idx].sum()
        self.model.zero_grad()
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture data")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)
        cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)
        return cam


def cam_to_base64(cam: torch.Tensor) -> str:
    cam_np = cam.squeeze().detach().cpu().numpy()
    cam_np = np.clip(cam_np, 0, 1)
    intensity = (cam_np * 255).astype(np.uint8)
    red = intensity
    green = (intensity * 0.75).astype(np.uint8)
    blue = (intensity * 0.1).astype(np.uint8)
    alpha = intensity
    rgba = np.stack([red, green, blue, alpha], axis=-1)
    image = Image.fromarray(rgba, mode="RGBA")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


CLASS_MAPPING = load_class_mapping()
IDX_TO_CLASS = {idx: label for label, idx in CLASS_MAPPING.items()}
MODEL = build_model(num_classes=len(CLASS_MAPPING)).to(DEVICE) if os.path.exists(MODEL_PATH) else None
TRANSFORM = build_transform()
CAM = GradCam(MODEL, MODEL.features[-1]) if MODEL is not None else None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...), heatmap: bool = True):
    if MODEL is None:
        return JSONResponse({"error": "Model not found. Train first."}, status_code=400)

    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(heatmap)

    if heatmap:
        logits = MODEL(tensor)
    else:
        with torch.no_grad():
            logits = MODEL(tensor)

    if logits.shape[1] == 1:
        prob_real = torch.sigmoid(logits)[0, 0].item()
        is_real = prob_real >= 0.5
        label = "real" if is_real else "fake"
        score = float(prob_real if is_real else 1.0 - prob_real)
        best_idx = CLASS_MAPPING.get(label, 0)
    else:
        probs = torch.softmax(logits, dim=1)[0]
        best_idx = int(torch.argmax(probs).item())
        label = IDX_TO_CLASS.get(best_idx, "unknown")
        score = float(probs[best_idx].item())

    heatmap_data = None
    if heatmap and CAM is not None:
        cam_idx = 0 if logits.shape[1] == 1 else best_idx
        cam = CAM.generate(logits, cam_idx, (image.height, image.width))
        heatmap_data = cam_to_base64(cam)

    return {"label": label, "score": score, "heatmap": heatmap_data}
