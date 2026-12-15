"""运行 LG-PM 的 TN3K 结节模型，输出与原始 B-mode 像素对应的概率。"""
import numpy as np
import h5py
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34

from core.io import digest, write_json


MODEL_REPO = 'nihal4/lgpm-thyroid-artifacts'
MODEL_REVISION = 'e3ff1a4690e22efef50ed489d4f77eced3197ea8'
MODEL_FILE = 'best_resnet34_seed42.pt'
THRESHOLD = 0.6


def double_conv(inputs, outputs):
    layers = []
    for channels in (inputs, outputs):
        layers.extend([nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                       nn.BatchNorm2d(outputs), nn.ReLU()])
    return nn.Sequential(*layers)


class DecoderBlock(nn.Module):
    def __init__(self, inputs, skip, outputs):
        super().__init__()
        self.conv = double_conv(inputs + skip, outputs)

    def forward(self, features, skip):
        features = F.interpolate(features, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat((features, skip), dim=1))


class NoduleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        encoder = resnet34(weights=None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.enc1, self.enc2 = encoder.layer1, encoder.layer2
        self.enc3, self.enc4 = encoder.layer3, encoder.layer4
        self.up4 = DecoderBlock(512, 256, 256)
        self.up3 = DecoderBlock(256, 128, 128)
        self.up2 = DecoderBlock(128, 64, 64)
        self.up1 = DecoderBlock(64, 64, 64)
        self.head = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                  double_conv(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, image):
        stem = self.stem(image)
        first = self.enc1(self.pool(stem))
        second = self.enc2(first)
        third = self.enc3(second)
        features = self.up4(self.enc4(third), third)
        features = self.up3(features, second)
        features = self.up2(features, first)
        return self.head(self.up1(features, stem))


def predict_batch(model, images, side, device):
    height, width = images.shape[1:]
    scale = side / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (side - h) // 2, (side - w) // 2
    pixels = torch.from_numpy(np.ascontiguousarray(images)).to(device, dtype=torch.float32)[:, None]
    resized = F.interpolate(pixels, size=(h, w), mode='bilinear', align_corners=False).round()
    square = F.pad(resized, (left, side - w - left, top, side - h - top)) / 255
    mean = square.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = square.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    probs = model((square - mean) / std).sigmoid()[:, :, top:top+h, left:left+w]
    return F.interpolate(probs, size=(height, width), mode='bilinear', align_corners=False)[:, 0].cpu().numpy()


def review_panel(samples, threshold, output):
    # 每列上下配对，保留一份无遮挡原图供人工核对。
    panels = []
    for frame_id, image, probability in samples:
        gray = np.repeat(image[..., None], 3, axis=-1)
        marked = gray.copy()
        mask = probability >= threshold
        marked[mask & ~binary_erosion(mask, iterations=2)] = [255, 172, 38]
        panels.append((int(frame_id), Image.fromarray(np.vstack([gray, marked]))))
    width, height = panels[0][1].size
    sheet = Image.new('RGB', (width * len(panels), height+26))
    draw = ImageDraw.Draw(sheet)
    for j, (frame_id, panel) in enumerate(panels):
        sheet.paste(panel, (j*width, 26))
        draw.text((j*width+6, 5), f'Frame {frame_id} | nodule candidate', fill='white')
    sheet.save(output)


def load_model(weights, device):
    ckpt = torch.load(weights, map_location='cpu', weights_only=True)
    model = NoduleUNet()
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    return model, int(ckpt['config']['img_size'])


@torch.inference_mode()
def predict_sweep(sweep, weights, out, input_sha256, device, threshold=THRESHOLD):
    model, side = load_model(weights, device)
    rows, cols = sweep.geometry.shape
    first = sweep.geometry.first_row
    n = len(sweep.ids)
    preview = set(np.linspace(0, n-1, min(5, n), dtype=int))
    samples = []
    pixel_counts = np.zeros(n, dtype=int)
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(label='nodule', source=f'{MODEL_REPO}/{MODEL_FILE}', model_revision=MODEL_REVISION,
                weights_sha256=digest(weights), weights_license='CC BY-NC 4.0', training_set='TN3K',
                input_sha256=input_sha256, source_sha256=sweep.metadata.get('source_sha256') or input_sha256,
                sweep_id=sweep.sweep_id, threshold=threshold, first_valid_row=first,
                validation_status='unreviewed_model_prediction')
    with h5py.File(out/'predictions.h5', 'w') as dest:
        dest.attrs.update(meta)
        dest['frame_id'] = sweep.ids
        dest['frame_time_s'] = sweep.times
        # 保持原图行列；前 first 行由 HDF5 置零，融合时与灰度走相同裁剪。
        probs = dest.create_dataset('probability', (n, rows, cols), dtype='f4', chunks=(1, rows, cols), compression='lzf')
        for start, batch in sweep.batches():
            for offset in range(0, len(batch), 8):
                images = batch[offset:offset+8]
                local = start + offset
                predicted = predict_batch(model, images[:, first:], side, device)
                probs[local:local+len(images), first:] = predicted
                pixel_counts[local:local+len(images)] = (predicted >= threshold).sum(axis=(1, 2))
                for k in range(len(images)):
                    if local+k in preview:
                        samples.append((sweep.ids[local+k], images[k], np.pad(predicted[k], ((first, 0), (0, 0)))))
        dest['candidate_pixels'] = pixel_counts
    review_panel(samples, threshold, out/'frame_review.png')
    write_json(out/'prediction.json', dict(**meta, frames=n, first_frame=int(sweep.ids[0]), last_frame=int(sweep.ids[-1]),
               frames_with_candidates=int((pixel_counts > 0).sum()), preview_frames=[int(s[0]) for s in samples],
               probability_axes='frame, original row v, original column u', reference_labels=None,
               model_input=dict(side=side, crop_top=first, resize='bilinear letterbox', normalization='ImageNet RGB', tta=False),
               device=str(device), torch_version=str(torch.__version__)))
    print(f'{out} | {n} frames | {int((pixel_counts > 0).sum())} with 2D nodule candidates')
