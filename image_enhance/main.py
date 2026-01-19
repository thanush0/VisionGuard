import os
import cv2
import torch
import numpy as np
from pathlib import Path
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# === Setup ===
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
input_path = r'C:\Projectx\face\image_enhance\images (1).jpeg'  # or .jpg/.png
output_dir = r'C:\Projectx\face\image_enhance\store'
os.makedirs(output_dir, exist_ok=True)

# === Load Real-ESRGAN ===
model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32)
upsampler = RealESRGANer(
    scale=4,
    model_path=r'C:\Projectx\face\image_enhance\Models\RealESRGAN_x8.pth',
    model=model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False,
    device=device
)

ext = Path(input_path).suffix.lower()

# === IMAGE MODE ===
if ext in ['.jpg', '.jpeg', '.png']:
    img = cv2.imread(input_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result, _ = upsampler.enhance(img_rgb, outscale=4)
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    save_path = os.path.join(output_dir, 'enhanced_image_4k.png')
    cv2.imwrite(save_path, result_bgr)
    print(f"[✓] Image enhanced and saved: {save_path}")

# === VIDEO MODE ===
elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    output_path = os.path.join(output_dir, 'enhanced_video_4k.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 4, height * 4))

    print("[INFO] Processing video...")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result, _ = upsampler.enhance(frame_rgb, outscale=4)
        result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        out.write(result_bgr)
        frame_count += 1
        print(f"  → Processed frame {frame_count}", end='\r')

    cap.release()
    out.release()
    print(f"\n[✓] Video enhanced and saved: {output_path}")

else:
    print("[✗] Unsupported file format. Use .jpg, .png, or .mp4")
