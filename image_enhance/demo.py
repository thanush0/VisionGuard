import torch
ckpt = torch.load(r'C:\Projectx\face\image_enhance\Models\002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth')
print(type(ckpt))
print(ckpt.keys())
