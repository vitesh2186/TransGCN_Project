import torch

ckpt = torch.load("checkpoints/SwinUNet_noGCN_best.pth", map_location="cpu", weights_only=True)
state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

for k, v in state.items():
    print(k, tuple(v.shape))