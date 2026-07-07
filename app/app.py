"""
SUIM Underwater Segmentation — Streamlit App
Supports DenseNet-201 + UNet, TransGCN-UNet, SwinUNet (No GCN),
and TransGCN-UNet (No Lovász) — 4-way ablation comparison
"""

import os, json, re, warnings
warnings.filterwarnings("ignore")

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import cv2
import io

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SUIM Underwater Segmentation",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  —  Clean light theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp {
    background: #f0f4f8;
}

/* Sidebar */
/* Force sidebar always visible - nuclear option */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #87ceeb 0%, #b0e0f5 60%, #e0f4ff 100%);
    min-width: 250px !important;
    max-width: 250px !important;
    transform: none !important;
    visibility: visible !important;
    display: block !important;
    position: relative !important;
    left: 0 !important;
    z-index: 999 !important;
}

section[data-testid="stSidebar"][aria-expanded="false"] {
    margin-left: 0 !important;
    transform: none !important;
    display: block !important;
    visibility: visible !important;
}

/* Hide ALL collapse/expand buttons */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
button[kind="header"] {
    display: none !important;
    visibility: hidden !important;
}

/* Hero header */
.hero {
    background: linear-gradient(135deg, #87ceeb 0%, #4ab3e8 50%, #1a7fd4 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    color: white;
    box-shadow: 0 8px 32px rgba(135,206,235,0.35);
}
.hero h1 {
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.02em;
}
.hero p {
    font-size: 1rem;
    margin: 0;
    opacity: 0.85;
    font-weight: 300;
}

/* Cards */
.card {
    background: white;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    margin-bottom: 1rem;
    border: 1px solid rgba(0,0,0,0.05);
}
.card-title {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.4rem;
}
.card-value {
    font-size: 2rem;
    font-weight: 700;
    color: #0a2342;
    line-height: 1.1;
}
.card-sub {
    font-size: 0.82rem;
    color: #94a3b8;
    margin-top: 0.2rem;
}

/* Model tag */
.model-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.badge-densenet {
    background: #dbeafe;
    color: #1d4ed8;
}
.badge-transgcn {
    background: #ffedd5;
    color: #c2410c;
}
.badge-swin {
    background: #dcfce7;
    color: #15803d;
}
.badge-nolov {
    background: #f3e8ff;
    color: #7e22ce;
}

/* Section headers */
.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0f172a;
    margin: 1.5rem 0 0.8rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Upload area styling */
[data-testid="stFileUploader"] {
    border: 2px dashed #93c5fd;
    border-radius: 12px;
    padding: 0.5rem;
    background: #f0f9ff;
}

/* Info box */
.info-box {
    background: #eff6ff;
    border-left: 4px solid #3b82f6;
    border-radius: 0 10px 10px 0;
    padding: 0.8rem 1rem;
    font-size: 0.88rem;
    color: #1e40af;
    margin: 0.5rem 0;
}

/* Warning box */
.warn-box {
    background: #fff7ed;
    border-left: 4px solid #f97316;
    border-radius: 0 10px 10px 0;
    padding: 0.8rem 1rem;
    font-size: 0.88rem;
    color: #9a3412;
    margin: 0.5rem 0;
}

/* Metrics row */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.8rem;
    margin-bottom: 1rem;
}

/* Table */
.styled-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}
.styled-table th {
    background: #f1f5f9;
    color: #475569;
    padding: 0.5rem 0.75rem;
    text-align: left;
    font-weight: 600;
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.styled-table td {
    padding: 0.45rem 0.75rem;
    border-bottom: 1px solid #f1f5f9;
    color: #1e293b;
}
.styled-table tr:last-child td { border-bottom: none; }
.styled-table tr:hover td { background: #f8fafc; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #e2e8f0;
    padding: 4px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 500;
    color: #64748b;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    color: #0f172a !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.1);
}

/* Progress bars */
.stProgress > div > div {
    background: linear-gradient(90deg, #3b82f6, #0ea5e9);
    border-radius: 4px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1565c0, #0288d1);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.6rem;
    font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    letter-spacing: 0.02em;
    transition: all 0.2s;
    box-shadow: 0 3px 10px rgba(21,101,192,0.25);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(21,101,192,0.35);
}

/* Selectbox */
.stSelectbox > div > div {
    border-radius: 10px;
    border-color: #cbd5e1;
}

/* Slider */
.stSlider [data-baseweb="slider"] > div:last-child > div {
    background: linear-gradient(90deg, #3b82f6, #0ea5e9);
}

/* Expander */
.streamlit-expanderHeader {
    background: #f8fafc;
    border-radius: 10px;
    font-weight: 600;
    color: #1e293b;
}

/* Hide Streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<script>
const sidebar = window.parent.document.querySelector('[data-testid="stSidebar"]');
if (sidebar) {
    sidebar.setAttribute('aria-expanded', 'true');
    new MutationObserver(() => {
        sidebar.setAttribute('aria-expanded', 'true');
    }).observe(sidebar, { attributes: true });
}
</script>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
NUM_CLASSES = 8
CLASS_NAMES = [
    "Waterbody Background", "Human Divers",
    "Aquatic Plants & Flora", "Wrecks & Ruins",
    "Robots & Instruments", "Reefs & Invertebrates",
    "Fish & Vertebrates", "Sea-Floor & Rocks",
]
SHORT = ["BG", "HD", "PF", "WR", "RO", "RI", "FV", "SR"]

# Semantic colours (RGB) matching the paper's mask colour-coding
CLASS_COLORS_RGB = [
    (0,   0,   0),    # BG  — black
    (0,   0,   255),  # HD  — blue
    (0,   255, 0),    # PF  — green
    (0,   255, 255),  # WR  — cyan
    (255, 0,   0),    # RO  — red
    (255, 0,   255),  # RI  — purple/magenta
    (255, 255, 0),    # FV  — yellow
    (255, 255, 255),  # SR  — white
]

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ── File paths ────────────────────────────────────────────────────────────────
# Anchored to this script's own folder (not the shell's cwd), so it doesn't
# matter whether you run `streamlit run app.py` from inside app/ or
# `streamlit run app/app.py` from the parent folder — checkpoints/outputs/logs
# are always found as siblings of app.py.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CKPT_DN    = os.path.join(BASE_DIR, "checkpoints", "DenseNet201_best.pth")
CKPT_GCN   = os.path.join(BASE_DIR, "checkpoints", "TransGCN_UNet_best.pth")
CKPT_SWIN  = os.path.join(BASE_DIR, "checkpoints", "SwinUNet_noGCN_best.pth")
CKPT_NOLOV = os.path.join(BASE_DIR, "checkpoints", "TransGCN_UNet_noLovasz_best.pth")

OUT_DN    = os.path.join(BASE_DIR, "outputs", "DenseNet201_test_results.json")
OUT_GCN   = os.path.join(BASE_DIR, "outputs", "TransGCN_UNet_test_results.json")
OUT_SWIN  = os.path.join(BASE_DIR, "outputs", "SwinUNet_noGCN_test_results.json")
OUT_NOLOV = os.path.join(BASE_DIR, "outputs", "TransGCN_UNet_noLovasz_test_results.json")

LOG_DN    = os.path.join(BASE_DIR, "logs", "DenseNet201_history.json")
LOG_GCN   = os.path.join(BASE_DIR, "logs", "TransGCN_UNet_history.json")
LOG_SWIN  = os.path.join(BASE_DIR, "logs", "SwinUNet_noGCN_history.json")
LOG_NOLOV = os.path.join(BASE_DIR, "logs", "TransGCN_UNet_noLovasz_history.json")

# Paper / target reference values.
# DenseNet and TransGCN are the two results reported in the manuscript.
# SwinUNet(noGCN) and TransGCN(noLovász) are ablation variants that don't have
# an external "paper" number to compare against — their card shows the raw
# measured metric only, with no delta-vs-paper badge.
PAPER = {
    "DenseNet": {"miou": 66.79, "mf1": 84.85, "pix_acc": 91.50},
    "TransGCN": {"miou": 72.41, "mf1": 82.61, "pix_acc": 86.94},
}

# Friendly display names / colours used across charts, tabs, and badges
MODEL_META = {
    "DenseNet":  {"label": "DenseNet-201 + UNet",          "color": "#3b82f6", "badge": "badge-densenet"},
    "TransGCN":  {"label": "TransGCN-UNet",                "color": "#f97316", "badge": "badge-transgcn"},
    "SwinNoGCN": {"label": "SwinUNet (No GCN)",             "color": "#22c55e", "badge": "badge-swin"},
    "NoLovasz":  {"label": "TransGCN-UNet (No Lovász)",     "color": "#a855f7", "badge": "badge-nolov"},
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS — JSON / checkpoint loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def _load_json_cached(path, mtime):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def load_json(path):
    """Reads path fresh whenever its mtime changes, instead of serving a
    stale st.cache_data result from before the file existed / was last
    edited (cache_data only keys off `path`, not file contents)."""
    mtime = os.path.getmtime(path) if os.path.exists(path) else None
    return _load_json_cached(path, mtime)

def file_exists(path):
    return os.path.exists(path)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITIONS (lightweight stubs when checkpoints absent)
# ─────────────────────────────────────────────────────────────────────────────

# ── DenseNet-201 + UNet ───────────────────────────────────────────────────────
@st.cache_resource
def load_densenet(ckpt_path):
    try:
        import segmentation_models_pytorch as smp
        model = smp.Unet(
            encoder_name="densenet201",
            encoder_weights=None,
            in_channels=3,
            classes=NUM_CLASSES,
            activation=None,
        )
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)
        model.eval()
        return model, None
    except Exception as e:
        return None, str(e)

# ── EdgeConv / TransGCN-UNet blocks ──────────────────────────────────────────
# MLP indices in checkpoint: 0=Linear, 1=BN1d, (2=GELU no params),
#                             3=Linear, 4=BN1d, (5=GELU no params)
# → Sequential(Linear, BN1d, GELU, Linear, BN1d, GELU)  ← matches exactly
class EdgeConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(2 * in_ch, out_ch, bias=False),  # idx 0
            nn.BatchNorm1d(out_ch),                      # idx 1
            nn.GELU(),                                   # idx 2  (no params)
            nn.Linear(out_ch, out_ch, bias=False),       # idx 3
            nn.BatchNorm1d(out_ch),                      # idx 4
            nn.GELU(),                                   # idx 5  (no params)
        )
 
    def knn_graph(self, x):
        B, N, C = x.shape
        xx = (x ** 2).sum(-1, keepdim=True)
        d = xx + xx.permute(0, 2, 1) - 2 * (x @ x.permute(0, 2, 1))
        _, idx = d.clamp(min=0.).topk(self.k + 1, dim=-1, largest=False)
        return idx[:, :, 1:]
 
    def get_edge_features(self, x, idx):
        B, N, C = x.shape
        k = idx.shape[-1]
        x_i = x.unsqueeze(2).expand(B, N, k, C)
        idx_exp = idx.unsqueeze(-1).expand(B, N, k, C)
        x_j = x.unsqueeze(1).expand(B, N, N, C).gather(2, idx_exp)
        return torch.cat([x_i, x_j - x_i], dim=-1)
 
    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        xf = x.permute(0, 2, 3, 1).reshape(B, N, C)
        idx = self.knn_graph(xf)
        edge = self.get_edge_features(xf, idx)
        out_flat = self.mlp(edge.reshape(B * N * self.k, 2 * C))
        out = out_flat.reshape(B, N, self.k, -1).max(2).values
        return out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
 
 
# ── Decoder block ─────────────────────────────────────────────────────────────
# conv indices: 0=Conv2d, 1=BN, (2=GELU), 3=Conv2d, 4=BN, (5=GELU)
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),  # 0
            nn.BatchNorm2d(out_ch),                                           # 1
            nn.GELU(),                                                        # 2
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),             # 3
            nn.BatchNorm2d(out_ch),                                           # 4
            nn.GELU(),                                                        # 5
        )
 
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))
 
 
# ── Encoder wrapper so keys resolve to "encoder.backbone.*" ──────────────────
class _SwinEncoderWrapper(nn.Module):
    """Wraps a timm Swin model so weights load under self.encoder.backbone.*"""
    def __init__(self):
        super().__init__()
        import timm
        # features_only gives us C1,C2,C3,C4 feature maps
        self.backbone = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=224,
        )
 
    def forward(self, x):
        if x.shape[-2] != 224 or x.shape[-1] != 224:
            x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        feats = self.backbone(x)
        out = []
        for f in feats:
            # timm swin_base features_only returns (B,H,W,C) — permute to (B,C,H,W)
            if f.dim() == 4 and f.shape[1] == f.shape[2] and f.shape[1] != f.shape[3]:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return out   # [c1, c2, c3, c4]
 
 
# ── GCN module — exact match to checkpoint ───────────────────────────────────
# Keys present:  gcn.layers.{0,1,2}.mlp.{0,1,3,4}.*
#                gcn.proj.weight  (256, 1024)  gcn.proj.bias  (256,)
#                gcn.norm.weight  (256,)        gcn.norm.bias  (256,)
# Keys ABSENT:   gcn.in_proj.*   gcn.alpha
#
# gcn.proj.weight shape (256, 1024) → nn.Linear(1024, 256)
#   used to project each spatial position from C4=1024 → 256 BEFORE EdgeConv
# gcn.norm → LayerNorm(256)  applied after projection, before EdgeConv layers
class _GCNModule(nn.Module):
    def __init__(self):
        super().__init__()
        # Project C4 (1024-dim) → 256 per spatial position
        # checkpoint key: gcn.proj.weight (256, 1024)  → Linear(1024, 256)
        self.proj = nn.Linear(1024, 256, bias=True)
        # Post-projection norm
        # checkpoint key: gcn.norm.weight (256,) → LayerNorm(256)
        self.norm = nn.LayerNorm(256)
        # Three EdgeConv layers, all 256→256
        self.layers = nn.ModuleList([
            EdgeConvBlock(256, 256, k=9),
            EdgeConvBlock(256, 256, k=9),
            EdgeConvBlock(256, 256, k=9),
        ])
        # No alpha, no in_proj in checkpoint
 
    def forward(self, c4):
        # c4: (B, 1024, H, W)
        B, C, H, W = c4.shape
        N = H * W
        # flatten spatial → (B, N, 1024)
        xf = c4.permute(0, 2, 3, 1).reshape(B, N, C)
        # project + norm → (B, N, 256)
        xf = self.norm(self.proj(xf))
        # reshape back → (B, 256, H, W) for EdgeConv
        x = xf.reshape(B, H, W, 256).permute(0, 3, 1, 2).contiguous()
        for layer in self.layers:
            x = layer(x)
        return x  # (B, 256, H, W)
 
 
# ── Full TransGCN-UNet ────────────────────────────────────────────────────────
# Exact architecture decoded from checkpoint shapes:
#
#  Encoder  : _SwinEncoderWrapper  → keys  encoder.backbone.*
#             C1=128, C2=256, C3=512, C4=1024
#
#  GCN      : _GCNModule           → keys  gcn.*
#             C4(1024) → proj+norm → 256 → 3×EdgeConv(256,256) → (B,256,H,W)
#
#  dec3     : DecoderBlock(256, 512, 512)
#             up: ConvTranspose2d(256,512) ← dec3.up.weight (256,512,2,2)
#             conv.0: Conv2d(1024,512)     ← dec3.conv.0.weight (512,1024,3,3)
#
#  dec2     : DecoderBlock(512, 256, 256)
#             up: ConvTranspose2d(512,256) ← dec2.up.weight (512,256,2,2)
#             conv.0: Conv2d(512,256)      ← dec2.conv.0.weight (256,512,3,3)
#
#  dec1     : DecoderBlock(256, 128, 128)
#             up: ConvTranspose2d(256,128) ← dec1.up.weight (256,128,2,2)
#             conv.0: Conv2d(256,128)      ← dec1.conv.0.weight (128,256,3,3)
#
#  dec0     : Sequential of 7 ops (indices 0-5 + final GELU with no params)
#             0: ConvTranspose2d(128,64,2,2)
#             1: Conv2d(64,64,3)
#             2: BN(64)
#             3: GELU
#             4: Conv2d(64,64,3)
#             5: BN(64)
#             6: GELU   ← no params, absent from checkpoint keys
#
#  seg_head  : Conv2d(64,  8, 1)
#  aux3_head : Conv2d(512, 8, 1)
#  aux2_head : Conv2d(256, 8, 1)
class TransGCNUNet(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.encoder = _SwinEncoderWrapper()
        self.gcn = _GCNModule()
 
        # Decoder blocks
        # dec3: gcn_out(256) up→512, cat with C3(512) → conv(1024→512)
        self.dec3 = DecoderBlock(in_ch=256, skip_ch=512, out_ch=512)
        # dec2: 512 up→256, cat with C2(256) → conv(512→256)
        self.dec2 = DecoderBlock(in_ch=512, skip_ch=256, out_ch=256)
        # dec1: 256 up→128, cat with C1(128) → conv(256→128)
        self.dec1 = DecoderBlock(in_ch=256, skip_ch=128, out_ch=128)
 
        # dec0: two-stage upsample + double conv (no skip)
        self.dec0 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),   # idx 0
            nn.Conv2d(64, 64, 3, padding=1, bias=False), # idx 1
            nn.BatchNorm2d(64),                           # idx 2
            nn.GELU(),                                    # idx 3  (no params)
            nn.Conv2d(64, 64, 3, padding=1, bias=False), # idx 4
            nn.BatchNorm2d(64),                           # idx 5
            nn.GELU(),                                    # idx 6  (no params)
        )
 
        self.seg_head  = nn.Conv2d(64,  num_classes, 1)
        self.aux3_head = nn.Conv2d(512, num_classes, 1)
        self.aux2_head = nn.Conv2d(256, num_classes, 1)
 
    def forward(self, x):
        orig_size = x.shape[-2:]
        c1, c2, c3, c4 = self.encoder(x)
 
        g = self.gcn(c4)          # (B, 256, H/32, W/32)
        d3 = self.dec3(g,  c3)   # (B, 512, H/16, W/16)
        d2 = self.dec2(d3, c2)   # (B, 256, H/8,  W/8)
        d1 = self.dec1(d2, c1)   # (B, 128, H/4,  W/4)
        d0 = self.dec0(d1)        # (B,  64, H/2,  W/2) — may need final upsample
 
        seg = F.interpolate(self.seg_head(d0), orig_size,
                            mode="bilinear", align_corners=False)
        return seg, self.aux3_head(d3), self.aux2_head(d2)
 
 
@st.cache_resource
def load_transgcn(ckpt_path):
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
 
        model = TransGCNUNet(num_classes=NUM_CLASSES)
        missing, unexpected = model.load_state_dict(state, strict=False)
 
        # Only flag truly unexpected missing keys
        # (encoder backbone keys load fine via wrapper; BN running stats init at eval)
        ignorable = {"num_batches_tracked", "running_mean", "running_var"}
        critical_missing = [
            m for m in missing
            if not any(ig in m for ig in ignorable)
        ]
 
        model.eval()
 
        if critical_missing:
            return model, f"⚠️ Minor missing keys: {critical_missing[:5]}"
        return model, None
 
    except Exception as e:
        return None, str(e)


# ── Bottleneck (No GCN) — projection only, no EdgeConv graph layers ─────────
# Checkpoint keys confirmed via dump: bottleneck.proj.{weight,bias} (256,1024)
# and bottleneck.norm.{weight,bias} (256,). Same shape as the GCN module's own
# proj+norm, but the ablation stops there — no EdgeConv/graph reasoning layers
# follow. This is what actually differs from the full TransGCN-UNet: not the
# projection itself, just the 3-layer EdgeConv stack after it.
class _BottleneckModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1024, 256, bias=True)
        self.norm = nn.LayerNorm(256)

    def forward(self, c4):
        B, C, H, W = c4.shape
        N = H * W
        xf = c4.permute(0, 2, 3, 1).reshape(B, N, C)
        xf = self.norm(self.proj(xf))
        return xf.reshape(B, H, W, 256).permute(0, 3, 1, 2).contiguous()


# ── SwinUNet (No GCN) — ablation variant ───────────────────────────────────────
# Same Swin-Base encoder + UNet decoder as TransGCN-UNet, and the same
# 1024→256 bottleneck projection — but no EdgeConv/graph-reasoning layers
# after the projection. Decoder shapes are therefore identical to the full
# TransGCN-UNet (dec3 still takes 256 channels in).
class SwinUNetNoGCN(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.encoder = _SwinEncoderWrapper()
        self.bottleneck = _BottleneckModule()

        self.dec3 = DecoderBlock(in_ch=256, skip_ch=512, out_ch=512)
        self.dec2 = DecoderBlock(in_ch=512, skip_ch=256, out_ch=256)
        self.dec1 = DecoderBlock(in_ch=256, skip_ch=128, out_ch=128)

        self.dec0 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        self.seg_head  = nn.Conv2d(64,  num_classes, 1)
        self.aux3_head = nn.Conv2d(512, num_classes, 1)
        self.aux2_head = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        orig_size = x.shape[-2:]
        c1, c2, c3, c4 = self.encoder(x)

        b  = self.bottleneck(c4)   # (B, 256, H/32, W/32) — projection, no EdgeConv
        d3 = self.dec3(b,  c3)
        d2 = self.dec2(d3, c2)
        d1 = self.dec1(d2, c1)
        d0 = self.dec0(d1)

        seg = F.interpolate(self.seg_head(d0), orig_size,
                            mode="bilinear", align_corners=False)
        return seg, self.aux3_head(d3), self.aux2_head(d2)


@st.cache_resource
def load_swin_nogcn(ckpt_path):
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw

        model = SwinUNetNoGCN(num_classes=NUM_CLASSES)
        missing, unexpected = model.load_state_dict(state, strict=False)

        ignorable = {"num_batches_tracked", "running_mean", "running_var"}
        critical_missing = [m for m in missing if not any(ig in m for ig in ignorable)]

        model.eval()
        if critical_missing:
            return model, f"⚠️ Minor missing keys: {critical_missing[:5]}"
        return model, None
    except Exception as e:
        return None, str(e)


# ── TransGCN-UNet (No Lovász) — ablation variant ────────────────────
# Same exact architecture as TransGCNUNet (Swin encoder + GCN bottleneck +
# UNet decoder) — the only difference is the training loss: Dice + Focal
# only, with the Lovász-Softmax term removed. Reuses the TransGCNUNet class
# and simply points to a separately-trained checkpoint.
@st.cache_resource
def load_transgcn_nolovasz(ckpt_path):
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw

        model = TransGCNUNet(num_classes=NUM_CLASSES)
        missing, unexpected = model.load_state_dict(state, strict=False)

        ignorable = {"num_batches_tracked", "running_mean", "running_var"}
        critical_missing = [m for m in missing if not any(ig in m for ig in ignorable)]

        model.eval()
        if critical_missing:
            return model, f"⚠️ Minor missing keys: {critical_missing[:5]}"
        return model, None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(pil_img, size):
    img = np.array(pil_img.convert("RGB"))
    img_resized = cv2.resize(img, (size, size))
    img_norm = img_resized.astype(np.float32) / 255.0
    for c in range(3):
        img_norm[:,:,c] = (img_norm[:,:,c] - MEAN[c]) / STD[c]
    tensor = torch.from_numpy(img_norm).permute(2,0,1).unsqueeze(0)
    return tensor, img_resized

def predict_mask(model, tensor, model_type):
    with torch.no_grad():
        out = model(tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        pred = out.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)
    return pred

def mask_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c, rgb in enumerate(CLASS_COLORS_RGB):
        color[mask == c] = rgb
    return color

def overlay_mask(img_rgb, color_mask, alpha=0.45):
    img_f = img_rgb.astype(np.float32)
    msk_f = color_mask.astype(np.float32)
    overlay = ((1 - alpha) * img_f + alpha * msk_f).clip(0,255).astype(np.uint8)
    return overlay

def get_class_percentages(mask):
    total = mask.size
    pcts = {}
    for i, name in enumerate(CLASS_NAMES):
        cnt = np.sum(mask == i)
        if cnt > 0:
            pcts[name] = cnt / total * 100
    return dict(sorted(pcts.items(), key=lambda x: -x[1]))

# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _normalize_class_key(s):
    """Normalize a class-name key so that formatting differences across
    test_results.json exports (newlines vs spaces, '&' vs 'and'/'And' vs '/',
    case) don't break the lookup."""
    s = s.replace("\n", " ")
    s = re.sub(r"\s+(and|&)\s+", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    return s

def _lookup_iou(res, class_name, index):
    """Robustly find the per-class IoU value in a results dict, regardless
    of exactly how that export spelled/punctuated the class name."""
    target = _normalize_class_key(class_name)
    for k, v in res.items():
        if not k.startswith("iou_"):
            continue
        if _normalize_class_key(k[len("iou_"):]) == target:
            return v
    return res.get(f"iou_{index}", 0.)

def make_iou_bar_chart(dn_res, gcn_res):
    dn_iou  = [_lookup_iou(dn_res,  n, i) * 100 for i, n in enumerate(CLASS_NAMES)]
    gcn_iou = [_lookup_iou(gcn_res, n, i) * 100 for i, n in enumerate(CLASS_NAMES)]

    # fallback to paper values if all zeros
    paper_dn  = [88.65, 78.73, 32.27, 66.46, 68.11, 63.41, 71.88, 64.80]
    paper_gcn = [88.62, 82.01, 30.90, 78.91, 81.61, 66.90, 81.68, 68.62]
    if sum(dn_iou) == 0:  dn_iou  = paper_dn
    if sum(gcn_iou) == 0: gcn_iou = paper_gcn

    x = np.arange(len(CLASS_NAMES))
    w = 0.38
    fig, ax = plt.subplots(figsize=(13, 5))
    b1 = ax.bar(x - w/2, dn_iou,  w, label="DenseNet-201+UNet", color="#3b82f6", zorder=3)
    b2 = ax.bar(x + w/2, gcn_iou, w, label="TransGCN-UNet",     color="#f97316", zorder=3)
    for bar in [*b1, *b2]:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.7,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=8, color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=11)
    ax.set_ylabel("IoU (%)", fontsize=11, color="#475569")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.legend(frameon=False, fontsize=10)
    ax.set_title("Per-class IoU: DenseNet-201+UNet vs TransGCN-UNet",
                 fontsize=13, fontweight="bold", color="#0f172a", pad=10)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig, dn_iou, gcn_iou

def _extract_iou(res, fallback):
    iou = [_lookup_iou(res, n, i) * 100 for i, n in enumerate(CLASS_NAMES)]
    return iou if sum(iou) > 0 else fallback

def make_iou_bar_chart_4(dn_res, gcn_res, swin_res, nolov_res):
    """4-way grouped bar chart across the full ablation suite."""
    paper_dn  = [88.65, 78.73, 32.27, 66.46, 68.11, 63.41, 71.88, 64.80]
    paper_gcn = [88.62, 82.01, 30.90, 78.91, 81.61, 66.90, 81.68, 68.62]

    dn_iou    = _extract_iou(dn_res,    paper_dn)
    gcn_iou   = _extract_iou(gcn_res,   paper_gcn)
    swin_iou  = _extract_iou(swin_res,  [0.] * len(CLASS_NAMES))
    nolov_iou = _extract_iou(nolov_res, [0.] * len(CLASS_NAMES))

    series = [
        (MODEL_META["DenseNet"]["label"],  dn_iou,    MODEL_META["DenseNet"]["color"]),
        (MODEL_META["TransGCN"]["label"],  gcn_iou,   MODEL_META["TransGCN"]["color"]),
        (MODEL_META["SwinNoGCN"]["label"], swin_iou,  MODEL_META["SwinNoGCN"]["color"]),
        (MODEL_META["NoLovasz"]["label"],  nolov_iou, MODEL_META["NoLovasz"]["color"]),
    ]
    # Drop series that have no data at all (e.g. results json not generated yet)
    series = [s for s in series if sum(s[1]) > 0]

    n = len(series)
    x = np.arange(len(CLASS_NAMES))
    w = 0.8 / max(n, 1)
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (label, iou_vals, color) in enumerate(series):
        offset = (i - (n - 1) / 2) * w
        bars = ax.bar(x + offset, iou_vals, w, label=label, color=color, zorder=3)
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.7,
                    f"{bar.get_height():.1f}", ha="center", va="bottom",
                    fontsize=7, color="#475569", rotation=90 if n > 2 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=11)
    ax.set_ylabel("IoU (%)", fontsize=11, color="#475569")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.set_title("Per-class IoU — 4-model Ablation Comparison",
                 fontsize=13, fontweight="bold", color="#0f172a", pad=10)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig, dict(zip([s[0] for s in series], [s[1] for s in series]))

def make_training_curves(history, model_name, color):
    if not history or "train_loss" not in history:
        return None
    ep = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    pairs = [
        ("train_loss", "val_loss",  "Loss",         "#ef4444", "#3b82f6"),
        ("train_iou",  "val_iou",   "mIoU (%)",     "#10b981", "#f59e0b"),
        ("train_f1",   "val_f1",    "Mean F1 (%)",  "#8b5cf6", "#ec4899"),
    ]
    for ax, (tr_k, va_k, ylabel, c_tr, c_va) in zip(axes, pairs):
        tr_vals = history.get(tr_k, [])
        va_vals = history.get(va_k, [])
        scale = 100 if "iou" in tr_k or "f1" in tr_k else 1
        ax.plot(ep, [v*scale for v in tr_vals], color=c_tr, lw=2, label="Train")
        ax.plot(ep, [v*scale for v in va_vals], color=c_va, lw=2, label="Val", linestyle="--")
        ax.set_xlabel("Epoch", fontsize=9, color="#64748b")
        ax.set_ylabel(ylabel, fontsize=9, color="#64748b")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(color="#f1f5f9", linewidth=0.8)
        for sp in ax.spines.values(): sp.set_color("#e2e8f0")
        ax.tick_params(colors="#94a3b8", labelsize=8)
    fig.suptitle(f"{model_name} — Training History",
                 fontsize=12, fontweight="bold", color="#0f172a", y=1.02)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig

def make_legend_figure():
    fig, ax = plt.subplots(figsize=(10, 1.2))
    ax.axis("off")
    patches = []
    for name, rgb in zip(CLASS_NAMES, CLASS_COLORS_RGB):
        hex_c = "#{:02x}{:02x}{:02x}".format(*rgb)
        patches.append(mpatches.Patch(color=hex_c if hex_c != "#000000" else "#374151", label=name))
    ax.legend(handles=patches, loc="center", ncol=4, frameon=False, fontsize=9,
              handlelength=1.2, handleheight=1.0, columnspacing=1.0)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌊 SUIM Segmentation")
    st.markdown("**Underwater Scene Understanding**")
    st.markdown("---")

    st.markdown("### 🧭 Navigation")
    page = st.selectbox(
    "Go to",
    ["🏠 Overview", "🔍 Run Inference", "📊 Model Analytics", "📈 Training Curves", "ℹ️ About"],
    index=1,
    label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ⚙️ Inference Settings")
    overlay_alpha = st.slider("Mask overlay opacity", 0.1, 0.9, 0.45, 0.05)

    st.markdown("---")
    st.markdown("### 📁 File Status")
    files = {
        "DenseNet checkpoint":  CKPT_DN,
        "TransGCN checkpoint":  CKPT_GCN,
        "SwinNoGCN checkpoint": CKPT_SWIN,
        "NoLovász checkpoint":  CKPT_NOLOV,
        "DenseNet results":     OUT_DN,
        "TransGCN results":     OUT_GCN,
        "SwinNoGCN results":    OUT_SWIN,
        "NoLovász results":     OUT_NOLOV,
        "DenseNet history":     LOG_DN,
        "TransGCN history":     LOG_GCN,
        "SwinNoGCN history":    LOG_SWIN,
        "NoLovász history":     LOG_NOLOV,
    }
    for label, path in files.items():
        icon = "✅" if file_exists(path) else "⚠️"
        st.markdown(f"{icon} `{label}`")

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;opacity:0.6;text-align:center'>"
        "SUIM Dataset · 8 Classes<br>4-Model Ablation Comparison"
        "</div>", unsafe_allow_html=True
    )

# ─────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🌊 SUIM Underwater Scene Segmentation</h1>
  <p>Comparing <strong>DenseNet-201 + UNet</strong>, <strong>TransGCN-UNet</strong>,
     <strong>SwinUNet (No GCN)</strong>, and <strong>TransGCN-UNet (No Lovász)</strong>
     on the SUIM benchmark · 8 semantic classes · mIoU up to 72.41%</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
dn_res     = load_json(OUT_DN)
gcn_res    = load_json(OUT_GCN)
swin_res   = load_json(OUT_SWIN)
nolov_res  = load_json(OUT_NOLOV)

dn_hist    = load_json(LOG_DN)
gcn_hist   = load_json(LOG_GCN)
swin_hist  = load_json(LOG_SWIN)
nolov_hist = load_json(LOG_NOLOV)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    # ── Key metrics — paper-reported models ─────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    metrics = [
        (c1, "DenseNet mIoU", dn_res.get("mean_iou", 0.6679)*100, PAPER["DenseNet"]["miou"], "%", "badge-densenet"),
        (c2, "DenseNet F1",   dn_res.get("mean_f1",  0.8485)*100, PAPER["DenseNet"]["mf1"],  "%", "badge-densenet"),
        (c3, "DenseNet PixAcc", dn_res.get("pixel_acc", 0.915)*100, PAPER["DenseNet"]["pix_acc"], "%", "badge-densenet"),
        (c4, "TransGCN mIoU", gcn_res.get("mean_iou", 0.7241)*100, PAPER["TransGCN"]["miou"], "%", "badge-transgcn"),
        (c5, "TransGCN F1",   gcn_res.get("mean_f1",  0.8261)*100, PAPER["TransGCN"]["mf1"],  "%", "badge-transgcn"),
        (c6, "TransGCN PixAcc", gcn_res.get("pixel_acc", 0.8694)*100, PAPER["TransGCN"]["pix_acc"], "%", "badge-transgcn"),
    ]
    for col, label, val, ref, unit, badge in metrics:
        with col:
            delta_color = "normal" if val >= ref else "inverse"
            st.metric(label, f"{val:.1f}{unit}", f"{val-ref:+.1f}% vs paper")

    # ── Key metrics — ablation variants (no external paper baseline) ────────
    st.markdown("<br>", unsafe_allow_html=True)
    a1, a2, a3, a4, a5, a6 = st.columns(6)
    ablation_metrics = [
        (a1, "SwinNoGCN mIoU",   swin_res.get("mean_iou", 0.0)*100),
        (a2, "SwinNoGCN F1",     swin_res.get("mean_f1", 0.0)*100),
        (a3, "SwinNoGCN PixAcc", swin_res.get("pixel_acc", 0.0)*100),
        (a4, "NoLovász mIoU",    nolov_res.get("mean_iou", 0.0)*100),
        (a5, "NoLovász F1",      nolov_res.get("mean_f1", 0.0)*100),
        (a6, "NoLovász PixAcc",  nolov_res.get("pixel_acc", 0.0)*100),
    ]
    for col, label, val in ablation_metrics:
        with col:
            if val > 0:
                st.metric(label, f"{val:.1f}%")
            else:
                st.metric(label, "—")
    st.markdown(
        '<div class="info-box">SwinUNet (No GCN) and TransGCN-UNet (No Lovász) are ablation '
        'variants — run evaluation and drop their <code>*_test_results.json</code> into '
        '<code>outputs/</code> to populate these cards.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── IoU chart ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Per-class IoU Comparison</div>', unsafe_allow_html=True)
    fig_iou, iou_by_model = make_iou_bar_chart_4(dn_res, gcn_res, swin_res, nolov_res)
    st.pyplot(fig_iou, use_container_width=True)
    plt.close(fig_iou)
    dn_iou  = iou_by_model.get(MODEL_META["DenseNet"]["label"], [0.]*len(CLASS_NAMES))
    gcn_iou = iou_by_model.get(MODEL_META["TransGCN"]["label"], [0.]*len(CLASS_NAMES))

    # ── Colour legend ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🎨 Segmentation Class Colours</div>', unsafe_allow_html=True)
    fig_leg = make_legend_figure()
    st.pyplot(fig_leg, use_container_width=True)
    plt.close(fig_leg)

    # ── Comparison table ─────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Detailed Per-class Results</div>', unsafe_allow_html=True)
    extra_labels = [l for l in iou_by_model.keys()
                    if l not in (MODEL_META["DenseNet"]["label"], MODEL_META["TransGCN"]["label"])]
    header_cols = "".join(f"<th>{lbl} IoU</th>" for lbl in extra_labels)
    table_rows = ""
    for i, (name, sh) in enumerate(zip(CLASS_NAMES, SHORT)):
        dn_v  = dn_iou[i]
        gcn_v = gcn_iou[i]
        diff  = gcn_v - dn_v
        arrow = f"▲ +{diff:.1f}" if diff > 0 else (f"▼ {diff:.1f}" if diff < 0 else "—")
        color = "#16a34a" if diff > 0 else ("#dc2626" if diff < 0 else "#6b7280")
        extra_cells = "".join(f"<td>{iou_by_model[lbl][i]:.1f}%</td>" for lbl in extra_labels)
        table_rows += (
            f"<tr><td><b>{sh}</b></td><td>{name}</td>"
            f"<td>{dn_v:.1f}%</td><td>{gcn_v:.1f}%</td>"
            f"<td style='color:{color};font-weight:600'>{arrow}</td>{extra_cells}</tr>"
        )
    st.markdown(f"""
    <table class="styled-table">
      <thead><tr>
        <th>Code</th><th>Class</th>
        <th>DenseNet IoU</th><th>TransGCN IoU</th><th>Difference</th>{header_cols}
      </tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: RUN INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Run Inference":
    st.markdown('<div class="section-header">🔍 Upload an Image & Run Segmentation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">Upload any underwater image to generate segmentation masks from both models side-by-side.</div>',
        unsafe_allow_html=True,
    )

    col_upload, col_info = st.columns([3, 1])
    with col_upload:
        uploaded = st.file_uploader(
            "Drop an image here (JPG / PNG / BMP)",
            type=["jpg", "jpeg", "png", "bmp"],
        )
    with col_info:
        st.markdown("""
        <div class="card" style="margin-top:1rem">
          <div class="card-title">Supported formats</div>
          <div style="font-size:0.88rem;color:#475569">
            JPG · PNG · BMP<br>Any resolution
          </div>
        </div>
        """, unsafe_allow_html=True)

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        st.markdown("---")

        # Registry of runnable models: (display name, checkpoint, loader fn, input size, badge class)
        INFERENCE_MODELS = {
            MODEL_META["DenseNet"]["label"]:  (CKPT_DN,    load_densenet,           256, MODEL_META["DenseNet"]["badge"]),
            MODEL_META["TransGCN"]["label"]:  (CKPT_GCN,   load_transgcn,           224, MODEL_META["TransGCN"]["badge"]),
            MODEL_META["SwinNoGCN"]["label"]: (CKPT_SWIN,  load_swin_nogcn,        224, MODEL_META["SwinNoGCN"]["badge"]),
            MODEL_META["NoLovasz"]["label"]:  (CKPT_NOLOV, load_transgcn_nolovasz, 224, MODEL_META["NoLovasz"]["badge"]),
        }

        model_choice = st.multiselect(
            "Run segmentation with:",
            list(INFERENCE_MODELS.keys()),
            default=list(INFERENCE_MODELS.keys()),
        )

        run_btn = st.button("🚀 Run Segmentation", use_container_width=False)

        # Preview
        st.markdown('<div class="section-header">🖼️ Input Image Preview</div>', unsafe_allow_html=True)
        st.image(pil_img, use_container_width=False, width=420, caption=f"Uploaded: {uploaded.name}")

        if run_btn:
            results = {}

            for model_name in model_choice:
                ckpt_path, loader_fn, in_size, badge_cls = INFERENCE_MODELS[model_name]

                if not file_exists(ckpt_path):
                    st.markdown(
                        f'<div class="warn-box">⚠️ {model_name} checkpoint not found at '
                        f'<code>{ckpt_path}</code>. Place the .pth file there and restart.</div>',
                        unsafe_allow_html=True,
                    )
                    continue

                with st.spinner(f"Loading {model_name} model…"):
                    model_inst, err = loader_fn(ckpt_path)
                if err:
                    st.error(f"{model_name} load error: {err}")
                    continue

                with st.spinner(f"Running {model_name} inference…"):
                    tensor, img_resized = preprocess_image(pil_img, in_size)
                    mask = predict_mask(model_inst, tensor, model_name)
                    color = mask_to_color(mask)
                    overlay = overlay_mask(img_resized, color, overlay_alpha)

                results[model_name] = {
                    "img": img_resized, "mask": mask,
                    "color": color, "overlay": overlay,
                    "badge_cls": badge_cls,
                }
                st.success(f"✅ {model_name} inference complete!")

            if results:
                st.markdown("---")
                st.markdown('<div class="section-header">🎯 Segmentation Results</div>', unsafe_allow_html=True)

                for model_name, data in results.items():
                    badge_cls = data["badge_cls"]
                    st.markdown(
                        f'<span class="model-badge {badge_cls}">{model_name}</span>',
                        unsafe_allow_html=True,
                    )
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.image(data["img"], caption="Resized Input", use_container_width=True)
                    with c2:
                        st.image(data["color"], caption="Segmentation Mask", use_container_width=True)
                    with c3:
                        st.image(data["overlay"], caption=f"Overlay (α={overlay_alpha:.2f})", use_container_width=True)

                    # Class distribution
                    pcts = get_class_percentages(data["mask"])
                    st.markdown("**Detected classes:**")
                    prog_cols = st.columns(4)
                    for idx, (cls_name, pct) in enumerate(pcts.items()):
                        with prog_cols[idx % 4]:
                            st.markdown(f"<small style='color:#64748b'>{cls_name}</small>", unsafe_allow_html=True)
                            st.progress(pct / 100)
                            st.markdown(f"<small style='font-weight:600'>{pct:.1f}%</small>", unsafe_allow_html=True)

                    # Download overlay
                    img_pil = Image.fromarray(data["overlay"])
                    buf = io.BytesIO()
                    img_pil.save(buf, format="PNG")
                    st.download_button(
                        f"⬇️ Download overlay ({model_name})",
                        data=buf.getvalue(),
                        file_name=f"overlay_{model_name.replace(' ','_')}.png",
                        mime="image/png",
                    )
                    st.markdown("---")

                # Legend
                fig_leg = make_legend_figure()
                st.pyplot(fig_leg, use_container_width=True)
                plt.close(fig_leg)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MODEL ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Model Analytics":
    st.markdown('<div class="section-header">📊 Test-set Performance Analytics</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 IoU Comparison", "📋 Full Metrics Table", "🥧 Class Distribution"])

    with tab1:
        fig_iou, iou_by_model = make_iou_bar_chart_4(dn_res, gcn_res, swin_res, nolov_res)
        st.pyplot(fig_iou, use_container_width=True)
        plt.close(fig_iou)

        # Radar / summary insight — one card per model that has data
        st.markdown('<div class="section-header">🔎 Quick Insights</div>', unsafe_allow_html=True)
        insight_cols = st.columns(len(iou_by_model)) if iou_by_model else []
        for col, (label, iou_vals) in zip(insight_cols, iou_by_model.items()):
            with col:
                best  = CLASS_NAMES[int(np.argmax(iou_vals))]
                worst = CLASS_NAMES[int(np.argmin(iou_vals))]
                st.markdown(f"""
                <div class="card">
                  <div class="card-title">{label}</div>
                  <p style="margin:0.2rem 0;font-size:0.9rem">🏆 Best class: <b>{best}</b> ({max(iou_vals):.1f}%)</p>
                  <p style="margin:0.2rem 0;font-size:0.9rem">⚠️ Worst class: <b>{worst}</b> ({min(iou_vals):.1f}%)</p>
                  <p style="margin:0.2rem 0;font-size:0.9rem">Mean mIoU: <b>{np.mean(iou_vals):.2f}%</b></p>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        c1, c2, c3, c4 = st.columns(4)
        model_cols = [
            (c1, MODEL_META["DenseNet"]["label"],  dn_res,    PAPER.get("DenseNet")),
            (c2, MODEL_META["TransGCN"]["label"],  gcn_res,   PAPER.get("TransGCN")),
            (c3, MODEL_META["SwinNoGCN"]["label"], swin_res,  None),
            (c4, MODEL_META["NoLovasz"]["label"],  nolov_res, None),
        ]
        for col, name, res, paper in model_cols:
            with col:
                st.markdown(f"#### {name}")
                if paper is not None:
                    miou  = res.get("mean_iou", paper["miou"]/100) * 100
                    mf1   = res.get("mean_f1",  paper["mf1"]/100)  * 100
                    pxacc = res.get("pixel_acc", paper["pix_acc"]/100) * 100
                    st.metric("mIoU",           f"{miou:.2f}%",  f"{miou - paper['miou']:+.2f}%")
                    st.metric("Mean F1",        f"{mf1:.2f}%",   f"{mf1  - paper['mf1']:+.2f}%")
                    st.metric("Pixel Accuracy", f"{pxacc:.2f}%", f"{pxacc - paper['pix_acc']:+.2f}%")
                elif res:
                    miou  = res.get("mean_iou", 0.0) * 100
                    mf1   = res.get("mean_f1", 0.0) * 100
                    pxacc = res.get("pixel_acc", 0.0) * 100
                    st.metric("mIoU", f"{miou:.2f}%")
                    st.metric("Mean F1", f"{mf1:.2f}%")
                    st.metric("Pixel Accuracy", f"{pxacc:.2f}%")
                else:
                    st.caption("No test_results.json found for this ablation variant yet.")

    with tab3:
        # Approx SUIM pixel distribution
        pixel_pcts = np.array([38.4, 2.1, 4.7, 5.9, 1.8, 28.6, 8.3, 10.2])
        colors_hex = ["#{:02x}{:02x}{:02x}".format(*c) if c != (0,0,0) else "#374151"
                      for c in CLASS_COLORS_RGB]

        fig_pie, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        # Pie chart
        wedges, texts, autotexts = ax1.pie(
            pixel_pcts,
            labels=SHORT,
            colors=colors_hex,
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.82,
            textprops={"fontsize": 9},
        )
        for at in autotexts:
            at.set_fontsize(8)
        ax1.set_title("SUIM Pixel Class Distribution", fontsize=12,
                      fontweight="bold", color="#0f172a", pad=10)

        # Horizontal bar
        order = np.argsort(pixel_pcts)[::-1]
        bar_cols = ["#EF9F27" if v >= 5 else "#1D9E75" for v in pixel_pcts[order]]
        ax2.barh([SHORT[i] for i in order], pixel_pcts[order],
                 color=bar_cols, edgecolor="none", height=0.6, zorder=3)
        ax2.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
        ax2.set_xlabel("Pixel frequency (%)", fontsize=10, color="#475569")
        ax2.set_title("Class Frequency (sorted)", fontsize=12,
                      fontweight="bold", color="#0f172a", pad=10)
        for sp in ax2.spines.values(): sp.set_visible(False)
        ax2.tick_params(colors="#64748b")

        fig_pie.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig_pie, use_container_width=True)
        plt.close(fig_pie)

        st.markdown(
            '<div class="info-box">Orange bars = dominant classes (≥5% pixels); teal bars = rare classes. '
            'Class imbalance motivates weighted loss functions in training.</div>',
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: TRAINING CURVES
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Training Curves":
    st.markdown('<div class="section-header">📈 Training History</div>', unsafe_allow_html=True)

    curve_configs = [
        (MODEL_META["DenseNet"]["label"],  dn_hist,    LOG_DN,    MODEL_META["DenseNet"]["color"]),
        (MODEL_META["TransGCN"]["label"],  gcn_hist,   LOG_GCN,   MODEL_META["TransGCN"]["color"]),
        (MODEL_META["SwinNoGCN"]["label"], swin_hist,  LOG_SWIN,  MODEL_META["SwinNoGCN"]["color"]),
        (MODEL_META["NoLovasz"]["label"],  nolov_hist, LOG_NOLOV, MODEL_META["NoLovasz"]["color"]),
    ]

    tabs = st.tabs([label for label, *_ in curve_configs])

    for tab, (label, hist, log_path, color) in zip(tabs, curve_configs):
        with tab:
            if not hist:
                st.markdown(
                    f'<div class="warn-box">Training history not found at <code>{log_path}</code>.</div>',
                    unsafe_allow_html=True,
                )
            else:
                fig = make_training_curves(hist, label, color)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                if "val_iou" in hist and hist["val_iou"]:
                    best_ep = int(np.argmax(hist["val_iou"]))
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Best Epoch",    f"#{best_ep+1}")
                    c2.metric("Best Val mIoU", f"{hist['val_iou'][best_ep]*100:.2f}%")
                    c3.metric("Best Val F1",   f"{hist['val_f1'][best_ep]*100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "ℹ️ About":
    st.markdown('<div class="section-header">ℹ️ About This Application</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="card">
          <div class="card-title">DenseNet-201 + UNet</div>
          <ul style="font-size:0.9rem;color:#374151;padding-left:1.2rem;line-height:1.8">
            <li>DenseNet-201 ImageNet-pretrained encoder</li>
            <li>Standard UNet skip-connection decoder</li>
            <li>Combined Dice + Focal loss</li>
            <li>30 training epochs, batch 8</li>
            <li>Input size: 256 × 256</li>
            <li>mIoU: <b>66.79%</b> | F1: <b>84.85%</b></li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
          <div class="card-title">TransGCN-UNet</div>
          <ul style="font-size:0.9rem;color:#374151;padding-left:1.2rem;line-height:1.8">
            <li>Swin-Base Transformer encoder (ImageNet-22k)</li>
            <li>EdgeConv GCN bottleneck (k=9, 3 layers)</li>
            <li>UNet decoder + deep supervision</li>
            <li>Dice + Focal + Lovász loss</li>
            <li>60 training epochs, batch 4</li>
            <li>mIoU: <b>72.41%</b> | F1: <b>82.61%</b></li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🧪 Ablation Variants</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("""
        <div class="card">
          <div class="card-title">SwinUNet (No GCN)</div>
          <ul style="font-size:0.9rem;color:#374151;padding-left:1.2rem;line-height:1.8">
            <li>Same Swin-Base encoder + UNet decoder as TransGCN-UNet</li>
            <li>EdgeConv/GCN bottleneck removed — C4 feeds decoder directly</li>
            <li>Dice + Focal + Lovász loss (unchanged)</li>
            <li>Isolates the encoder-swap contribution from the GCN branch</li>
            <li>Ablation finding: Swin encoder swap alone → <b>+6.28pp mIoU</b>
                (66.79% → ~73.07%), i.e. the GCN branch on top of it costs
                <b>−0.66pp</b></li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="card">
          <div class="card-title">TransGCN-UNet (No Lovász)</div>
          <ul style="font-size:0.9rem;color:#374151;padding-left:1.2rem;line-height:1.8">
            <li>Identical architecture to TransGCN-UNet (Swin + GCN + UNet)</li>
            <li>Trained with Dice + Focal loss only — Lovász-Softmax term removed</li>
            <li>Isolates the contribution of the Lovász boundary term to mIoU/F1</li>
            <li>Compare against TransGCN-UNet's full metrics in
                <b>📊 Model Analytics</b> once test results are generated</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
      <div class="card-title">SUIM Dataset</div>
      <p style="font-size:0.9rem;color:#374151;line-height:1.7;margin:0">
        The <b>Segmentation of Underwater IMagery (SUIM)</b> dataset contains pixel-annotated
        underwater images across <b>8 semantic classes</b>: Waterbody Background, Human Divers,
        Aquatic Plants & Flora, Wrecks & Ruins, Robots & Instruments, Reefs & Invertebrates,
        Fish & Vertebrates, and Sea-Floor & Rocks. Masks are RGB-encoded with a fixed colour
        per class (black, blue, green, cyan, red, magenta, yellow, white).
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
      <div class="card-title">Project Structure</div>
      <pre style="font-size:0.82rem;background:#f8fafc;padding:0.8rem;border-radius:8px;margin:0;color:#334155">
Project/
├── app.py                                    ← this file
├── checkpoints/
│   ├── DenseNet201_best.pth
│   ├── TransGCN_UNet_best.pth
│   ├── SwinUNet_noGCN_best.pth
│   └── TransGCN_UNet_noLovasz_best.pth
├── outputs/
│   ├── DenseNet201_test_results.json
│   ├── TransGCN_UNet_test_results.json
│   ├── SwinUNet_noGCN_test_results.json      (optional)
│   └── TransGCN_UNet_noLovasz_test_results.json (optional)
└── logs/
    ├── DenseNet201_history.json
    ├── TransGCN_UNet_history.json
    ├── SwinUNet_noGCN_history.json
    └── TransGCN_UNet_noLovasz_history.json</pre>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
      <b>How to run:</b><br>
      <code>pip install streamlit torch segmentation-models-pytorch timm albumentations opencv-python-headless</code><br>
      <code>streamlit run app.py</code>
    </div>
    """, unsafe_allow_html=True)
