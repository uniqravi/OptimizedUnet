"""
Generate thesis-quality U-shaped network architecture diagram for SE-UNet with Residual Blocks.

Usage:  python scripts/generate_architecture_diagram.py
Output: scripts/seunet_architecture.pdf + .png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ─── Colors ───────────────────────────────────────────────────────────────
C_STEM       = "#4472C4"
C_ENC        = "#5B9BD5"
C_BN         = "#2E4057"
C_DEC        = "#70AD47"
C_HEAD       = "#ED7D31"
C_BIFPN      = "#FFC000"
C_ATTN       = "#BF8F00"
C_RES        = "#D6E4F0"
C_SE         = "#E2EFDA"
C_DW         = "#FCE4D6"
C_UP         = "#A9D18E"

fig, ax = plt.subplots(1, 1, figsize=(20, 30))
ax.set_xlim(-2, 102)
ax.set_ylim(-3, 118)
ax.axis('off')
fig.patch.set_facecolor('white')

def rbox(x, y, w, h, text, fc, fs=6.5, tc='white', bold=False, ec='#444', lw=0.8, alpha=0.95):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                       facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=3)
    ax.add_patch(b)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center',
            fontsize=fs, color=tc, weight='bold' if bold else 'normal', zorder=4, linespacing=1.3)

def varrow(x, y1, y2, c='#555', lw=1.3):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw), zorder=2)

def harrow(x1, y1, x2, y2, c='#555', lw=1.8, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw), zorder=2)
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2+0.7, label, ha='center', va='bottom',
                fontsize=6.5, color=c, style='italic', weight='bold', zorder=5)

def slabel(x, y, text, ha='left', fs=5.8, c='#555'):
    ax.text(x, y, text, ha=ha, va='center', fontsize=fs, color=c, style='italic')

# ─── Layout ───────────────────────────────────────────────────────────────
W   = 20      # block width
H   = 5.5     # block height
IND = 3.0     # U-shape indent per level
VS  = 3.0     # vertical space between rows
HG  = 9.0     # horizontal gap for skip connections

# Encoder X (indent right going deeper)
ex = [6, 6+IND, 6+2*IND, 6+3*IND]
# Decoder X (mirror)
dx = [6+3*IND+W+HG, 6+2*IND+W+HG+IND, 6+IND+W+HG+2*IND, 6+W+HG+3*IND]
# Bottleneck X (centered)
bx = 6+3*IND + (W+HG)/2 - W/2

# Y positions (top=level0, bottom=level4=bottleneck)
y0 = 98
ys = [y0 - i*(H+VS) for i in range(5)]

# ═══════════════════ TITLE ════════════════════════════════════════════════
ax.text(50, 116, "SE-UNet with Residual Blocks — Network Architecture",
        ha='center', va='center', fontsize=18, weight='bold', color='#1a1a1a')
ax.text(50, 114,
        "encoder_channels = (32, 64, 128, 256, 320)  ·  3 ResBlocks/stage  ·  "
        "Adaptive Skip Fusion  ·  2.45M parameters",
        ha='center', va='center', fontsize=9, color='#777')

# ═══════════════════ INPUT ════════════════════════════════════════════════
rbox(ex[0], y0+H+7, W, 1.8, "Input:  (B, 1, 125, 448, 448)  — 3D MRI Volume",
     '#777', fs=7.5, bold=True)
varrow(ex[0]+W/2, y0+H+7, y0+H+5.3)

# ═══════════════════ STEM ═════════════════════════════════════════════════
rbox(ex[0], y0+H+2, W, 3.0,
     "Stem\nConv3d(1→32, k=(1,3,3)) → BN → PReLU\nConv3d(32→32, k=(1,1,1)) → BN → PReLU",
     C_STEM, fs=6.5, bold=True)
slabel(ex[0]+W+0.8, y0+H+3.5, "32 ch  ·  125×448×448\n1,504 params")
varrow(ex[0]+W/2, y0+H+2, y0+H)

# ═══════════════════ ENCODER ══════════════════════════════════════════════
enc_info = [
    ("Encoder Stage 1\n32 → 64, stride=1", "64 ch  ·  125×448×448\n14,515 params"),
    ("Encoder Stage 2\n64 → 128, stride=2↓", "128 ch  ·  62×224×224\n40,887 params"),
    ("Encoder Stage 3\n128 → 256, stride=2↓", "256 ch  ·  31×112×112\n137,055 params"),
    ("Encoder Stage 4\n256 → 320, stride=2↓", "320 ch  ·  15×56×56\n495,279 params"),
]
enc_pos = []

for i, (title, info) in enumerate(enc_info):
    x, y = ex[i], ys[i]

    # Container
    rbox(x, y, W, H, "", C_ENC, alpha=0.12, ec=C_ENC, lw=1.5)
    ax.text(x+W/2, y+H-0.5, title, ha='center', va='top',
            fontsize=6.5, weight='bold', color='#2E75B6', zorder=4, linespacing=1.2)

    # Sub-blocks
    sx, sw = x+0.8, W-1.6
    rbox(sx, y+2.5, sw, 1.05, "DWSepConv3D  (Depthwise k=3 + Pointwise k=1 + BN)", C_DW, fs=5.2, tc='#333', lw=0.4)
    rbox(sx, y+1.2, sw, 1.05, "3× DepthwiseResBlock3D  (DWSep→DWSep + ResSkip + PReLU)", C_RES, fs=5.2, tc='#333', lw=0.4)
    rbox(sx, y+0.0, sw, 1.0, "SE Block  (GAP → FC(÷8) → PReLU → FC(×8) → σ → Scale)", C_SE, fs=5.2, tc='#333', lw=0.4)

    slabel(x+W+0.8, y+H/2, info)
    enc_pos.append((x+W, y+H/2))

    # Arrow to next encoder
    if i < 3:
        mid_x = ex[i]+W/2 + IND/2
        varrow(mid_x, y, ys[i+1]+H, c='#555', lw=1.2)
        ax.text(mid_x+1.0, (y+ys[i+1]+H)/2, "↓2×", fontsize=6, color='#888',
                va='center', ha='left', zorder=4)

# Arrow enc4 → bottleneck
varrow((ex[3]+W/2+bx+W/2)/2, ys[3], ys[4]+H, c='#555', lw=1.5)

# ═══════════════════ BOTTLENECK ═══════════════════════════════════════════
by = ys[4]
rbox(bx, by, W, H, "", C_BN, alpha=0.2, ec=C_BN, lw=2)
ax.text(bx+W/2, by+H-0.5, "Bottleneck\n320, stride=2↓",
        ha='center', va='top', fontsize=7, weight='bold', color='#1a3a5c', zorder=4, linespacing=1.2)
sx, sw = bx+0.8, W-1.6
rbox(sx, by+2.5, sw, 1.05, "DWSepConv3D  (320→320, stride=2)", C_DW, fs=5.2, tc='#333', lw=0.4)
rbox(sx, by+1.2, sw, 1.05, "3× DepthwiseResBlock3D", C_RES, fs=5.2, tc='#333', lw=0.4)
rbox(sx, by+0.0, sw, 1.0, "SE Block  (reduction=8)", C_SE, fs=5.2, tc='#333', lw=0.4)
slabel(bx+W+0.8, by+H/2, "320 ch  ·  7×28×28\n790,839 params")

# Arrow bottleneck → dec1
varrow((bx+W/2+dx[0]+W/2)/2, by+H, ys[3], c='#555', lw=1.5)

# ═══════════════════ DECODER ══════════════════════════════════════════════
dec_info = [
    ("Decoder Stage 1\n320 → 256", "BiFPN",     "256 ch  ·  15×56×56\n686,834 params"),
    ("Decoder Stage 2\n256 → 128", "BiFPN",     "128 ch  ·  31×112×112\n201,122 params"),
    ("Decoder Stage 3\n128 → 64",  "Attn Gate", "64 ch  ·  62×224×224\n60,729 params"),
    ("Decoder Stage 4\n64 → 32",   "Attn Gate", "32 ch  ·  125×448×448\n19,365 params"),
]

for i, (title, fusion, info) in enumerate(dec_info):
    lv = 3 - i   # level index
    x, y = dx[i], ys[lv]

    rbox(x, y, W, H, "", C_DEC, alpha=0.12, ec=C_DEC, lw=1.5)
    ax.text(x+W/2, y+H-0.5, title, ha='center', va='top',
            fontsize=6.5, weight='bold', color='#385723', zorder=4, linespacing=1.2)

    sx, sw = x+0.8, W-1.6
    rbox(sx, y+2.5, sw, 1.05, "DWSepConvTranspose3D  (↑ stride=2 upsample)", C_UP, fs=5.2, tc='#333', lw=0.4)

    fc = C_BIFPN if 'BiFPN' in fusion else C_ATTN
    ft = ("BiFPN:  w₀·x_up + w₁·skip  +  Refine(1,3,3)" if 'BiFPN' in fusion
          else "AttnGate:  σ(ψ(PReLU(BN_enc + BN_dec)))·skip  +  Refine(1,3,3)")
    rbox(sx, y+1.2, sw, 1.05, ft, fc, fs=5, tc='#333', lw=0.4)
    rbox(sx, y+0.0, sw, 1.0, "3× DepthwiseResBlock3D  +  SE Block", C_RES, fs=5.2, tc='#333', lw=0.4)

    slabel(x-0.8, y+H/2, info, ha='right')

    # Skip connection
    enc_idx = 3 - i
    sc = '#D4A017' if 'BiFPN' in fusion else '#8B7500'
    harrow(enc_pos[enc_idx][0]+0.3, enc_pos[enc_idx][1],
           x-0.3, y+H/2, c=sc, lw=2.2, label=fusion)

    # Arrow to next decoder
    if i < 3:
        nl = lv - 1
        mid_x = dx[i]+W/2 - IND/2
        varrow(mid_x, y+H, ys[nl], c='#555', lw=1.2)

# ═══════════════════ HEAD ═════════════════════════════════════════════════
hd_y = ys[0] + H + 5
rbox(dx[3], hd_y, W, 2.5,
     "Output Head\nBN(32) → Conv3d(32 → 2, k=1)\n(B, 2, 125, 448, 448)",
     C_HEAD, fs=7, bold=True)
varrow(dx[3]+W/2, ys[0]+H, hd_y)

# ═══════════════════ LEGEND ═══════════════════════════════════════════════
lx, ly = 0, -2
ax.text(lx, ly+8.5, "Component Legend", fontsize=9, weight='bold', color='#333')

items = [
    (C_DW,   "DWSepConv3D — Depthwise (k=3, groups=C) + Pointwise (k=1) + BN   [~9× param reduction vs standard Conv3d]"),
    (C_RES,  "DepthwiseResBlock3D — [DWSep → DWSep] + Residual Skip + PReLU   [3 blocks = 6 DWSep convolutions per stage]"),
    (C_SE,   "SE Block — Squeeze-Excitation Channel Attention   [GAP → bottleneck FC → sigmoid → channel scaling]"),
    (C_BIFPN,"BiFPN — Learnable Weighted Skip Fusion + (1,3,3) Anisotropic Refine   [deep decoder stages 1-2]"),
    (C_ATTN, "Attention Gate — Spatial Gating with per-branch BN + (1,3,3) Refine   [shallow decoder stages 3-4]"),
    (C_UP,   "DWSepConvTranspose3D — Depthwise Transposed Conv (↑2×) + Pointwise + BN + PReLU"),
]

for j, (color, label) in enumerate(items):
    yy = ly + 7 - j * 1.3
    b = FancyBboxPatch((lx, yy-0.35), 1.3, 0.7, boxstyle="round,pad=0.08",
                       facecolor=color, edgecolor='#888', linewidth=0.4, alpha=0.9, zorder=3)
    ax.add_patch(b)
    ax.text(lx+1.8, yy, label, ha='left', va='center', fontsize=5.8, color='#333', zorder=4)

# ═══════════════════ SAVE ═════════════════════════════════════════════════
out = "/Users/ravi/AI-work/OptimizedUnet/scripts"
fig.savefig(f"{out}/seunet_architecture.pdf", dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(f"{out}/seunet_architecture.png", dpi=300, bbox_inches='tight', facecolor='white')
print(f"Saved: {out}/seunet_architecture.pdf")
print(f"Saved: {out}/seunet_architecture.png")
plt.close()
