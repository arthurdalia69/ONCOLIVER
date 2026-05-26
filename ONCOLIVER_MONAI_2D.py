"""
ONCOLIVER — Swin UNETR sur frame 2D pic d'enhancement
======================================================
Approche corrigée : on prend la SEULE frame de pic de contraste
(tumeur la plus visible), on la réplique 96x pour créer un volume
3D cohérent, et on laisse le modèle reconnaître le foie par sa forme.

Auteurs : Arthur Dalia & Chloé Goettelmann — ESME Sudria 2025-2026
"""

import os, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.io import loadmat
import torch
import torch.nn.functional as F
warnings.filterwarnings('ignore')

MAT_FILE   = "resultats_perfusion_CT5.mat"
BUNDLE_DIR = "monai_bundles/swin_unetr_btcv_segmentation"
OUTPUT_DIR = "figures_monai2d"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LIVER_LABEL = 6
DEVICE = torch.device('cpu')

print("=" * 65)
print("  ONCOLIVER — Swin UNETR sur frame 2D (pic d'enhancement)")
print("=" * 65)

# ─── 1. CHARGEMENT ────────────────────────────────────────────────
print("\n[1/5] Chargement CT5...")
mat          = loadmat(MAT_FILE)
frames_recal = mat['framesRecal'].astype(np.float32)
mask1        = mat['mask1'].astype(bool)
n_frames     = frames_recal.shape[2]

pic_frame = int(np.squeeze(mat.get('picFrame1', np.array([[20]])))) - 1
pic_frame = max(0, min(pic_frame, n_frames-1))
print(f"  Frame pic : {pic_frame+1}/{n_frames}")

frame_pic = frames_recal[:, :, pic_frame]   # (344, 344)
print(f"  Valeurs   : min={frame_pic.min():.0f}  max={frame_pic.max():.0f}  mean={frame_pic.mean():.0f}")

# ─── 2. PRÉTRAITEMENT ─────────────────────────────────────────────
print("\n[2/5] Prétraitement...")

# Normalisation vers [0,1] — le modèle attend des intensités normalisées
HU_MIN, HU_MAX = frame_pic.min(), frame_pic.max()
frame_norm = (frame_pic - HU_MIN) / (HU_MAX - HU_MIN + 1e-8)

# Créer un volume 3D en répliquant la frame 96 fois sur l'axe z
# → le modèle voit la MÊME coupe anatomique en haut/milieu/bas du foie
N_SLICES = 96
vol_2d = np.stack([frame_norm] * N_SLICES, axis=-1)   # (344, 344, 96)
print(f"  Volume répliqué : {vol_2d.shape}  (même frame × {N_SLICES})")

from monai.transforms import Resize
IMG_SIZE = 96
resizer = Resize(spatial_size=(IMG_SIZE, IMG_SIZE, IMG_SIZE), mode='trilinear')

vol_tensor = torch.from_numpy(vol_2d).unsqueeze(0)    # (1, 344, 344, 96)
vol_96     = resizer(vol_tensor)                       # (1, 96, 96, 96)
vol_input  = vol_96.unsqueeze(0).to(DEVICE)           # (1, 1, 96, 96, 96)
print(f"  Tenseur d'entrée : {vol_input.shape}")

# ─── 3. CHARGEMENT MODÈLE ─────────────────────────────────────────
print("\n[3/5] Chargement Swin UNETR...")
from monai.networks.nets import SwinUNETR

model = SwinUNETR(
    img_size=    (96, 96, 96),
    in_channels= 1,
    out_channels=14,
    feature_size=48,
    use_checkpoint=False
).to(DEVICE)

model_path = os.path.join(BUNDLE_DIR, "models", "model.pt")
checkpoint = torch.load(model_path, map_location=DEVICE)
if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
    state_dict = checkpoint['state_dict']
elif isinstance(checkpoint, dict) and 'net' in checkpoint:
    state_dict = checkpoint['net']
else:
    state_dict = checkpoint
state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(state_dict, strict=False)
model.eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"  ✅ Modèle chargé : {n_params:,} paramètres")

# ─── 4. INFÉRENCE ─────────────────────────────────────────────────
print("\n[4/5] Inférence...")

with torch.no_grad():
    logits = model(vol_input)   # (1, 14, 96, 96, 96)

pred_seg = torch.argmax(logits, dim=1).squeeze().cpu().numpy()  # (96, 96, 96)
prob_all = F.softmax(logits[0], dim=0).cpu().numpy()            # (14, 96, 96, 96)

label_names = {0:'bg',1:'spleen',2:'rKidney',3:'lKidney',4:'gallbladder',
               5:'esophagus',6:'LIVER',7:'stomach',8:'aorta',9:'IVC',
               10:'portal_vein',11:'pancreas',12:'adrenal_R',13:'adrenal_L'}
unique_labels = np.unique(pred_seg)
detected = [label_names.get(int(l),'?') for l in unique_labels]
print(f"  Structures détectées : {detected}")

# Masque foie — on prend la slice centrale (milieu du volume)
liver_3d   = (pred_seg == LIVER_LABEL).astype(np.float32)
liver_mid  = liver_3d[:, :, IMG_SIZE//2]   # slice centrale (96,96)
prob_liver = prob_all[LIVER_LABEL, :, :, IMG_SIZE//2]  # probabilité foie

print(f"  Foie (slice centrale) : {liver_mid.sum():.0f} pixels sur 96×96")

# Redimensionner vers 344×344 pour comparaison avec mask1
from PIL import Image as PILImage
liver_344 = np.array(
    PILImage.fromarray((liver_mid * 255).astype(np.uint8)).resize((344, 344), PILImage.NEAREST)
) > 127
prob_344 = np.array(
    PILImage.fromarray((prob_liver * 255).astype(np.uint8)).resize((344, 344), PILImage.BILINEAR)
).astype(np.float32) / 255.0

print(f"  Foie redim. 344×344   : {liver_344.sum()} pixels")

# Évaluation
inter    = (liver_344 & mask1).sum()
coverage = inter / (mask1.sum() + 1e-8)
print(f"  Tumeur MATLAB couverte par foie : {inter}/{mask1.sum()} pixels ({coverage*100:.1f}%)")

# ─── 5. FIGURES ───────────────────────────────────────────────────
print("\n[5/5] Figures...")

fv = (frame_pic - frame_pic.min()) / (frame_pic.max() - frame_pic.min() + 1e-8)

# Figure 1 — comparaison principale
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle(
    f"Swin UNETR BTCV (62M params, 50 patients) — Frame pic CT5 (2D→3D)\n"
    f"Structures : {', '.join(detected)}",
    fontsize=11, fontweight='bold')

axes[0].imshow(fv, cmap='gray'); axes[0].axis('off')
axes[0].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
axes[0].set_title(f'Frame pic {pic_frame+1}\n(cyan = tumeur MATLAB)')

axes[1].imshow(fv, cmap='gray'); axes[1].axis('off')
axes[1].contour(liver_344.astype(float), levels=[0.5], colors=['orange'], linewidths=2)
axes[1].set_title(f'Foie — Swin UNETR\n({liver_344.sum()} pixels)')

axes[2].imshow(fv, cmap='gray'); axes[2].axis('off')
axes[2].contour(liver_344.astype(float), levels=[0.5], colors=['orange'], linewidths=2)
axes[2].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
axes[2].set_title(f'Superposition\nCouverture tumeur : {coverage*100:.0f}%')

axes[3].imshow(fv, cmap='gray'); axes[3].axis('off')
axes[3].imshow(prob_344, cmap='hot', alpha=0.5, vmin=0, vmax=1)
axes[3].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
axes[3].set_title('Proba "Foie"\n(rouge=haute confiance)')

cyan_p = mpatches.Patch(color='cyan',   label='Tumeur MATLAB (vérité terrain)')
oran_p = mpatches.Patch(color='orange', label='Foie — Swin UNETR pré-entraîné')
fig.legend(handles=[cyan_p, oran_p], loc='lower center', ncol=2, fontsize=10,
           bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=[0, 0.07, 1, 1])
p1 = os.path.join(OUTPUT_DIR, '01_swinunetr_2d_liver.png')
plt.savefig(p1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ {p1}")

# Figure 2 — heatmap toutes les classes détectées
n_detected = len([l for l in unique_labels if l != 0])
if n_detected > 0:
    fig2, axes2 = plt.subplots(2, min(n_detected+1, 7), figsize=(min((n_detected+1)*3, 21), 7))
    fig2.suptitle("Probabilités par structure — Swin UNETR BTCV sur CT5", fontsize=12, fontweight='bold')
    if axes2.ndim == 1:
        axes2 = axes2.reshape(1, -1)

    col = 0
    # CT brut
    axes2[0, col].imshow(fv, cmap='gray'); axes2[0, col].axis('off')
    axes2[0, col].set_title('CT brut', fontsize=9)
    axes2[1, col].imshow(fv, cmap='gray'); axes2[1, col].axis('off')
    axes2[1, col].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
    axes2[1, col].set_title('+ tumeur MATLAB', fontsize=9)
    col += 1

    for lbl in unique_labels:
        if lbl == 0 or col >= axes2.shape[1]:
            continue
        prob_l = prob_all[int(lbl), :, :, IMG_SIZE//2]
        prob_l_344 = np.array(
            PILImage.fromarray((prob_l*255).astype(np.uint8)).resize((344,344), PILImage.BILINEAR)
        ).astype(np.float32) / 255.0

        axes2[0, col].imshow(fv, cmap='gray')
        axes2[0, col].imshow(prob_l_344, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        axes2[0, col].axis('off')
        axes2[0, col].set_title(label_names.get(int(lbl), str(lbl)), fontsize=9,
                                color='red' if int(lbl)==LIVER_LABEL else 'black',
                                fontweight='bold' if int(lbl)==LIVER_LABEL else 'normal')

        seg_l = (pred_seg[..., IMG_SIZE//2] == int(lbl))
        seg_l_344 = np.array(
            PILImage.fromarray((seg_l.astype(np.uint8)*255)).resize((344,344), PILImage.NEAREST)
        ) > 127
        axes2[1, col].imshow(fv, cmap='gray')
        if seg_l_344.sum() > 0:
            axes2[1, col].contour(seg_l_344.astype(float), levels=[0.5], colors=['yellow'], linewidths=2)
        if int(lbl) == LIVER_LABEL:
            axes2[1, col].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
        axes2[1, col].axis('off')
        axes2[1, col].set_title(f'{seg_l_344.sum()} px', fontsize=8)
        col += 1

    for ax in axes2.flat:
        ax.set_visible(True)
    plt.tight_layout()
    p2 = os.path.join(OUTPUT_DIR, '02_all_structures.png')
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ {p2}")

print("\n" + "=" * 65)
print("  RÉSULTATS")
print("=" * 65)
print(f"  Modèle      : Swin UNETR BTCV ({n_params:,} params)")
print(f"  Entrée      : Frame pic {pic_frame+1} répliquée 96× → volume 96³")
print(f"  Structures  : {detected}")
print(f"  Foie prédit : {liver_344.sum()} pixels (344×344)")
print(f"  Couverture  : {coverage*100:.1f}% de la tumeur MATLAB dans le foie")
if coverage > 0.5:
    print(f"  ✅ La tumeur est DANS la zone foie prédite !")
elif coverage > 0:
    print(f"  ⚠ Overlap partiel : {coverage*100:.1f}%")
else:
    print(f"  ❌ Aucun overlap — domain gap trop important")
print("=" * 65)
print("\nDONE")
