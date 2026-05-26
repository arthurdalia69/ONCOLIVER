"""
ONCOLIVER — Test U-Net pour segmentation automatique de tumeur hépatique
=========================================================================
Script indépendant de ONCOLIVER_MAIN.m

Ce script :
  1. Charge les 40 frames recalées + le masque tumoral depuis resultats_perfusion_CT5.mat
  2. Construit un U-Net en PyTorch (architecture classique encodeur/décodeur)
  3. Entraîne le modèle sur les frames CT5 avec le masque manuel comme vérité terrain
  4. Teste la segmentation et compare avec le masque original
  5. Produit 3 figures de résultats

Auteurs : Arthur Dalia & Chloé Goettelmann — ESME Sudria 2025-2026
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')   # backend sans écran (indispensable hors GUI)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.io import loadmat
from scipy.ndimage import binary_dilation
from PIL import Image as PILImage
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
MAT_FILE     = "resultats_perfusion_CT5.mat"
OUTPUT_DIR   = "figures_unet"
N_EPOCHS     = 100      # nombre d'epochs d'entraînement
LR           = 3e-4     # learning rate
BATCH_SIZE   = 4        # taille du batch (petit = mises à jour plus fréquentes)
IMG_SIZE     = 128      # résolution d'entrée du U-Net (128 = 4x plus rapide que 256)
TRAIN_SPLIT  = 0.75     # 75% des frames pour entraînement, 25% pour test
THRESHOLD    = 0.35     # seuil de décision (plus bas car forte imbalance)
DEVICE       = torch.device('cpu')

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  ONCOLIVER — Test U-Net Segmentation Tumorale")
print("=" * 60)
print(f"  Epochs={N_EPOCHS}  LR={LR}  Batch={BATCH_SIZE}  IMG={IMG_SIZE}")

# ─── 1. CHARGEMENT DES DONNÉES ────────────────────────────────────────────────
print("\n[1/5] Chargement des données depuis", MAT_FILE)
mat = loadmat(MAT_FILE)

frames_recal = mat['framesRecal']           # (344, 344, 40)
mask1        = mat['mask1'].astype(bool)    # (344, 344) masque tumeur
n_frames     = frames_recal.shape[2]
img_h, img_w = frames_recal.shape[:2]

n_pos   = mask1.sum()
n_total = mask1.size
ratio   = n_pos / n_total
POS_WEIGHT = (1 - ratio) / ratio   # ≈ 24 pour 4 % de pixels positifs

print(f"  Frames recalées  : {frames_recal.shape}")
print(f"  Masque tumeur    : {mask1.shape} | {n_pos} pixels ({ratio*100:.1f}%)")
print(f"  pos_weight       : {POS_WEIGHT:.1f}  (correction déséquilibre)")

# Normalisation 0-1 par frame
frames_norm = np.zeros_like(frames_recal, dtype=np.float32)
for k in range(n_frames):
    f = frames_recal[:, :, k].astype(np.float32)
    f_min, f_max = f.min(), f.max()
    frames_norm[:, :, k] = (f - f_min) / (f_max - f_min + 1e-8)

# Redimensionnement à IMG_SIZE
def resize_frame(frame, size):
    img = PILImage.fromarray((frame * 255).astype(np.uint8))
    img = img.resize((size, size), PILImage.BILINEAR)
    return np.array(img).astype(np.float32) / 255.0

def resize_mask(mask, size):
    img = PILImage.fromarray(mask.astype(np.uint8) * 255)
    img = img.resize((size, size), PILImage.NEAREST)
    return (np.array(img) > 127).astype(np.float32)

frames_resized = np.stack([resize_frame(frames_norm[:,:,k], IMG_SIZE) for k in range(n_frames)])
mask_resized   = resize_mask(mask1, IMG_SIZE)

print(f"  Frames redim.    : {frames_resized.shape}")
print(f"  Masque redim.    : {mask_resized.shape} | {mask_resized.sum():.0f} pixels")

# ─── 2. DATASET ───────────────────────────────────────────────────────────────
class CTDataset(Dataset):
    def __init__(self, frames, mask, augment=False):
        self.frames  = frames
        self.mask    = mask
        self.augment = augment

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        img = self.frames[idx].copy()
        msk = self.mask.copy()

        if self.augment:
            # Flip horizontal
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
                msk = np.fliplr(msk).copy()
            # Flip vertical
            if np.random.rand() > 0.5:
                img = np.flipud(img).copy()
                msk = np.flipud(msk).copy()
            # Rotation 90° aléatoire
            k_rot = np.random.randint(0, 4)
            img = np.rot90(img, k_rot).copy()
            msk = np.rot90(msk, k_rot).copy()
            # Variation de contraste
            img = np.clip(img * (0.8 + 0.4 * np.random.rand()), 0, 1).astype(np.float32)
            # Bruit gaussien léger
            img = np.clip(img + 0.02 * np.random.randn(*img.shape), 0, 1).astype(np.float32)

        img_t = torch.from_numpy(img).unsqueeze(0)   # (1, H, W)
        msk_t = torch.from_numpy(msk).unsqueeze(0)   # (1, H, W)
        return img_t, msk_t

# Split train/test
n_train = int(n_frames * TRAIN_SPLIT)
idx_all = np.arange(n_frames)
np.random.seed(42)
np.random.shuffle(idx_all)
idx_train = idx_all[:n_train]
idx_test  = idx_all[n_train:]

ds_train = CTDataset(frames_resized[idx_train], mask_resized, augment=True)
ds_test  = CTDataset(frames_resized[idx_test],  mask_resized, augment=False)

dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
dl_test  = DataLoader(ds_test,  batch_size=1, shuffle=False)

print(f"\n[2/5] Dataset : {n_train} frames train | {len(idx_test)} frames test")

# ─── 3. ARCHITECTURE U-NET ────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    """Bloc Conv→BN→ReLU → Conv→BN→ReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    """
    U-Net classique adapté pour segmentation binaire.
    Entrée  : (B, 1, H, W)
    Sortie  : (B, 1, H, W)  — logits (sans sigmoid, pour BCEWithLogitsLoss)
    """
    def __init__(self, features=[16, 32, 64, 128]):  # réduit pour CPU
        super().__init__()
        self.enc1 = DoubleConv(1,           features[0])
        self.enc2 = DoubleConv(features[0], features[1])
        self.enc3 = DoubleConv(features[1], features[2])
        self.enc4 = DoubleConv(features[2], features[3])
        self.bottleneck = DoubleConv(features[3], features[3]*2)
        self.pool = nn.MaxPool2d(2)

        self.up4  = nn.ConvTranspose2d(features[3]*2, features[3], 2, stride=2)
        self.dec4 = DoubleConv(features[3]*2, features[3])
        self.up3  = nn.ConvTranspose2d(features[3],   features[2], 2, stride=2)
        self.dec3 = DoubleConv(features[2]*2, features[2])
        self.up2  = nn.ConvTranspose2d(features[2],   features[1], 2, stride=2)
        self.dec2 = DoubleConv(features[1]*2, features[1])
        self.up1  = nn.ConvTranspose2d(features[1],   features[0], 2, stride=2)
        self.dec1 = DoubleConv(features[0]*2, features[0])

        self.final = nn.Conv2d(features[0], 1, 1)  # logits (pas de sigmoid ici)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.final(d1)   # logits bruts

model = UNet(features=[16, 32, 64, 128]).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\n[3/5] U-Net : {n_params:,} paramètres")

# Initialisation des biais finaux pour corriger le déséquilibre dès le départ
# => biais = log(ratio) pour que sigmoid(biais) ≈ ratio de pixels positifs
with torch.no_grad():
    model.final.bias.data.fill_(float(np.log(ratio / (1 - ratio))))

# ─── 4. ENTRAÎNEMENT ──────────────────────────────────────────────────────────
# BCEWithLogitsLoss avec pos_weight (numériquement plus stable que BCELoss + sigmoid)
bce_loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor([POS_WEIGHT], dtype=torch.float32)
)

def dice_loss_from_logits(logits, target, smooth=1.0):
    pred = torch.sigmoid(logits)
    pred_f   = pred.view(-1)
    target_f = target.view(-1)
    intersection = (pred_f * target_f).sum()
    return 1 - (2 * intersection + smooth) / (pred_f.sum() + target_f.sum() + smooth)

def combined_loss(logits, target):
    bce  = bce_loss_fn(logits, target)
    dice = dice_loss_from_logits(logits, target)
    return 0.5 * bce + 0.5 * dice

optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)

print(f"\n[4/5] Entraînement : {N_EPOCHS} epochs...")
train_losses = []
val_dices    = []

for epoch in range(N_EPOCHS):
    # ── TRAIN
    model.train()
    epoch_loss = 0.0
    for imgs, masks in dl_train:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = combined_loss(logits, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
    scheduler.step()
    avg_loss = epoch_loss / len(dl_train)
    train_losses.append(avg_loss)

    # ── VALIDATION Dice
    model.eval()
    dices = []
    with torch.no_grad():
        for imgs, masks in dl_test:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits   = model(imgs)
            pred_prob = torch.sigmoid(logits)
            pred_bin  = (pred_prob > THRESHOLD).float()
            inter = (pred_bin * masks).sum().item()
            union = pred_bin.sum().item() + masks.sum().item()
            dices.append(2 * inter / (union + 1e-8))
    avg_dice = np.mean(dices)
    val_dices.append(avg_dice)

    print(f"  Epoch {epoch+1:3d}/{N_EPOCHS} | Loss: {avg_loss:.4f} | Val Dice: {avg_dice:.4f}")

print(f"\n  Dice final : {val_dices[-1]:.4f}  |  Best Dice : {max(val_dices):.4f}")

# ─── 5. RÉSULTATS ET FIGURES ──────────────────────────────────────────────────
print("\n[5/5] Génération des figures...")
model.eval()

# Prédictions sur toutes les frames
all_preds     = []
all_probs     = []
with torch.no_grad():
    for k in range(n_frames):
        img_t  = torch.from_numpy(frames_resized[k]).unsqueeze(0).unsqueeze(0).to(DEVICE)
        logits = model(img_t)
        prob   = torch.sigmoid(logits).squeeze().cpu().numpy()
        pred   = (prob > THRESHOLD).astype(np.float32)
        all_probs.append(prob)
        all_preds.append(pred)

# ── FIGURE 1 : Courbes d'entraînement ─────────────────────────────────────────
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig1.suptitle("U-Net ONCOLIVER — Courbes d'entraînement (CT5)", fontsize=13, fontweight='bold')

ax1.plot(train_losses, 'b-', linewidth=2, label='Loss combinée (BCE + Dice)')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.set_title("Perte d'entraînement"); ax1.grid(True, alpha=0.3); ax1.legend()

ax2.plot(val_dices, 'g-', linewidth=2, label='Dice score (frames test)')
ax2.axhline(y=0.7, color='orange', linestyle='--', alpha=0.7, label='Seuil bon (0.7)')
ax2.axhline(y=0.9, color='red',    linestyle='--', alpha=0.7, label='Seuil excellent (0.9)')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Dice Score')
ax2.set_title('Score Dice sur frames test'); ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 1); ax2.legend()

plt.tight_layout()
fig1_path = os.path.join(OUTPUT_DIR, '01_training_curves.png')
plt.savefig(fig1_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Figure 1 sauvegardée : {fig1_path}")

# ── FIGURE 2 : Comparaison 6 frames ───────────────────────────────────────────
frames_to_show = [0, 5, 10, 15, 20, 30]
fig2, axes = plt.subplots(3, 6, figsize=(18, 9))
fig2.suptitle("Comparaison : Masque MATLAB vs U-Net — 6 frames CT5", fontsize=13, fontweight='bold')

for col, fidx in enumerate(frames_to_show):
    img      = frames_resized[fidx]
    pred_bin = all_preds[fidx]
    dice_val = 2*((pred_bin*mask_resized).sum()) / (pred_bin.sum()+mask_resized.sum()+1e-8)

    axes[0, col].imshow(img, cmap='gray'); axes[0, col].axis('off')
    axes[0, col].set_title(f'Frame {fidx+1}', fontsize=10)
    if col == 0: axes[0, col].set_ylabel('Image CT', fontsize=9)

    axes[1, col].imshow(img, cmap='gray'); axes[1, col].axis('off')
    axes[1, col].contour(mask_resized, levels=[0.5], colors=['cyan'], linewidths=2)
    axes[1, col].set_title(f'Dice={dice_val:.2f}', fontsize=9)
    if col == 0: axes[1, col].set_ylabel('Masque MATLAB\n(vérité terrain)', fontsize=9)

    axes[2, col].imshow(img, cmap='gray'); axes[2, col].axis('off')
    axes[2, col].contour(pred_bin, levels=[0.5], colors=['red'], linewidths=2)
    if pred_bin.sum() == 0:
        axes[2, col].set_title('(rien détecté)', fontsize=8, color='red')
    if col == 0: axes[2, col].set_ylabel('Prédiction U-Net', fontsize=9)

cyan_patch = mpatches.Patch(color='cyan', label='Masque MATLAB (vérité terrain)')
red_patch  = mpatches.Patch(color='red',  label='Prédiction U-Net')
fig2.legend(handles=[cyan_patch, red_patch], loc='lower center', ncol=2, fontsize=11,
            bbox_to_anchor=(0.5, 0.01))
plt.tight_layout(rect=[0, 0.05, 1, 1])
fig2_path = os.path.join(OUTPUT_DIR, '02_segmentation_comparison.png')
plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Figure 2 sauvegardée : {fig2_path}")

# ── FIGURE 3 : Analyse TP/FP/FN ───────────────────────────────────────────────
dices_all = []
for k in range(n_frames):
    pb = all_preds[k]
    d  = 2*((pb*mask_resized).sum()) / (pb.sum()+mask_resized.sum()+1e-8)
    dices_all.append(d)

best_frame  = int(np.argmax(dices_all))
worst_frame = int(np.argmin(dices_all))

fig3, axes3 = plt.subplots(2, 4, figsize=(16, 8))
fig3.suptitle("U-Net — Analyse TP/FP/FN (meilleure et pire frame)", fontsize=13, fontweight='bold')

for row, (fidx, label) in enumerate([
    (best_frame,  f'Meilleure (Frame {best_frame+1}, Dice={dices_all[best_frame]:.3f})'),
    (worst_frame, f'Pire (Frame {worst_frame+1}, Dice={dices_all[worst_frame]:.3f})')
]):
    img      = frames_resized[fidx]
    prob_map = all_probs[fidx]
    pred_bin = all_preds[fidx]

    TP = (pred_bin * mask_resized).astype(bool)
    FP = (pred_bin * (1 - mask_resized)).astype(bool)
    FN = ((1 - pred_bin) * mask_resized).astype(bool)

    overlay = np.stack([img, img, img], axis=-1).astype(np.float32)
    overlay[TP] = [0.0, 0.8, 0.0]
    overlay[FP] = [0.8, 0.0, 0.0]
    overlay[FN] = [0.0, 0.0, 0.9]

    axes3[row, 0].imshow(img, cmap='gray'); axes3[row, 0].axis('off')
    axes3[row, 0].set_title(label, fontsize=9)

    axes3[row, 1].imshow(img, cmap='gray'); axes3[row, 1].axis('off')
    axes3[row, 1].contour(mask_resized, levels=[0.5], colors=['cyan'], linewidths=2)
    axes3[row, 1].set_title('Masque MATLAB', fontsize=9)

    axes3[row, 2].imshow(img, cmap='gray'); axes3[row, 2].axis('off')
    axes3[row, 2].imshow(prob_map, cmap='hot', alpha=0.5, vmin=0, vmax=1)
    axes3[row, 2].set_title('Carte probabilité U-Net', fontsize=9)

    axes3[row, 3].imshow(np.clip(overlay, 0, 1)); axes3[row, 3].axis('off')
    axes3[row, 3].set_title('Vert=TP | Rouge=FP | Bleu=FN', fontsize=9)

tp_p = mpatches.Patch(color='green', label='Vrai Positif (correct)')
fp_p = mpatches.Patch(color='red',   label='Faux Positif (détection erronée)')
fn_p = mpatches.Patch(color='blue',  label='Faux Négatif (zone manquée)')
fig3.legend(handles=[tp_p, fp_p, fn_p], loc='lower center', ncol=3, fontsize=10,
            bbox_to_anchor=(0.5, 0.01))
plt.tight_layout(rect=[0, 0.07, 1, 1])
fig3_path = os.path.join(OUTPUT_DIR, '03_error_analysis.png')
plt.savefig(fig3_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Figure 3 sauvegardée : {fig3_path}")

# ── RÉSUMÉ ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RÉSULTATS U-NET CT5")
print("=" * 60)
print(f"  Architecture    : U-Net 4 niveaux ({n_params:,} params)")
print(f"  Données         : {n_frames} frames ({n_train} train / {len(idx_test)} test)")
print(f"  Correction      : pos_weight = {POS_WEIGHT:.1f} (déséquilibre 1:{POS_WEIGHT:.0f})")
print(f"  Loss finale     : {train_losses[-1]:.4f}")
print(f"  Dice moyen      : {np.mean(dices_all):.4f}")
print(f"  Meilleure frame : Frame {best_frame+1}  → Dice = {dices_all[best_frame]:.4f}")
print(f"  Pire frame      : Frame {worst_frame+1} → Dice = {dices_all[worst_frame]:.4f}")
print(f"\n  Figures → {OUTPUT_DIR}/")
print("=" * 60)

# Sauvegarde du modèle
model_path = os.path.join(OUTPUT_DIR, 'unet_ct5.pth')
torch.save({'model_state': model.state_dict(),
            'pos_weight': POS_WEIGHT,
            'threshold':  THRESHOLD,
            'img_size':   IMG_SIZE,
            'dice_mean':  float(np.mean(dices_all)),
            'dice_best':  float(max(dices_all))}, model_path)
print(f"\n  Modèle sauvegardé : {model_path}")
print("DONE")
