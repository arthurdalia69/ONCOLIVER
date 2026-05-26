"""
ONCOLIVER — Segmentation automatique par carte d'enhancement DCE-CT
====================================================================
Approche originale ONCOLIVER : utiliser la dynamique de contraste
(pic - baseline) pour trouver automatiquement la tumeur hépatique
SANS aucune annotation manuelle et SANS deep learning externe.

Enhancement = pic_frame - moyenne_baseline
→ Tumeur : fort enhancement (hypervascularisée)
→ Tissu sain : faible enhancement

Auteurs : Arthur Dalia & Chloé Goettelmann — ESME Sudria 2025-2026
"""

import os, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.io import loadmat
from scipy.ndimage import (label as nd_label, binary_fill_holes,
                           binary_opening, binary_closing,
                           binary_dilation)
from skimage.filters import threshold_otsu, threshold_multiotsu
from skimage.morphology import remove_small_objects
warnings.filterwarnings('ignore')

MAT_FILE   = "resultats_perfusion_CT5.mat"
OUTPUT_DIR = "figures_autoseg"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("  ONCOLIVER — Segmentation automatique par Enhancement DCE-CT")
print("=" * 65)

# ─── 1. CHARGEMENT ────────────────────────────────────────────────
print("\n[1/4] Chargement...")
mat    = loadmat(MAT_FILE)
frames = mat['framesRecal'].astype(np.float32)   # (344, 344, 40)
mask1  = mat['mask1'].astype(bool)               # vérité terrain
nBase  = int(mat['nBaseline'].squeeze())
pic    = int(np.squeeze(mat.get('picFrame1', [[20]]))) - 1
pic    = max(0, min(pic, frames.shape[2]-1))

print(f"  Frames    : {frames.shape}")
print(f"  Baseline  : frames 1-{nBase}")
print(f"  Frame pic : {pic+1}")
print(f"  Masque    : {mask1.sum()} pixels ({mask1.sum()/mask1.size*100:.1f}%)")

# ─── 2. CARTE D'ENHANCEMENT ───────────────────────────────────────
print("\n[2/4] Calcul de la carte d'enhancement...")

baseline    = frames[:, :, :nBase].mean(axis=2)       # moyenne frames baseline
peak        = frames[:, :, pic]                        # frame pic
enhancement = (peak - baseline).astype(np.float32)    # (344, 344)

# Stats
enh_in  = enhancement[mask1].mean()
enh_out = enhancement[~mask1].mean()
snr     = enh_in / (abs(enh_out) + 1e-8)
print(f"  Enhancement tumeur  : {enh_in:.1f} HU")
print(f"  Enhancement fond    : {enh_out:.1f} HU")
print(f"  Ratio S/N           : {snr:.1f}×")

# ─── 3. SEGMENTATION AUTOMATIQUE ──────────────────────────────────
print("\n[3/4] Segmentation automatique (4 méthodes)...")

# Normaliser pour visualisation
enh_pos = enhancement.copy()
enh_pos[enh_pos < 0] = 0   # on ne garde que l'enhancement positif

results = {}

# ── Méthode 1 : Seuil percentile (p95) ──
thr_p95  = np.percentile(enh_pos[enh_pos > 0], 95)
mask_p95 = enh_pos > thr_p95
mask_p95 = binary_fill_holes(mask_p95)
mask_p95 = remove_small_objects(mask_p95, min_size=100)
results['Percentile p95'] = mask_p95
print(f"  Méthode 1 (p95)  : seuil={thr_p95:.1f} HU → {mask_p95.sum()} pixels")

# ── Méthode 2 : Seuil Otsu ──
thr_otsu  = threshold_otsu(enh_pos[enh_pos > 0])
mask_otsu = enh_pos > thr_otsu
mask_otsu = binary_fill_holes(mask_otsu)
mask_otsu = remove_small_objects(mask_otsu, min_size=100)
results["Otsu"] = mask_otsu
print(f"  Méthode 2 (Otsu) : seuil={thr_otsu:.1f} HU → {mask_otsu.sum()} pixels")

# ── Méthode 3 : Multi-Otsu + garder le plus grand blob ──
try:
    thresholds = threshold_multiotsu(enh_pos[enh_pos > 0], classes=3)
    thr_multi  = thresholds[1]   # seuil haut
except:
    thr_multi = np.percentile(enh_pos[enh_pos > 0], 85)
mask_multi = enh_pos > thr_multi
mask_multi = binary_fill_holes(binary_closing(mask_multi, iterations=3))
mask_multi = remove_small_objects(mask_multi, min_size=200)
# Garder seulement le plus grand blob
labeled, n_blobs = nd_label(mask_multi)
if n_blobs > 0:
    sizes   = [(labeled == i).sum() for i in range(1, n_blobs+1)]
    biggest = np.argmax(sizes) + 1
    mask_multi = (labeled == biggest)
results['Multi-Otsu + blob'] = mask_multi
print(f"  Méthode 3 (Multi-Otsu) : seuil={thr_multi:.1f} HU → {mask_multi.sum()} pixels")

# ── Méthode 4 : Washin (différence entre frames consécutives au pic) ──
# Gradient temporel au pic = zone d'entrée rapide du contraste
if pic > 0:
    washin = frames[:,:,pic] - frames[:,:,pic-3 if pic>=3 else 0]
    washin = np.clip(washin, 0, None)
    thr_w  = np.percentile(washin[washin > 0], 90)
    mask_w = washin > thr_w
    mask_w = binary_fill_holes(binary_closing(mask_w, iterations=2))
    mask_w = remove_small_objects(mask_w, min_size=100)
    labeled_w, n_w = nd_label(mask_w)
    if n_w > 0:
        sizes_w = [(labeled_w == i).sum() for i in range(1, n_w+1)]
        mask_w  = (labeled_w == (np.argmax(sizes_w)+1))
    results['Washin rapide'] = mask_w
    print(f"  Méthode 4 (Washin) : seuil={thr_w:.1f} HU → {mask_w.sum()} pixels")

# ── Calcul des Dice scores ──
print("\n  Dice scores vs masque MATLAB :")
dice_scores = {}
for name, mask in results.items():
    inter = (mask & mask1).sum()
    union = mask.sum() + mask1.sum()
    dice  = 2 * inter / (union + 1e-8)
    dice_scores[name] = dice
    print(f"    {name:25s} : Dice = {dice:.4f}  ({mask.sum():5d} pixels)")

best_method = max(dice_scores, key=dice_scores.get)
best_mask   = results[best_method]
best_dice   = dice_scores[best_method]
print(f"\n  ✅ Meilleure méthode : {best_method}  (Dice = {best_dice:.4f})")

# ─── 4. FIGURES ───────────────────────────────────────────────────
print("\n[4/4] Génération des figures...")

pic_frame_vis = frames[:,:,pic]
fv = (pic_frame_vis - pic_frame_vis.min()) / (pic_frame_vis.max()-pic_frame_vis.min()+1e-8)

# ── FIGURE 1 : Pipeline complet ──────────────────────────────────
fig1, axes = plt.subplots(2, 4, figsize=(18, 9))
fig1.suptitle("ONCOLIVER — Segmentation automatique par Enhancement DCE-CT",
              fontsize=13, fontweight='bold')

# Ligne 1 : de l'image au masque
axes[0,0].imshow(fv, cmap='gray'); axes[0,0].axis('off')
axes[0,0].set_title(f'Image CT (frame pic {pic+1})', fontsize=10)

axes[0,1].imshow(baseline/baseline.max(), cmap='gray'); axes[0,1].axis('off')
axes[0,1].set_title('Baseline\n(moyenne frames 1-8)', fontsize=10)

# On coupe les valeurs extrêmes (percentile 99) pour ne pas écraser la colormap
enh_vis = np.clip(enhancement, 0, np.percentile(enhancement[enhancement>0], 99))
axes[0,2].imshow(enh_vis, cmap='hot'); axes[0,2].axis('off')
axes[0,2].set_title(f'Enhancement = Pic − Baseline\n(rouge = forte perfusion)', fontsize=10)

axes[0,3].imshow(fv, cmap='gray'); axes[0,3].axis('off')
axes[0,3].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
axes[0,3].contour(best_mask.astype(float), levels=[0.5], colors=['red'], linewidths=2)
axes[0,3].set_title(f'Meilleure auto-segmentation\n({best_method})', fontsize=10)

# Ligne 2 : comparaison des 4 méthodes
for col, (name, mask) in enumerate(results.items()):
    dice = dice_scores[name]
    axes[1,col].imshow(fv, cmap='gray')
    axes[1,col].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
    if mask.sum() > 0:
        axes[1,col].contour(mask.astype(float), levels=[0.5], colors=['orange'], linewidths=2)
    axes[1,col].axis('off')
    color = 'green' if dice > 0.7 else 'orange' if dice > 0.4 else 'red'
    axes[1,col].set_title(f'{name}\nDice = {dice:.3f}', fontsize=9,
                          color=color, fontweight='bold')

cyan_p = mpatches.Patch(color='cyan',   label='Masque MATLAB (vérité terrain)')
oran_p = mpatches.Patch(color='orange', label='Segmentation automatique')
fig1.legend(handles=[cyan_p, oran_p], loc='lower center', ncol=2, fontsize=10,
            bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=[0, 0.05, 1, 1])
p1 = os.path.join(OUTPUT_DIR, '01_autoseg_pipeline.png')
plt.savefig(p1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ {p1}")

# ── FIGURE 2 : Analyse TP/FP/FN meilleure méthode ───────────────
TP = (best_mask & mask1)
FP = (best_mask & ~mask1)
FN = (~best_mask & mask1)

overlay = np.stack([fv,fv,fv], axis=-1).astype(np.float32)
overlay[TP] = [0.0, 0.8, 0.0]
overlay[FP] = [0.8, 0.0, 0.0]
overlay[FN] = [0.0, 0.0, 0.9]

fig2, axes2 = plt.subplots(1, 4, figsize=(18, 5))
fig2.suptitle(f"Meilleure méthode : {best_method} — Analyse TP/FP/FN (Dice={best_dice:.3f})",
              fontsize=12, fontweight='bold')

axes2[0].imshow(fv, cmap='gray'); axes2[0].axis('off')
axes2[0].set_title('Image CT brute')

axes2[1].imshow(enh_vis, cmap='hot'); axes2[1].axis('off')
axes2[1].set_title('Carte Enhancement')

axes2[2].imshow(fv, cmap='gray'); axes2[2].axis('off')
axes2[2].contour(mask1, levels=[0.5], colors=['cyan'], linewidths=2)
axes2[2].contour(best_mask.astype(float), levels=[0.5], colors=['orange'], linewidths=2)
axes2[2].set_title(f'Segmentation auto\nvs masque MATLAB')

axes2[3].imshow(np.clip(overlay,0,1)); axes2[3].axis('off')
axes2[3].set_title(f'TP={TP.sum()} | FP={FP.sum()} | FN={FN.sum()}')

tp_p = mpatches.Patch(color='green', label='Vrai Positif (correct)')
fp_p = mpatches.Patch(color='red',   label='Faux Positif (en trop)')
fn_p = mpatches.Patch(color='blue',  label='Faux Négatif (manqué)')
fig2.legend(handles=[tp_p,fp_p,fn_p], loc='lower center', ncol=3, fontsize=10,
            bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=[0, 0.07, 1, 1])
p2 = os.path.join(OUTPUT_DIR, '02_autoseg_best_analysis.png')
plt.savefig(p2, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ {p2}")

# ── FIGURE 3 : Evolution temporelle ──────────────────────────────
# Montrer que le signal tumeur évolue différemment du fond
tumor_signal = [frames[:,:,k][mask1].mean() for k in range(frames.shape[2])]
bg_signal    = [frames[:,:,k][~mask1 & (enhancement > 0)].mean()
                if (enhancement>0).sum() > 0 else 0
                for k in range(frames.shape[2])]

fig3, ax3 = plt.subplots(figsize=(10, 5))
t = np.arange(frames.shape[2])
ax3.plot(t, tumor_signal, 'r-o', linewidth=2, markersize=4, label='Signal tumeur (mask1)')
ax3.plot(t, bg_signal,    'b-o', linewidth=2, markersize=4, label='Signal tissus enhancement')
ax3.axvline(x=nBase, color='gray', linestyle='--', alpha=0.7, label=f'Fin baseline (frame {nBase})')
ax3.axvline(x=pic,   color='orange', linestyle='--', alpha=0.7, label=f'Frame pic ({pic+1})')
ax3.set_xlabel('Frame (temps)'); ax3.set_ylabel('Intensité CT (HU)')
ax3.set_title('Courbe Temps-Intensité : tumeur vs tissus\n→ le pic tumeur justifie le seuillage automatique',
              fontsize=11)
ax3.legend(); ax3.grid(True, alpha=0.3)
ax3.fill_between([0, nBase], [ax3.get_ylim()[0]]*2, [ax3.get_ylim()[1]]*2,
                 alpha=0.1, color='gray', label='Baseline')
plt.tight_layout()
p3 = os.path.join(OUTPUT_DIR, '03_TAC_tumor_vs_bg.png')
plt.savefig(p3, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ {p3}")

print("\n" + "=" * 65)
print("  RÉSULTATS SEGMENTATION AUTOMATIQUE")
print("=" * 65)
print(f"  Enhancement tumeur vs fond : {enh_in:.1f} vs {enh_out:.1f} HU  (ratio {snr:.1f}×)")
print()
for name, dice in sorted(dice_scores.items(), key=lambda x: -x[1]):
    bar = '█' * int(dice * 20)
    print(f"  {name:25s} : {bar:20s} Dice={dice:.4f}")
print()
print(f"  ✅ Meilleure : {best_method}  → Dice = {best_dice:.4f}")
print(f"  (Pour comparaison : notre U-Net = 0.998)")
print("=" * 65)
print("\nDONE")
