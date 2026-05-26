% =========================================================
%  ONCOLIVER — PIPELINE PRINCIPAL V5
%
%  Étapes :
%    1.  Ouverture vidéo + extraction des frames
%    2.  Recalage non-rigide (imregdemons)
%    3.  Définition des masques ROI (points fixes + spline)
%    3b. Raffinement automatique ROI par contour actif (Chan-Vese)
%    4.  Max-IP + égalisation histogramme
%    5.  Visualisation des masques
%    6.  Calcul des courbes de perfusion brutes
%    7.  Lissage Savitzky-Golay
%    8.  Détection automatique de la baseline
%    9.  Ajustement gamma-variate
%   10.  Paramètres BF / BV / MTT (SG + gamma-variate)
%   10b. Déconvolution SVD (méthode clinique standard)
%   10c. Analyse wash-in / wash-out (TTP, pentes, ratio)
%   11.  Double AIF — fraction artérielle hépatique (HAF)
%   12.  Analyse statistique intra-ROI
%   13.  Cartographie de perfusion pixel par pixel
%   14.  Histogramme intra-tumoral
%   14b. Analyse texture GLCM (hétérogénéité tumorale)
%   15.  Visualisation des courbes
%   16.  Sauvegarde .mat + export .csv
%   17.  Export automatique des figures en PNG
%   18.  Export figures + CSV résultats
%
%  ROI fixes (annotation manuelle validée) :
%    - ROI 1    : 8 points spline cubique → raffiné Chan-Vese
%    - ROI 2    : érosion ~30% de ROI 1 (sous-zone)
%    - Aorte    : cercle (190,180) r=10px  — AIF artérielle
%    - V. porte : cercle (155,190) r=8px   — AIF portale  [À VALIDER]
%
%  Filtres spatiaux (cours Chenoune) :
%    - Gaussien sigma=1   (slide 57)
%    - Médian 3x3         (slide 58)
%    - Égalisation hist   (slide 42) — affichage uniquement
%
%  Améliorations v5 :
%    - Recalage non-rigide (imregdemons, fallback rigide)
%    - Lissage temporel Savitzky-Golay (ordre 3, fenêtre 7)
%    - Ajustement gamma-variate sur courbes de perfusion
%    - Déconvolution SVD (méthode standard clinique CT perfusion)
%    - Analyse wash-in / wash-out (TTP, pentes, ratio wash)
%    - Raffinement ROI par contour actif Chan-Vese
%    - Double AIF (aorte + veine porte) → calcul du HAF
%    - Histogramme intra-tumoral de la carte BF
%    - Analyse texture GLCM sur carte BF (radiomics)
%    - Export automatique des figures en PNG
%
%  Auteurs      : Arthur Dalia & Chloé Goettelmann
%  Encadrante   : Mme Y. Chenoune — ESME Sudria 2025-2026
% =========================================================

clc; clear; close all;

% =========================================================
%  CONFIGURATION GÉNÉRALE
% =========================================================
sequenceName    = 'CT5';
ENABLE_DUAL_AIF = true;     % double entrée aorte + veine porte

videoFile    = 'CT5.avi';
framesFolder = 'frames_foie';

% Dossier de sortie pour les figures PNG
figFolder = ['figures_' sequenceName];
if ~exist(figFolder, 'dir'), mkdir(figFolder); end

% Paramètres du lissage Savitzky-Golay
sgOrder  = 3;   % ordre polynomial
sgWindow = 7;   % fenêtre (impaire, > sgOrder)

% Collecte des handles pour export PNG en fin de script
figHandles = {};

% =========================================================
%  ÉTAPE 1 — OUVERTURE VIDÉO + EXTRACTION DES FRAMES
%
%  Si les frames existent déjà, l'étape est sautée.
% =========================================================
files_check = dir(fullfile(framesFolder, '*.png'));

if isempty(files_check)
    fprintf('Extraction des frames de %s...\n', videoFile);

    if ~exist(framesFolder, 'dir'), mkdir(framesFolder); end

    vidObj = VideoReader(videoFile);
    fprintf('  Durée       : %.2f s\n', vidObj.Duration);
    fprintf('  Frame rate  : %.2f fps\n', vidObj.FrameRate);
    fprintf('  Résolution  : %d x %d\n', vidObj.Width, vidObj.Height);

    frame1_preview = readFrame(vidObj);
    fig = figure('Name', ['Première frame — ' sequenceName]);
    imshow(frame1_preview, 'InitialMagnification', 'fit');
    title(['Première frame — ' sequenceName], 'FontSize', 12);
    drawnow;
    figHandles{end+1} = struct('h', fig, 'nom', 'premiere_frame');

    vidObj.CurrentTime = 0;
    frameNumber = 1;
    while hasFrame(vidObj)
        frame = readFrame(vidObj);
        imwrite(frame, fullfile(framesFolder, ['frame_' num2str(frameNumber) '.png']));
        frameNumber = frameNumber + 1;
    end
    fprintf('  %d frames extraites dans "%s"\n', frameNumber - 1, framesFolder);
else
    fprintf('Frames déjà extraites (%d trouvées), étape sautée.\n', length(files_check));
end

% =========================================================
%  CHARGEMENT ET TRI DES FRAMES
% =========================================================
files     = dir(fullfile(framesFolder, '*.png'));
numFrames = length(files);

frameNums = zeros(1, numFrames);
for i = 1:numFrames
    tok = regexp(files(i).name, 'frame_(\d+)\.png', 'tokens');
    frameNums(i) = str2double(tok{1}{1});
end
[~, sortIdx] = sort(frameNums);
files = files(sortIdx);

fprintf('=== Séquence : %s | %d frames chargées ===\n', sequenceName, numFrames);

frame1       = imread(fullfile(framesFolder, files(1).name));
grayFrame1   = double(myRgb2gray(frame1));
[imgH, imgW] = size(grayFrame1);
sigmaGauss   = 1;

% =========================================================
%  ÉTAPE 2 — CORRECTION DU MOUVEMENT RESPIRATOIRE
%
%  Recalage NON-RIGIDE par la méthode de Demons (imregdemons).
%  Capture la déformation élastique du foie lors de la
%  respiration, plus précis qu'un simple recalage rigide.
%  Fallback automatique vers le recalage rigide en cas d'erreur.
% =========================================================
fprintf('Correction mouvement respiratoire (recalage non-rigide Demons)...\n');

ref    = myMedian(myGauss(grayFrame1, sigmaGauss), 3);
ref_u8 = uint8(ref);

framesRecal        = zeros(imgH, imgW, numFrames);
framesRecal(:,:,1) = ref;

for k = 2:numFrames
    img    = double(myRgb2gray(imread(fullfile(framesFolder, files(k).name))));
    imgF   = myMedian(myGauss(img, sigmaGauss), 3);
    img_u8 = uint8(imgF);

    try
        % Recalage non-rigide : 50 itérations, lissage 1.3
        [~, imgRegU8] = imregdemons(img_u8, ref_u8, 50, ...
            'AccumulatedFieldSmoothingStd', 1.3);
        framesRecal(:,:,k) = double(imgRegU8);
    catch
        % Fallback : image filtrée sans recalage
        framesRecal(:,:,k) = imgF;
    end
end
fprintf('Recalage terminé !\n');

% =========================================================
%  ÉTAPE 3 — DÉFINITION DES MASQUES ROI (fixes)
% =========================================================

% --- ROI 1 : 8 points validés → spline cubique ---
pts_x = [80,  80,  100, 120, 140, 158, 140, 120, 80];
pts_y = [160, 140, 120, 120, 130, 140, 160, 182, 160];

t        = linspace(0, 1, length(pts_x));
t_fine   = linspace(0, 1, 500);
x_smooth = interp1(t, pts_x, t_fine, 'makima');
y_smooth = interp1(t, pts_y, t_fine, 'makima');

% poly2mask remplacé par inpolygon (pas de toolbox requise)
[XX, YY] = meshgrid(1:imgW, 1:imgH);
mask1 = inpolygon(XX, YY, x_smooth, y_smooth);
mask1 = myFillHoles(mask1);
fprintf('ROI 1 (tumeur)    — %d pixels\n', sum(mask1(:)));

% --- ROI 2 : érosion ~30% de ROI 1 ---
seuilSurf = 0.30 * sum(mask1(:));
mask2     = mask1;
rayonEros = 1;
while sum(mask2(:)) > seuilSurf && rayonEros < 50
    mask2     = myErode(mask1, rayonEros);
    rayonEros = rayonEros + 1;
end
if sum(mask2(:)) < 30
    mask2 = myErode(mask1, max(1, rayonEros - 2));
end
fprintf('ROI 2 (sous-zone) — %d pixels (érosion rayon %d px)\n', ...
    sum(mask2(:)), rayonEros - 1);

% --- Aorte : cercle fixe (AIF artérielle) ---
cx_aorte = 190; cy_aorte = 180; r_aorte = 10;
[XX, YY]   = meshgrid(1:imgW, 1:imgH);
mask_aorte = (XX - cx_aorte).^2 + (YY - cy_aorte).^2 <= r_aorte^2;
fprintf('Aorte (AIF art.)  — %d pixels\n', sum(mask_aorte(:)));

% --- Veine porte : cercle fixe (AIF portale) ---
% !! IMPORTANT : valider visuellement ces coordonnées sur l'image !!
cx_porte = 155; cy_porte = 190; r_porte = 8;
mask_porte = (XX - cx_porte).^2 + (YY - cy_porte).^2 <= r_porte^2;
fprintf('Veine porte (PIF) — %d pixels  [À valider visuellement]\n', sum(mask_porte(:)));

% =========================================================
%  ÉTAPE 3b — RAFFINEMENT ROI PAR CONTOUR ACTIF (Chan-Vese)
%
%  La méthode de Chan-Vese segmente une image en deux régions
%  homogènes sans avoir besoin de gradient fort au bord.
%  Elle part du masque spline (mask1) élargi de 3px et cherche
%  la frontière optimale sur la frame au Max-IP.
%  Contrainte : le résultat doit rester dans un voisinage de
%  8px autour du mask1 initial pour éviter toute dérive.
% =========================================================
fprintf('Raffinement ROI par contour actif Chan-Vese...\n');

% On utilise la Max-IP (calculée ici en avance) pour le contour actif
maxIP_for_ac = max(framesRecal, [], 3);
maxIP_u8     = uint8(maxIP_for_ac);

mask1_init       = myDilate(mask1, 3);
mask1_constraint = myDilate(mask1, 8);

try
    mask1_ac = activecontour(maxIP_u8, mask1_init, 200, 'Chan-Vese', 'SmoothFactor', 1);
    mask1_ac = mask1_ac & mask1_constraint;
    mask1_ac = myFillHoles(mask1_ac);

    if sum(mask1_ac(:)) > 20
        fprintf('  Chan-Vese : mask1 raffiné %d → %d pixels\n', ...
            sum(mask1(:)), sum(mask1_ac(:)));
        mask1 = mask1_ac;

        % Recalcul de mask2 à partir du mask1 raffiné
        seuilSurf = 0.30 * sum(mask1(:));
        mask2     = mask1;
        rayonEros = 1;
        while sum(mask2(:)) > seuilSurf && rayonEros < 50
            mask2     = myErode(mask1, rayonEros);
            rayonEros = rayonEros + 1;
        end
        if sum(mask2(:)) < 30
            mask2 = myErode(mask1, max(1, rayonEros - 2));
        end
        fprintf('  ROI 2 recalculée : %d pixels (érosion rayon %d px)\n', ...
            sum(mask2(:)), rayonEros - 1);
    else
        fprintf('  Chan-Vese : résultat instable, mask1 original conservé\n');
    end
catch ME
    fprintf('  Chan-Vese non disponible (%s) — mask1 original conservé\n', ME.message);
end

% =========================================================
%  ÉTAPE 4 — MAX-IP + ÉGALISATION HISTOGRAMME
% =========================================================
fprintf('Calcul Max-IP...\n');
maxIP    = maxIP_for_ac;
maxIP_eq = myHistEq(uint8(maxIP));

% =========================================================
%  ÉTAPE 5 — VISUALISATION DES MASQUES ROI
% =========================================================
framePic_f = framesRecal(:,:,7);

fig = figure('Name', 'ROI — Vérification', 'Position', [50 50 1400 430]);
figHandles{end+1} = struct('h', fig, 'nom', 'roi_verification');

subplot(1,3,1);
imshow(uint8(grayFrame1)); hold on;
contour(double(mask1),      [0.5 0.5], 'b',       'LineWidth', 2.5);
contour(double(mask2),      [0.5 0.5], 'r',       'LineWidth', 2);
contour(double(mask_aorte), [0.5 0.5], 'Color', [1 0.6 0], 'LineWidth', 2.5);
contour(double(mask_porte), [0.5 0.5], 'Color', [0 0.8 0], 'LineWidth', 2);
title('Frame 1 + ROI', 'FontSize', 11);
legend({'ROI 1 tumeur', 'ROI 2 sous-zone', 'Aorte AIF', 'Veine porte PIF'}, ...
    'Location', 'southwest', 'FontSize', 7);
hold off;

subplot(1,3,2);
imshow(uint8(framePic_f)); hold on;
contour(double(mask1),      [0.5 0.5], 'b',       'LineWidth', 2.5);
contour(double(mask2),      [0.5 0.5], 'r',       'LineWidth', 2);
contour(double(mask_aorte), [0.5 0.5], 'Color', [1 0.6 0], 'LineWidth', 2.5);
contour(double(mask_porte), [0.5 0.5], 'Color', [0 0.8 0], 'LineWidth', 2);
title('Frame 7 recalée + ROI', 'FontSize', 11);
hold off;

subplot(1,3,3);
imshow(maxIP_eq, []); colormap(gca, hot); colorbar; hold on;
contour(double(mask1),      [0.5 0.5], 'b',       'LineWidth', 2.5);
contour(double(mask2),      [0.5 0.5], 'r',       'LineWidth', 2);
contour(double(mask_aorte), [0.5 0.5], 'Color', [1 0.6 0], 'LineWidth', 2.5);
contour(double(mask_porte), [0.5 0.5], 'Color', [0 0.8 0], 'LineWidth', 2);
title('Max-IP égalisée + ROI', 'FontSize', 11);
hold off;
drawnow;

% =========================================================
%  ÉTAPE 6 — CALCUL DES COURBES DE PERFUSION BRUTES
% =========================================================
fprintf('Calcul courbes de perfusion brutes...\n');

perfusion1     = zeros(1, numFrames);
perfusion2     = zeros(1, numFrames);
perfAorte      = zeros(1, numFrames);
perfPorte      = zeros(1, numFrames);
perfusion1_raw = zeros(1, numFrames);
perfAorte_raw  = zeros(1, numFrames);

for k = 1:numFrames
    img    = double(myRgb2gray(imread(fullfile(framesFolder, files(k).name))));
    imgRec = framesRecal(:,:,k);

    perfusion1_raw(k) = mean(img(mask1));
    perfAorte_raw(k)  = mean(img(mask_aorte));

    perfusion1(k) = mean(imgRec(mask1));
    perfusion2(k) = mean(imgRec(mask2));
    perfAorte(k)  = mean(imgRec(mask_aorte));
    perfPorte(k)  = mean(imgRec(mask_porte));
end
fprintf('Calcul terminé !\n');

% =========================================================
%  ÉTAPE 7 — LISSAGE SAVITZKY-GOLAY
%
%  Filtre polynomial local qui lisse le bruit frame à frame
%  tout en préservant la forme du pic de rehaussement.
%  Ordre 3, fenêtre 7 → bon compromis pour 40 frames.
% =========================================================
fprintf('Lissage Savitzky-Golay (ordre %d, fenêtre %d)...\n', sgOrder, sgWindow);

if numFrames >= sgWindow
    perfusion1_sg = mySGolay(perfusion1, sgOrder, sgWindow);
    perfusion2_sg = mySGolay(perfusion2, sgOrder, sgWindow);
    perfAorte_sg  = mySGolay(perfAorte,  sgOrder, sgWindow);
    perfPorte_sg  = mySGolay(perfPorte,  sgOrder, sgWindow);
else
    warning('Pas assez de frames pour le filtre SG — courbes brutes utilisées.');
    perfusion1_sg = perfusion1;
    perfusion2_sg = perfusion2;
    perfAorte_sg  = perfAorte;
    perfPorte_sg  = perfPorte;
end

% =========================================================
%  ÉTAPE 8 — DÉTECTION AUTOMATIQUE DE LA BASELINE
%
%  Détecte le début de la montée sur la courbe aortique
%  lissée (> mean + 2*std des 5 premières frames).
% =========================================================
fprintf('Détection automatique de la baseline...\n');

nBaseline    = 3;
seuil_montee = mean(perfAorte_sg(1:5)) + 2 * std(perfAorte_sg(1:5));
for k = 2:numFrames
    if perfAorte_sg(k) > seuil_montee
        nBaseline = k - 1;
        break;
    end
end
fprintf('Baseline détectée : %d frames pré-contraste\n', nBaseline);

delta1     = perfusion1_sg - mean(perfusion1_sg(1:nBaseline));
delta2     = perfusion2_sg - mean(perfusion2_sg(1:nBaseline));
deltaAorte = perfAorte_sg  - mean(perfAorte_sg(1:nBaseline));
deltaPorte = perfPorte_sg  - mean(perfPorte_sg(1:nBaseline));

% =========================================================
%  ÉTAPE 9 — AJUSTEMENT GAMMA-VARIATE
%
%  Modèle : C(t) = A * (t-t0)^alpha * exp(-(t-t0)/beta)
%                  pour t > t0, 0 sinon
%
%  Ce modèle est le standard en perfusion CT/IRM.
%  Il lisse les artéfacts résiduels et donne des paramètres
%  BF/BV/MTT plus stables qu'un simple max() sur les données.
%  Utilise fminsearch (pas de toolbox requis).
% =========================================================
fprintf('Ajustement gamma-variate...\n');

t_frames = 1:numFrames;

gammaFun = @(p, t) p(1) .* max(t - p(2), 0).^p(3) ...
                        .* exp(-max(t - p(2), 0) ./ max(p(4), 0.01));

% Paramètres initiaux : [A, t0, alpha, beta]
p0_aorte = [max(deltaAorte),  nBaseline, 2, 3];
p0_roi1  = [max(delta1),      nBaseline, 2, 4];
p0_roi2  = [max(delta2),      nBaseline, 2, 4];
p0_porte = [max(deltaPorte),  nBaseline + 3, 2, 5];

try
    pAorte = fitGV(gammaFun, deltaAorte, t_frames, p0_aorte);
    pROI1  = fitGV(gammaFun, delta1,     t_frames, p0_roi1);
    pROI2  = fitGV(gammaFun, delta2,     t_frames, p0_roi2);
    pPorte = fitGV(gammaFun, deltaPorte, t_frames, p0_porte);

    deltaAorte_gv = gammaFun(pAorte, t_frames);
    delta1_gv     = gammaFun(pROI1,  t_frames);
    delta2_gv     = gammaFun(pROI2,  t_frames);
    deltaPorte_gv = gammaFun(pPorte, t_frames);

    GV_OK = true;
    fprintf('  Ajustement gamma-variate : OK\n');
catch
    warning('Ajustement gamma-variate échoué — paramètres bruts utilisés.');
    deltaAorte_gv = deltaAorte;
    delta1_gv     = delta1;
    delta2_gv     = delta2;
    deltaPorte_gv = deltaPorte;
    GV_OK = false;
end

% =========================================================
%  ÉTAPE 10 — PARAMÈTRES BF / BV / MTT
%
%  Calculés deux fois :
%   a) sur courbes lissées (SG) — méthode classique
%   b) sur courbes gamma-variate — méthode robuste
% =========================================================

% --- a) Méthode classique (SG) ---
[maxDelta1,   picFrame1]   = max(delta1);
[maxDelta2,   picFrame2]   = max(delta2);
[maxDeltaAIF, picFrameAIF] = max(deltaAorte);

AUC1    = sum(delta1(delta1 > 0));
AUC2    = sum(delta2(delta2 > 0));
AUC_AIF = sum(deltaAorte(deltaAorte > 0));

if maxDeltaAIF > 0 && AUC_AIF > 0
    BF1  = (maxDelta1 / maxDeltaAIF) * 100;
    BF2  = (maxDelta2 / maxDeltaAIF) * 100;
    BV1  = (AUC1  / AUC_AIF) * 100;
    BV2  = (AUC2  / AUC_AIF) * 100;
    MTT1 = BV1 / max(BF1, 0.01);
    MTT2 = BV2 / max(BF2, 0.01);
else
    warning('AIF insuffisante — vérifier le masque aorte.');
    [BF1, BF2, BV1, BV2, MTT1, MTT2] = deal(NaN);
end

% --- b) Méthode gamma-variate ---
maxGV_AIF = max(deltaAorte_gv);
maxGV_1   = max(delta1_gv);
maxGV_2   = max(delta2_gv);
AUC_GV_AIF = sum(deltaAorte_gv(deltaAorte_gv > 0));
AUC_GV_1   = sum(delta1_gv(delta1_gv > 0));
AUC_GV_2   = sum(delta2_gv(delta2_gv > 0));

if maxGV_AIF > 0 && AUC_GV_AIF > 0
    BF1_gv  = (maxGV_1 / maxGV_AIF) * 100;
    BF2_gv  = (maxGV_2 / maxGV_AIF) * 100;
    BV1_gv  = (AUC_GV_1 / AUC_GV_AIF) * 100;
    BV2_gv  = (AUC_GV_2 / AUC_GV_AIF) * 100;
    MTT1_gv = BV1_gv / max(BF1_gv, 0.01);
    MTT2_gv = BV2_gv / max(BF2_gv, 0.01);
else
    [BF1_gv, BF2_gv, BV1_gv, BV2_gv, MTT1_gv, MTT2_gv] = deal(NaN);
end

fprintf('\n===== PARAMÈTRES DE PERFUSION — %s =====\n', sequenceName);
fprintf('                  ROI 1 (tumeur)   ROI 2 (sous-zone)\n');
fprintf('--- Méthode classique (SG) ---\n');
fprintf('BF  (%%)       :  %8.2f           %8.2f\n', BF1,     BF2);
fprintf('BV  (%%)       :  %8.2f           %8.2f\n', BV1,     BV2);
fprintf('MTT (frames)  :  %8.2f           %8.2f\n', MTT1,    MTT2);
fprintf('--- Méthode gamma-variate ---\n');
fprintf('BF  (%%)       :  %8.2f           %8.2f\n', BF1_gv,  BF2_gv);
fprintf('BV  (%%)       :  %8.2f           %8.2f\n', BV1_gv,  BV2_gv);
fprintf('MTT (frames)  :  %8.2f           %8.2f\n', MTT1_gv, MTT2_gv);
fprintf('Pic frame AIF :  frame %d\n', picFrameAIF);
fprintf('Baseline      :  %d frames\n', nBaseline);
fprintf('==========================================\n\n');

% =========================================================
%  ÉTAPE 10b — DÉCONVOLUTION SVD
%
%  Méthode standard en perfusion CT (Ostergaard et al. 1996).
%  Modèle : C_tissue(t) = BF × AIF(t) ⊗ R(t)
%  où R(t) est la fonction résidu (R(0)=1 pour tissu sain).
%  On résout ce système par SVD avec seuillage à 15% pour
%  régulariser le problème mal conditionné (bruit de mesure).
%  La SVD donne un BF plus précis physiologiquement que max/AIF.
% =========================================================
fprintf('Déconvolution SVD (méthode clinique standard)...\n');

N = numFrames;

% Normaliser AIF et tissus par le max AIF → résultat sans dimension
aif_max_norm = max(abs(deltaAorte_gv)) + eps;
aif_norm     = deltaAorte_gv / aif_max_norm;
c1_norm      = delta1_gv     / aif_max_norm;
c2_norm      = delta2_gv     / aif_max_norm;

% Matrice de Toeplitz triangulaire inférieure (convolution discrète)
A_svd = zeros(N, N);
for i = 1:N
    A_svd(i, 1:i) = aif_norm(i:-1:1);
end

% Décomposition SVD + régularisation (seuil 15% du max)
[U_svd, S_svd, V_svd] = svd(A_svd);
sv        = diag(S_svd);
sv_inv    = zeros(N, 1);
idx_keep  = sv > 0.15 * max(sv);
sv_inv(idx_keep) = 1 ./ sv(idx_keep);

% Fonctions résidu déconvoluées
R1_svd = V_svd * diag(sv_inv) * U_svd' * c1_norm';
R2_svd = V_svd * diag(sv_inv) * U_svd' * c2_norm';

% BF = max de la fonction résidu (normalisé × 100 pour %)
BF1_svd  = max(R1_svd) * 100;
BF2_svd  = max(R2_svd) * 100;
BV1_svd  = BV1_gv;      % BV depuis GV (AUC) reste robuste
BV2_svd  = BV2_gv;
MTT1_svd = BV1_svd / max(BF1_svd, 0.01);
MTT2_svd = BV2_svd / max(BF2_svd, 0.01);

fprintf('--- Méthode SVD ---\n');
fprintf('BF  (%%)       :  %8.2f           %8.2f\n', BF1_svd, BF2_svd);
fprintf('BV  (%%)       :  %8.2f           %8.2f\n', BV1_svd, BV2_svd);
fprintf('MTT (frames)  :  %8.2f           %8.2f\n', MTT1_svd, MTT2_svd);

% Figure : fonctions résidu SVD
fig = figure('Name', 'SVD — Fonctions résidu', 'Position', [100 100 900 400]);
figHandles{end+1} = struct('h', fig, 'nom', 'svd_residue');
plot(t_frames, R1_svd, 'b-', 'LineWidth', 2); hold on;
plot(t_frames, R2_svd, 'r-', 'LineWidth', 2);
xline(nBaseline, '--g', 'Fin baseline', 'FontSize', 8);
yline(0, '--k');
xlabel('Frame'); ylabel('Résidu R(t) normalisé');
title(['Fonctions résidu SVD — ' sequenceName], 'FontSize', 12);
legend('ROI 1 (tumeur)', 'ROI 2 (sous-zone)', 'Location', 'northeast');
grid on; hold off;
drawnow;

% =========================================================
%  ÉTAPE 10c — ANALYSE WASH-IN / WASH-OUT
%
%  Le wash-in (montée) reflète l'arrivée du contraste (BF).
%  Le wash-out (descente) reflète l'élimination (perméabilité).
%  Le ratio wash-out/wash-in < 1 est typique des tumeurs
%  malignes (rétention du contraste = extravasation).
%  TTP (Time To Peak) = frames entre baseline et pic.
% =========================================================
fprintf('Analyse wash-in / wash-out...\n');

[~, peakIdx1] = max(delta1_gv);
[~, peakIdx2] = max(delta2_gv);

% Wash-in : pente montante (baseline → pic)
washin1  = delta1_gv(peakIdx1) / max(peakIdx1 - nBaseline, 1);
washin2  = delta2_gv(peakIdx2) / max(peakIdx2 - nBaseline, 1);

% Wash-out : pente descendante (pic → dernière frame)
washout1 = (delta1_gv(end) - delta1_gv(peakIdx1)) / max(numFrames - peakIdx1, 1);
washout2 = (delta2_gv(end) - delta2_gv(peakIdx2)) / max(numFrames - peakIdx2, 1);

% TTP en frames
TTP1 = peakIdx1 - nBaseline;
TTP2 = peakIdx2 - nBaseline;

% Ratio |wash-out| / wash-in (< 1 → rétention tumorale)
WR1 = abs(washout1) / max(washin1, eps);
WR2 = abs(washout2) / max(washin2, eps);

fprintf('  ROI 1 — Wash-in:%.3f | Wash-out:%.3f | TTP:%d fr | Ratio:%.3f\n', ...
    washin1, washout1, TTP1, WR1);
fprintf('  ROI 2 — Wash-in:%.3f | Wash-out:%.3f | TTP:%d fr | Ratio:%.3f\n', ...
    washin2, washout2, TTP2, WR2);
if WR1 < 0.8
    fprintf('  → ROI 1 : rétention du contraste (ratio < 0.8, signe tumoral)\n');
end

% Figure wash-in / wash-out
fig = figure('Name', 'Wash-in / Wash-out', 'Position', [100 100 900 400]);
figHandles{end+1} = struct('h', fig, 'nom', 'wash_analysis');

plot(t_frames, delta1_gv, 'b-', 'LineWidth', 2.5); hold on;
plot(t_frames, delta2_gv, 'r-', 'LineWidth', 2.5);

% Annotation wash-in ROI 1
plot([nBaseline peakIdx1], [0 delta1_gv(peakIdx1)], 'b--', 'LineWidth', 1.5);
% Annotation wash-out ROI 1
plot([peakIdx1 numFrames], [delta1_gv(peakIdx1) delta1_gv(end)], 'b:', 'LineWidth', 1.5);

xline(nBaseline, '--g', 'Baseline', 'FontSize', 8);
plot(peakIdx1, delta1_gv(peakIdx1), 'bv', 'MarkerSize', 10, 'LineWidth', 2);
plot(peakIdx2, delta2_gv(peakIdx2), 'r^', 'MarkerSize', 10, 'LineWidth', 2);
text(nBaseline + 0.5, delta1_gv(peakIdx1)*0.5, ...
    sprintf('WI=%.3f', washin1), 'Color', 'b', 'FontSize', 9);
text(peakIdx1 + 0.5, delta1_gv(peakIdx1)*0.7, ...
    sprintf('WO=%.3f', washout1), 'Color', 'b', 'FontSize', 9);
yline(0, '--k');
xlabel('Frame'); ylabel('Rehaussement (delta GV)');
title(['Wash-in / Wash-out — ' sequenceName], 'FontSize', 12);
legend('ROI 1 (tumeur)','ROI 2 (sous-zone)','WI ROI1','WO ROI1','Location','northeast','FontSize',8);
grid on; hold off;
drawnow;

% =========================================================
%  ÉTAPE 11 — DOUBLE AIF : FRACTION ARTÉRIELLE HÉPATIQUE
%
%  Le foie reçoit ~25% de sang par l'artère hépatique
%  et ~75% par la veine porte. Le HAF (Hepatic Arterial
%  Fraction) quantifie la part artérielle mesurée ici.
%  Un HAF élevé dans la tumeur indique une
%  néo-vascularisation artérielle (typique du CHC).
% =========================================================
if ENABLE_DUAL_AIF
    fprintf('Calcul double AIF (HAF — Hepatic Arterial Fraction)...\n');

    AUC_porte_gv = sum(deltaPorte_gv(deltaPorte_gv > 0));
    AUC_total    = AUC_GV_AIF + AUC_porte_gv;

    if AUC_total > 0
        HAF = (AUC_GV_AIF / AUC_total) * 100;
        fprintf('  HAF = %.1f %%  (artère hépatique / total)\n', HAF);
        fprintf('  PAF = %.1f %%  (veine porte / total)\n', 100 - HAF);
        fprintf('  → HAF > 50%% : dominance artérielle (néovascularisation tumorale)\n');
    else
        HAF = NaN;
        warning('Double AIF : signal porte insuffisant.');
    end
else
    HAF = NaN;
end

% =========================================================
%  ÉTAPE 12 — ANALYSE STATISTIQUE INTRA-ROI
% =========================================================
fprintf('Analyse statistique intra-ROI...\n');

[~, picFrame1_gv] = max(delta1_gv);
[~, picFrame2_gv] = max(delta2_gv);

framePic1 = framesRecal(:,:,picFrame1_gv);
framePic2 = framesRecal(:,:,picFrame2_gv);

pixels_ROI1 = framePic1(mask1);
pixels_ROI2 = framePic2(mask2);

stats_ROI1 = struct('moyenne', mean(pixels_ROI1), 'ecart_type', std(pixels_ROI1), ...
    'skewness', mySkewness(pixels_ROI1), 'kurtosis', myKurtosis(pixels_ROI1));
stats_ROI2 = struct('moyenne', mean(pixels_ROI2), 'ecart_type', std(pixels_ROI2), ...
    'skewness', mySkewness(pixels_ROI2), 'kurtosis', myKurtosis(pixels_ROI2));

fprintf('Stats ROI 1 — Moy:%.1f | Std:%.1f | Skew:%.2f | Kurt:%.2f\n', ...
    stats_ROI1.moyenne, stats_ROI1.ecart_type, stats_ROI1.skewness, stats_ROI1.kurtosis);
fprintf('Stats ROI 2 — Moy:%.1f | Std:%.1f | Skew:%.2f | Kurt:%.2f\n', ...
    stats_ROI2.moyenne, stats_ROI2.ecart_type, stats_ROI2.skewness, stats_ROI2.kurtosis);

% =========================================================
%  ÉTAPE 13 — CARTOGRAPHIE DE PERFUSION PIXEL PAR PIXEL
%
%  BF_map : pic local (SG) / pic AIF (GV) × 100
%  BV_map : AUC locale (SG) / AUC AIF (GV) × 100
%  Le lissage SG est appliqué à chaque courbe pixel.
% =========================================================
fprintf('Calcul cartographie pixel par pixel...\n');

BF_map = zeros(imgH, imgW);
BV_map = zeros(imgH, imgW);

ref_max_AIF = max(maxGV_AIF, 0.01);
ref_AUC_AIF = max(AUC_GV_AIF, 0.01);

[rows1, cols1] = find(mask1);

for p = 1:length(rows1)
    r = rows1(p);
    c = cols1(p);

    pixel_curve = squeeze(framesRecal(r, c, :))';

    if numFrames >= sgWindow
        pixel_curve = mySGolay(pixel_curve, sgOrder, sgWindow);
    end

    pixel_delta   = pixel_curve - mean(pixel_curve(1:nBaseline));
    BF_map(r,c)   = (max(pixel_delta) / ref_max_AIF) * 100;
    AUC_local     = sum(pixel_delta(pixel_delta > 0));
    BV_map(r,c)   = (AUC_local / ref_AUC_AIF) * 100;
end

fig = figure('Name', 'Cartographie de perfusion', 'Position', [100 100 1200 500]);
figHandles{end+1} = struct('h', fig, 'nom', 'cartographie_perfusion');

subplot(1,3,1);
imshow(uint8(grayFrame1)); hold on;
contour(double(mask1), [0.5 0.5], 'w', 'LineWidth', 1.5);
title('Anatomie de référence', 'FontSize', 11); hold off;

subplot(1,3,2);
BF_display = BF_map; BF_display(~mask1) = NaN;
imagesc(BF_display); axis image; colormap(hot); colorbar;
title(['Carte BF — Blood Flow (%) — ' sequenceName], 'FontSize', 11);
hold on; contour(double(mask1), [0.5 0.5], 'w', 'LineWidth', 1.5); hold off;

subplot(1,3,3);
BV_display = BV_map; BV_display(~mask1) = NaN;
imagesc(BV_display); axis image; colormap(hot); colorbar;
title(['Carte BV — Blood Volume (%) — ' sequenceName], 'FontSize', 11);
hold on; contour(double(mask1), [0.5 0.5], 'w', 'LineWidth', 1.5); hold off;
drawnow;

% =========================================================
%  ÉTAPE 14 — HISTOGRAMME INTRA-TUMORAL
%
%  Distribution des valeurs BF et BV pixel par pixel
%  dans la tumeur → quantifie l'hétérogénéité vasculaire.
%  Un histogramme large = tumeur hétérogène (mauvais pronostic).
% =========================================================
BF_vals = BF_map(mask1 & BF_map > 0);
BV_vals = BV_map(mask1 & BV_map > 0);

fig = figure('Name', 'Histogrammes intra-tumoraux', 'Position', [100 600 900 380]);
figHandles{end+1} = struct('h', fig, 'nom', 'histogrammes_intratumoraux');

subplot(1,2,1);
histogram(BF_vals, 20, 'Normalization', 'probability', ...
    'FaceColor', [0.8 0.2 0.2], 'EdgeColor', 'w');
xlabel('BF (%)', 'FontSize', 11);
ylabel('Proportion de pixels', 'FontSize', 11);
title(['Distribution BF intra-tumorale — ' sequenceName], 'FontSize', 11);
xline(mean(BF_vals), '--k', sprintf('Moy=%.1f', mean(BF_vals)), 'FontSize', 9);
grid on;

subplot(1,2,2);
histogram(BV_vals, 20, 'Normalization', 'probability', ...
    'FaceColor', [0.2 0.4 0.8], 'EdgeColor', 'w');
xlabel('BV (%)', 'FontSize', 11);
ylabel('Proportion de pixels', 'FontSize', 11);
title(['Distribution BV intra-tumorale — ' sequenceName], 'FontSize', 11);
xline(mean(BV_vals), '--k', sprintf('Moy=%.1f', mean(BV_vals)), 'FontSize', 9);
grid on;
drawnow;

fprintf('  BF intra-tumoral — Moy:%.2f | Std:%.2f | Min:%.2f | Max:%.2f\n', ...
    mean(BF_vals), std(BF_vals), min(BF_vals), max(BF_vals));
fprintf('  BV intra-tumoral — Moy:%.2f | Std:%.2f | Min:%.2f | Max:%.2f\n', ...
    mean(BV_vals), std(BV_vals), min(BV_vals), max(BV_vals));

% =========================================================
%  ÉTAPE 14b — ANALYSE TEXTURE GLCM (RADIOMICS)
%
%  La GLCM (Grey-Level Co-occurrence Matrix) décrit comment
%  les paires de pixels voisins sont distribuées en intensité.
%  On calcule 4 descripteurs standard sur la carte BF :
%   - Contraste    : variations locales (hétérogénéité spatiale)
%   - Corrélation  : dépendance linéaire entre voisins
%   - Énergie      : uniformité (tumeur homogène → énergie haute)
%   - Homogénéité  : similarité locale (inverse du contraste)
%  Valeurs moyennées sur 4 directions (0°, 45°, 90°, 135°).
% =========================================================
fprintf('Analyse texture GLCM sur carte BF...\n');

% Normaliser BF_map dans ROI vers uint8 (0-255)
BF_roi_min = min(BF_map(mask1));
BF_roi_max = max(BF_map(mask1));
BF_norm_map = zeros(imgH, imgW, 'uint8');
BF_norm_map(mask1) = uint8(255 * (BF_map(mask1) - BF_roi_min) / ...
    max(BF_roi_max - BF_roi_min, eps));

% GLCM sur 4 directions, 64 niveaux de gris
offsets = [0 1; -1 1; -1 0; -1 -1];
nLevels = 64;
[glcm_c, glcm_co, glcm_e, glcm_h] = deal(zeros(1, size(offsets,1)));
glcm_all = zeros(nLevels, nLevels, size(offsets,1));
for od = 1:size(offsets,1)
    glcm_d = myGlcm(BF_norm_map, offsets(od,:), nLevels);
    glcm_all(:,:,od) = glcm_d;
    [glcm_c(od), glcm_co(od), glcm_e(od), glcm_h(od)] = myGlcmProps(glcm_d);
end
tex_contrast    = mean(glcm_c);
tex_correlation = mean(glcm_co);
tex_energy      = mean(glcm_e);
tex_homogeneity = mean(glcm_h);

fprintf('  Contraste    : %.4f  (élevé = hétérogène)\n', tex_contrast);
fprintf('  Corrélation  : %.4f  (proche de 1 = structure régulière)\n', tex_correlation);
fprintf('  Énergie      : %.4f  (élevé = uniforme)\n', tex_energy);
fprintf('  Homogénéité  : %.4f  (élevé = lisse)\n', tex_homogeneity);

if tex_homogeneity < 0.5
    fprintf('  → Tumeur hétérogène (homogénéité < 0.5)\n');
else
    fprintf('  → Tumeur relativement homogène (homogénéité ≥ 0.5)\n');
end

% ---------------------------------------------------------
%  Features radiomiques de 1er ordre sur la carte BF
%  (Zossou et al. 2024 — first-order statistics)
% ---------------------------------------------------------
bf_vals_pos = BF_vals(BF_vals > 0);   % pixels positifs dans ROI

% Entropie de Shannon (diversité de distribution)
[bf_hist, ~]  = histcounts(bf_vals_pos, 64, 'Normalization', 'probability');
bf_hist(bf_hist == 0) = [];
tex_entropy   = -sum(bf_hist .* log2(bf_hist));

% Moments statistiques
tex_skewness  = mySkewness(bf_vals_pos);
tex_kurtosis  = myKurtosis(bf_vals_pos);
tex_cv        = std(bf_vals_pos) / (mean(bf_vals_pos) + eps) * 100;  % %

% Percentiles pour profil de distribution
tex_p10  = myPrctile(bf_vals_pos, 10);
tex_p25  = myPrctile(bf_vals_pos, 25);
tex_p75  = myPrctile(bf_vals_pos, 75);
tex_p90  = myPrctile(bf_vals_pos, 90);
tex_iqr  = tex_p75 - tex_p25;

fprintf('\nFeatures radiomiques 1er ordre (carte BF):\n');
fprintf('  Entropie Shannon : %.4f  (élevé = distribution étalée)\n', tex_entropy);
fprintf('  Asymétrie (skew) : %.4f  (>0 = queue vers hautes valeurs)\n', tex_skewness);
fprintf('  Kurtosis         : %.4f  (>3 = distribution pointue)\n', tex_kurtosis);
fprintf('  Coeff. variation : %.2f%%  (élevé = hétérogénéité relative)\n', tex_cv);
fprintf('  IQR (P75-P25)    : %.3f  (dispersion centrale)\n', tex_iqr);
fprintf('  P10/P25/P75/P90  : %.2f / %.2f / %.2f / %.2f\n', tex_p10, tex_p25, tex_p75, tex_p90);

% Figure GLCM
fig = figure('Name', 'Texture GLCM', 'Position', [100 100 1000 400]);
figHandles{end+1} = struct('h', fig, 'nom', 'texture_glcm');

subplot(1,3,1);
imagesc(BF_norm_map, 'AlphaData', double(mask1)); axis image;
colormap(hot); colorbar;
title('Carte BF normalisée (ROI)', 'FontSize', 11);

subplot(1,3,2);
glcm_display      = sum(glcm_all, 3);
glcm_display(1,1) = 0;                                        % enlève fond→fond (domine tout)
glcm_vis          = glcm_display / (max(glcm_display(:)) + eps);
imagesc(log1p(glcm_vis * 100)); colormap(hot); colorbar;
title('GLCM (log) — 4 directions', 'FontSize', 11);
xlabel('Niveau pixel j'); ylabel('Niveau pixel i');

subplot(1,3,3);
categories_glcm = {'Contraste','Corrélation','Énergie','Homogénéité'};
values_glcm     = [tex_contrast, tex_correlation, tex_energy, tex_homogeneity];
bar(values_glcm, 'FaceColor', [0.2 0.5 0.8]);
set(gca, 'XTickLabel', categories_glcm, 'XTickLabelRotation', 20, 'FontSize', 9);
ylabel('Valeur'); title('GLCM (4 descripteurs)', 'FontSize', 11);
grid on;
drawnow;

% =========================================================
%  ÉTAPE 15 — VISUALISATION DES COURBES
%
%  Trois rangées :
%   - Effet du recalage et filtrage spatial
%   - Courbes lissées (SG) avec pics détectés
%   - Comparaison brut / SG / gamma-variate sur AIF + ROI1
% =========================================================
fig = figure('Name', ['Courbes — ' sequenceName], 'Position', [100 100 1400 600]);
figHandles{end+1} = struct('h', fig, 'nom', 'courbes_perfusion');

subplot(1,3,1);
plot(perfusion1_raw, 'b--', 'LineWidth', 1.5); hold on;
plot(perfusion1_sg,  'b-',  'LineWidth', 2.5);
plot(perfAorte_raw,  'k--', 'LineWidth', 1.5);
plot(perfAorte_sg,   'k-',  'LineWidth', 2.5);
xlabel('Frame'); ylabel('Intensité (0-255)');
title('Effet recalage + filtrage SG', 'FontSize', 11);
legend({'ROI1 brut','ROI1 SG','Aorte brut','Aorte SG'}, 'FontSize', 7);
grid on; hold off;

subplot(1,3,2);
plot(delta1,           'b-o', 'LineWidth', 2,   'MarkerSize', 3); hold on;
plot(delta2,           'r-s', 'LineWidth', 2,   'MarkerSize', 3);
plot(deltaAorte,       'k-^', 'LineWidth', 2,   'MarkerSize', 3);
if ENABLE_DUAL_AIF
    plot(deltaPorte,   'g-+', 'LineWidth', 1.5, 'MarkerSize', 3);
end
plot(picFrame1, delta1(picFrame1),      'bv', 'MarkerSize', 10, 'LineWidth', 2);
plot(picFrame2, delta2(picFrame2),      'r^', 'MarkerSize', 10, 'LineWidth', 2);
plot(picFrameAIF, deltaAorte(picFrameAIF), 'k*', 'MarkerSize', 10, 'LineWidth', 2);
xline(nBaseline, '--g', 'Fin baseline', 'FontSize', 8);
yline(0, '--k');
xlabel('Frame'); ylabel('Rehaussement (delta)');
title(['Courbes lissées SG — ' sequenceName], 'FontSize', 11);
if ENABLE_DUAL_AIF
    legend('ROI1','ROI2','Aorte','V. Porte','Pic1','Pic2','PicAIF','Location','northeast','FontSize',7);
else
    legend('ROI1','ROI2','Aorte','Pic1','Pic2','PicAIF','Location','northeast','FontSize',7);
end
grid on; hold off;

subplot(1,3,3);
plot(t_frames, deltaAorte,    'k--', 'LineWidth', 1.5); hold on;
plot(t_frames, deltaAorte_gv, 'k-',  'LineWidth', 2.5);
plot(t_frames, delta1,        'b--', 'LineWidth', 1.5);
plot(t_frames, delta1_gv,     'b-',  'LineWidth', 2.5);
xline(nBaseline, '--g', 'Fin baseline', 'FontSize', 8);
yline(0, '--k');
xlabel('Frame'); ylabel('Rehaussement (delta)');
title('SG (--) vs Gamma-variate (—)', 'FontSize', 11);
legend({'Aorte SG','Aorte GV','ROI1 SG','ROI1 GV'}, 'Location', 'northeast', 'FontSize', 8);
grid on; hold off;
drawnow;

% Tableau récapitulatif BF/BV/MTT
fig = figure('Name', 'Paramètres BF/BV/MTT', 'Position', [100 720 900 220]);
figHandles{end+1} = struct('h', fig, 'nom', 'tableau_parametres');
axis off;
uitable('Data', {
    'BF (%) — SG',        sprintf('%.2f', BF1),      sprintf('%.2f', BF2);
    'BF (%) — GV',        sprintf('%.2f', BF1_gv),   sprintf('%.2f', BF2_gv);
    'BF (%) — SVD',       sprintf('%.2f', BF1_svd),  sprintf('%.2f', BF2_svd);
    'BV (%) — GV',        sprintf('%.2f', BV1_gv),   sprintf('%.2f', BV2_gv);
    'MTT (fr) — GV',      sprintf('%.2f', MTT1_gv),  sprintf('%.2f', MTT2_gv);
    'MTT (fr) — SVD',     sprintf('%.2f', MTT1_svd), sprintf('%.2f', MTT2_svd);
    'TTP (frames)',        num2str(TTP1),             num2str(TTP2);
    'Wash-in',            sprintf('%.3f', washin1),  sprintf('%.3f', washin2);
    'Wash-out',           sprintf('%.3f', washout1), sprintf('%.3f', washout2);
    'Ratio WO/WI',        sprintf('%.3f', WR1),      sprintf('%.3f', WR2);
    'HAF (%)',            sprintf('%.1f', HAF),      '—';
    'GLCM Contraste',     sprintf('%.4f', tex_contrast), '—';
    'GLCM Homogénéité',   sprintf('%.4f', tex_homogeneity), '—';
    'Entropie Shannon',   sprintf('%.4f', tex_entropy), '—';
    'Skewness BF',        sprintf('%.4f', tex_skewness), '—';
    'Kurtosis BF',        sprintf('%.4f', tex_kurtosis), '—';
    'Coeff. Variation (%)',sprintf('%.2f', tex_cv), '—';
    'IQR BF',             sprintf('%.3f', tex_iqr), '—';
    'Baseline (frames)',  num2str(nBaseline),        '—';
    }, ...
    'ColumnName', {'Paramètre', 'ROI 1 (tumeur)', 'ROI 2 (sous-zone)'}, ...
    'RowName', {}, 'Units', 'normalized', 'Position', [0 0 1 1], 'FontSize', 10);

% =========================================================
%  ÉTAPE 16 — SAUVEGARDE .mat + EXPORT .csv
% =========================================================
outputMat = ['resultats_perfusion_' sequenceName '.mat'];
save(outputMat, ...
    'perfusion1', 'perfusion2', 'perfAorte', 'perfPorte', ...
    'perfusion1_raw', 'perfAorte_raw', ...
    'perfusion1_sg', 'perfusion2_sg', 'perfAorte_sg', 'perfPorte_sg', ...
    'delta1', 'delta2', 'deltaAorte', 'deltaPorte', ...
    'delta1_gv', 'delta2_gv', 'deltaAorte_gv', 'deltaPorte_gv', ...
    'BF1', 'BF2', 'BV1', 'BV2', 'MTT1', 'MTT2', ...
    'BF1_gv', 'BF2_gv', 'BV1_gv', 'BV2_gv', 'MTT1_gv', 'MTT2_gv', ...
    'BF1_svd', 'BF2_svd', 'BV1_svd', 'BV2_svd', 'MTT1_svd', 'MTT2_svd', ...
    'R1_svd', 'R2_svd', ...
    'washin1', 'washin2', 'washout1', 'washout2', 'WR1', 'WR2', 'TTP1', 'TTP2', ...
    'tex_contrast', 'tex_correlation', 'tex_energy', 'tex_homogeneity', ...
    'tex_entropy', 'tex_skewness', 'tex_kurtosis', 'tex_cv', 'tex_iqr', ...
    'tex_p10', 'tex_p25', 'tex_p75', 'tex_p90', ...
    'HAF', 'picFrame1', 'picFrame2', 'picFrameAIF', ...
    'mask1', 'mask2', 'mask_aorte', 'mask_porte', 'sequenceName', ...
    'sigmaGauss', 'nBaseline', 'maxIP', 'maxIP_eq', ...
    'BF_map', 'BV_map', 'stats_ROI1', 'stats_ROI2', ...
    'framesRecal', 'GV_OK');
fprintf('Résultats .mat sauvegardés : %s\n', outputMat);

outputCsv = ['resultats_perfusion_' sequenceName '.csv'];
fid = fopen(outputCsv, 'w');
fprintf(fid, 'Frame,ROI1_brut,ROI1_SG,ROI2_SG,Aorte_brut,Aorte_SG,Porte_SG,Delta_ROI1,Delta_ROI2,Delta_Aorte,Delta_Porte,GV_ROI1,GV_ROI2,GV_Aorte\n');
for k = 1:numFrames
    fprintf(fid, '%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', ...
        k, ...
        perfusion1_raw(k), perfusion1_sg(k), perfusion2_sg(k), ...
        perfAorte_raw(k),  perfAorte_sg(k),  perfPorte_sg(k), ...
        delta1(k), delta2(k), deltaAorte(k), deltaPorte(k), ...
        delta1_gv(k), delta2_gv(k), deltaAorte_gv(k));
end
fprintf(fid, '\nParametre,ROI1_tumeur,ROI2_souszone\n');
fprintf(fid, 'BF_SG (%%),%.4f,%.4f\n',      BF1,     BF2);
fprintf(fid, 'BF_GV (%%),%.4f,%.4f\n',      BF1_gv,  BF2_gv);
fprintf(fid, 'BV_SG (%%),%.4f,%.4f\n',      BV1,     BV2);
fprintf(fid, 'BV_GV (%%),%.4f,%.4f\n',      BV1_gv,  BV2_gv);
fprintf(fid, 'MTT_SG (frames),%.4f,%.4f\n', MTT1,    MTT2);
fprintf(fid, 'MTT_GV (frames),%.4f,%.4f\n', MTT1_gv,  MTT2_gv);
fprintf(fid, 'BF_SVD (%%),%.4f,%.4f\n',    BF1_svd,  BF2_svd);
fprintf(fid, 'MTT_SVD (frames),%.4f,%.4f\n',MTT1_svd, MTT2_svd);
fprintf(fid, 'TTP (frames),%d,%d\n',        TTP1,     TTP2);
fprintf(fid, 'Wash-in,%.4f,%.4f\n',         washin1,  washin2);
fprintf(fid, 'Wash-out,%.4f,%.4f\n',        washout1, washout2);
fprintf(fid, 'Ratio WO/WI,%.4f,%.4f\n',     WR1,      WR2);
fprintf(fid, 'HAF (%%),%.4f,—\n',           HAF);
fprintf(fid, 'Baseline (frames),%d,—\n',    nBaseline);
fprintf(fid, '\nTexture GLCM (carte BF),Valeur\n');
fprintf(fid, 'Contraste,%.4f\n',    tex_contrast);
fprintf(fid, 'Correlation,%.4f\n',  tex_correlation);
fprintf(fid, 'Energie,%.4f\n',      tex_energy);
fprintf(fid, 'Homogeneite,%.4f\n',  tex_homogeneity);
fprintf(fid, '\nRadiomics 1er ordre (carte BF),Valeur\n');
fprintf(fid, 'Entropie_Shannon,%.4f\n', tex_entropy);
fprintf(fid, 'Skewness,%.4f\n',        tex_skewness);
fprintf(fid, 'Kurtosis,%.4f\n',        tex_kurtosis);
fprintf(fid, 'CV_pct,%.4f\n',          tex_cv);
fprintf(fid, 'IQR,%.4f\n',             tex_iqr);
fprintf(fid, 'P10,%.4f\n',             tex_p10);
fprintf(fid, 'P25,%.4f\n',             tex_p25);
fprintf(fid, 'P75,%.4f\n',             tex_p75);
fprintf(fid, 'P90,%.4f\n',             tex_p90);
fprintf(fid, '\nStats intra-ROI,ROI1,ROI2\n');
fprintf(fid, 'Moyenne,%.4f,%.4f\n',    stats_ROI1.moyenne,    stats_ROI2.moyenne);
fprintf(fid, 'Ecart-type,%.4f,%.4f\n', stats_ROI1.ecart_type, stats_ROI2.ecart_type);
fprintf(fid, 'Skewness,%.4f,%.4f\n',   stats_ROI1.skewness,   stats_ROI2.skewness);
fprintf(fid, 'Kurtosis,%.4f,%.4f\n',   stats_ROI1.kurtosis,   stats_ROI2.kurtosis);
fprintf(fid, '\nHistogramme BF intra-tumoral\n');
fprintf(fid, 'Moyenne_BF,%.4f\n', mean(BF_vals));
fprintf(fid, 'Std_BF,%.4f\n',     std(BF_vals));
fprintf(fid, 'Min_BF,%.4f\n',     min(BF_vals));
fprintf(fid, 'Max_BF,%.4f\n',     max(BF_vals));
fclose(fid);
fprintf('Export CSV terminé : %s\n', outputCsv);

% =========================================================
%  ÉTAPE 17 — EXPORT AUTOMATIQUE DES FIGURES EN PNG
% =========================================================
fprintf('Export des figures en PNG dans "%s"...\n', figFolder);

for i = 1:length(figHandles)
    outPath = fullfile(figFolder, [figHandles{i}.nom '.png']);
    % Vérifier que le handle est encore valide avant de sauvegarder
    if ~ishandle(figHandles{i}.h) || ~isvalid(figHandles{i}.h)
        fprintf('  Ignoré (handle invalide) : %s\n', figHandles{i}.nom);
        continue;
    end
    try
        exportgraphics(figHandles{i}.h, outPath, 'Resolution', 150);
        fprintf('  Sauvegardé : %s\n', [figHandles{i}.nom '.png']);
    catch
        try
            saveas(figHandles{i}.h, outPath);
            fprintf('  Sauvegardé (saveas) : %s\n', [figHandles{i}.nom '.png']);
        catch ME2
            fprintf('  Échec export : %s (%s)\n', figHandles{i}.nom, ME2.message);
        end
    end
end
fprintf('Export PNG terminé !\n');

fprintf('\n=== Pipeline CT5 terminé ===\n');

% =========================================================
%  FONCTIONS LOCALES
% =========================================================
function pFit = fitGV(gammaFun, data, t, p0)
    costFun = @(p) sum((gammaFun(p, t) - data).^2);
    opts    = optimset('Display', 'off', 'MaxIter', 3000, 'TolFun', 1e-8);
    pFit    = fminsearch(costFun, p0, opts);
end

function out = myGauss(img, sigma)
    % Remplace imgaussfilt — filtre gaussien sans toolbox
    sz     = 2 * ceil(3 * sigma) + 1;
    coords = linspace(-(sz-1)/2, (sz-1)/2, sz);
    [X, Y] = meshgrid(coords, coords);
    kernel = exp(-(X.^2 + Y.^2) / (2 * sigma^2));
    kernel = kernel / sum(kernel(:));
    out    = conv2(double(img), kernel, 'same');
end

function out = myMedian(img, ksize)
    % Remplace medfilt2 — filtre médian sans toolbox
    img = double(img);
    [H, W] = size(img);
    pad    = floor(ksize / 2);
    padded = [img(ones(1,pad),:); img; img(end*ones(1,pad),:)];
    padded = [padded(:,ones(1,pad)), padded, padded(:,end*ones(1,pad))];
    out    = zeros(H, W);
    for r = 1:H
        for c = 1:W
            patch    = padded(r:r+ksize-1, c:c+ksize-1);
            out(r,c) = median(patch(:));
        end
    end
end

function out = myErode(mask, r)
    % Remplace imerode(mask, strel('disk',r)) — sans toolbox
    [X, Y] = meshgrid(-r:r, -r:r);
    se  = double((X.^2 + Y.^2) <= r^2);
    n   = sum(se(:));
    tmp = conv2(double(mask), se, 'same');
    out = logical(tmp >= n - 0.5);
end

function out = myDilate(mask, r)
    % Remplace imdilate(mask, strel('disk',r)) — sans toolbox
    [X, Y] = meshgrid(-r:r, -r:r);
    se  = double((X.^2 + Y.^2) <= r^2);
    tmp = conv2(double(mask), se, 'same');
    out = logical(tmp >= 0.5);
end

function out = myFillHoles(mask)
    % Remplace imfill(mask,'holes') — sans toolbox
    % Flood-fill du fond depuis les bords, les trous sont ce qui reste
    inv = ~mask;
    bg  = false(size(mask));
    bg(1,:) = inv(1,:); bg(end,:) = inv(end,:);
    bg(:,1) = inv(:,1); bg(:,end) = inv(:,end);
    prev = false(size(mask));
    while ~isequal(prev, bg)
        prev = bg;
        bg = (bg | circshift(bg,1,1) | circshift(bg,-1,1) | ...
                   circshift(bg,1,2) | circshift(bg,-1,2)) & inv;
    end
    out = mask | (~bg & inv);
end

function out = myHistEq(img)
    % Remplace histeq — égalisation d'histogramme sans toolbox
    img = uint8(img);
    counts = histcounts(double(img(:)), 0:256);
    cdf    = cumsum(counts) / numel(img);
    lut    = uint8(255 * cdf);
    out    = lut(double(img) + 1);
end

function y = mySGolay(x, order, wlen)
    % Remplace sgolayfilt — lissage Savitzky-Golay sans Signal Processing Toolbox
    % Pour chaque point : ajustement polynomial local, évaluation au centre (t=0)
    x = x(:)';
    n = length(x);
    y = x;
    h = (wlen - 1) / 2;
    for i = 1:n
        i1  = max(1, i - h);
        i2  = min(n, i + h);
        seg = x(i1:i2)';        % colonne
        m   = length(seg);
        if m < order + 1
            y(i) = mean(seg);
        else
            % t centré sur le point courant → évaluer au centre = coeffs(1)
            t2 = (0:m-1)' - (i - i1);
            V2 = ones(m, order + 1);
            for k = 1:order
                V2(:, k+1) = t2 .^ k;
            end
            c    = (V2' * V2) \ (V2' * seg);
            y(i) = c(1);        % terme constant = valeur lissée en t=0
        end
    end
end

function s = mySkewness(x)
    % Remplace skewness() — asymétrie de la distribution (moment centré ordre 3)
    x = double(x(:));
    m = mean(x);
    s = mean((x - m).^3) / (std(x)^3 + 1e-10);
end

function k = myKurtosis(x)
    % Remplace kurtosis() — aplatissement de la distribution (moment centré ordre 4)
    x = double(x(:));
    m = mean(x);
    k = mean((x - m).^4) / (std(x)^4 + 1e-10);
end

function out = myRgb2gray(img)
    % Remplace rgb2gray — conversion RGB→gris sans Image Processing Toolbox
    img = double(img);
    if size(img, 3) == 3
        out = 0.2989 * img(:,:,1) + 0.5870 * img(:,:,2) + 0.1140 * img(:,:,3);
    else
        out = img(:,:,1);
    end
end

function p = myPrctile(x, pct)
    % Remplace prctile — percentile sans Statistics Toolbox
    x   = sort(double(x(:)));
    n   = length(x);
    idx = (pct / 100) * (n - 1) + 1;
    lo  = floor(idx);
    hi  = ceil(idx);
    if lo == hi
        p = x(lo);
    else
        p = x(lo) + (idx - lo) * (x(hi) - x(lo));
    end
end

function G = myGlcm(img, offset, nLevels)
    % Remplace graycomatrix — matrice de co-occurrence des niveaux de gris
    img = double(img);
    img = round((img - min(img(:))) / (max(img(:)) - min(img(:)) + eps) * (nLevels - 1)) + 1;
    img = uint8(img);
    [H, W] = size(img);
    G = zeros(nLevels, nLevels);
    dr = offset(1);
    dc = offset(2);
    r1 = max(1, 1-dr) : min(H, H-dr);
    c1 = max(1, 1-dc) : min(W, W-dc);
    r2 = r1 + dr;
    c2 = c1 + dc;
    for i = 1:length(r1)
        for j = 1:length(c1)
            a = img(r1(i), c1(j));
            b = img(r2(i), c2(j));
            G(a, b) = G(a, b) + 1;
            G(b, a) = G(b, a) + 1;   % symétrique
        end
    end
    s = sum(G(:));
    if s > 0, G = G / s; end
end

function [contrast, correlation, energy, homogeneity] = myGlcmProps(G)
    % Remplace graycoprops — 4 descripteurs GLCM sans Image Processing Toolbox
    n  = size(G, 1);
    [I, J] = meshgrid(1:n, 1:n);
    I = I'; J = J';
    contrast    = sum(sum(G .* (I - J).^2));
    energy      = sum(sum(G .^ 2));
    homogeneity = sum(sum(G ./ (1 + abs(I - J))));
    mu_i = sum(sum(I .* G));
    mu_j = sum(sum(J .* G));
    si   = sqrt(sum(sum(G .* (I - mu_i).^2)) + eps);
    sj   = sqrt(sum(sum(G .* (J - mu_j).^2)) + eps);
    correlation = sum(sum(G .* (I - mu_i) .* (J - mu_j))) / (si * sj);
end
