# Separarea proceselor inflamatorii de leziuni PIRADS 4 în mpMRI sintetice (PCA și SVD)

Proiect de algebră liniară aplicată (ASE) — modelul aditiv $X = F + L_{\text{inf}} + L_{\text{lez}} + E \in \mathbb{R}^{4096 \times 10}$, aplicând centrarea PCA, descompunerea în valori singulare (SVD), selecția rangului prin $\text{EVR}_{\text{cum}} \ge 95\%$ și validarea Eckart–Young–Mirsky.

## Conținutul depozitului
- `separare_mpmri_svd.py` — scriptul complet (`numpy`, `matplotlib`) pentru generarea datelor sintetice, separarea componentelor și validarea numerică.
- `figura_A_scree_EVR.png` — valorile singulare ($\sigma_i$) și varianța explicată cumulativă ($\text{EVR}_{\text{cum}}$).
- `figura_B_separare_spatiala.png` — comparația spațială 2D pe faza dinamică DCE (date observate, componente reale vs. reconstruite și reziduu).
- `figura_C_semnaturi.png` — semnăturile fiziologice reale comparate cu vectorii singulari drepți extrași prin SVD.

## Rulare locală
```bash
pip install numpy matplotlib
python separare_mpmri_svd.py
