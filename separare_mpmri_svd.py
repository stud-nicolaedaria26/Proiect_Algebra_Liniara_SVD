"""
=====================================================================
Separarea proceselor inflamatorii de leziunile prostatice suspecte
(PIRADS 4) în date mpMRI sintetice, folosind PCA și SVD
=====================================================================
Proiect de algebră liniară aplicată — Secțiunea 3 (3.1 – 3.6)

Modelul aditiv (Secțiunea 2.2):
    X = F + L_inf + L_lez + E        ∈ R^{m×n},   m = 4096 pixeli, n = 10 achiziții

Etapele implementate:
    1. Modelarea datelor sintetice               (Secțiunea 3.1)
    2. Centrarea datelor și PCA                  (Secțiunea 3.2)
    3. Descompunerea în valori singulare (SVD)   (Secțiunea 3.3)
    4. Selecția rangului optim k                 (Secțiunea 3.4)
    5. Separarea și reconstrucția selectivă      (Secțiunea 3.5)
    6. Validarea matematică                      (Secțiunea 3.6)

Dependențe: numpy și matplotlib (nimic altceva).
Rulare:     python separare_mpmri_svd.py
Ieșiri:     figura_A_scree_EVR.png, figura_B_separare_spatiala.png,
            figura_C_semnaturi.png
"""

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# 0. PARAMETRI GLOBALI
# =============================================================================
SEED = 42                       # seed fix, pentru reproductibilitate
H, W = 64, 64                   # secțiune 2D de prostată (pixeli)
M = H * W                       # m = 4096 pixeli vectorizați (linii ale lui X)
ETICHETE = ["T2W", "ADC"] + [f"DCE(t{j})" for j in range(1, 9)]
N = len(ETICHETE)               # n = 10 achiziții mpMRI (coloane ale lui X)
T_FAZE = np.arange(1, 9)        # indicii fazelor dinamice DCE(t1)...DCE(t8)
SIGMA_ZGOMOT = 0.01             # abaterea standard a zgomotului gaussian (E)
PRAG_EVR = 0.95                 # pragul ratei varianței explicate cumulative
IDX_DCE_VARF = 3                # coloana DCE(t2) = faza de vârf a leziunii (Fig. B)


# =============================================================================
# FUNCȚII AUXILIARE
# =============================================================================
def gauss_2d(xx, yy, x0, y0, sigma):
    """Pată gaussiană 2D, cu valoarea maximă 1 în centru."""
    return np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))


def grila_pixeli():
    """
    Coordonatele normalizate ale pixelilor (în [-1, 1]), vectorizate
    linie cu linie, astfel încât reshape(H, W) să reconstruiască imaginea.
    """
    x = np.linspace(-1, 1, W)
    y = np.linspace(-1, 1, H)
    xx, yy = np.meshgrid(x, y)
    return xx.ravel(), yy.ravel()


def centreaza(A):
    """Scade media pe coloane: A_c = A - 1_m μ^T (utilizat pentru adevărul de bază)."""
    return A - np.outer(np.ones(M), A.mean(axis=0))


def eroare_rel(A, B):
    """Eroarea relativă în norma Frobenius: ||A - B||_F / ||B||_F."""
    return np.linalg.norm(A - B, "fro") / np.linalg.norm(B, "fro")


def cosinus(a, b):
    """Cosinusul unghiului dintre doi vectori (1 = aceeași direcție)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _grafic(ax, img, titlu, cmap, vmin=None, vmax=None):
    """Afișează o hartă 2D cu titlu și colorbar."""
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(titlu, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# =============================================================================
# ETAPA 1 — Modelarea datelor sintetice (Secțiunea 3.1)
# =============================================================================
def etapa_1_modelare_date():
    """
    Construiește X = F + L_inf + L_lez + E, cu adevărul de bază cunoscut.

    Returnează un dicționar cu matricea observată și toate componentele
    reale (ground truth), necesare pentru validare.
    """
    np.random.seed(SEED)
    xx, yy = grila_pixeli()

    # --- F: fundal sănătos, intensitate constantă pe fiecare achiziție (rang 1)
    f_vec = np.array([0.60, 0.35, 0.40, 0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.60])
    F = np.tile(f_vec, (M, 1))                       # F = 1_m f^T

    # --- L_inf = u_inf v_inf^T (rang 1): pată difuză, semnătură inflamatorie
    u_inf = 0.5 * gauss_2d(xx, yy, x0=-0.30, y0=0.20, sigma=0.35)
    v_inf = np.empty(N)
    v_inf[0] = 0.5                                   # T2W: semnal moderat
    v_inf[1] = 0.5                                   # ADC: difuzie moderată
    v_inf[2:] = 0.6 * ((T_FAZE - 1) / 7.0) ** 2      # DCE: încărcare lentă, persistentă
    L_inf = np.outer(u_inf, v_inf)

    # --- L_lez = u_lez v_lez^T (rang 1): pată mică, bine conturată (PIRADS 4)
    u_lez = gauss_2d(xx, yy, x0=0.40, y0=-0.30, sigma=0.08)
    v_lez = np.empty(N)
    v_lez[0] = 0.10                                  # T2W: semnal scăzut
    v_lez[1] = 0.02                                  # ADC: restricție puternică
    # DCE: încărcare rapidă până la t2, apoi washout (scădere exponențială)
    v_lez[2:] = np.where(T_FAZE <= 2, 0.5 * T_FAZE, np.exp(-(T_FAZE - 2.0)))
    L_lez = np.outer(u_lez, v_lez)

    # --- E: zgomot gaussian, medie 0, dispersie mică (rang maxim)
    E = SIGMA_ZGOMOT * np.random.randn(M, N)

    # --- Modelul aditiv
    X = F + L_inf + L_lez + E

    print(f"  Dimensiunea matricei observate: X ∈ R^({M} × {N})")
    print(f"  rang(F)     = {np.linalg.matrix_rank(F)}")
    print(f"  rang(L_inf) = {np.linalg.matrix_rank(L_inf)}")
    print(f"  rang(L_lez) = {np.linalg.matrix_rank(L_lez)}")
    print(f"  rang(E)     = {np.linalg.matrix_rank(E)}")

    return {
        "X": X, "F": F, "L_inf": L_inf, "L_lez": L_lez, "E": E,
        "u_inf": u_inf, "v_inf": v_inf, "u_lez": u_lez, "v_lez": v_lez,
    }


# =============================================================================
# ETAPA 2 — Centrarea datelor și PCA (Secțiunea 3.2)
# =============================================================================
def etapa_2_centrare_pca(X):
    """Centrează datele și calculează valorile/vectorii proprii ai matricei de covarianță."""
    # 1. Vectorul medie pe coloane: μ_j = (1/m) Σ_i X_ij
    mu = X.mean(axis=0)

    # 2. Centrarea: X_c = X - 1_m μ^T (elimină nivelul mediu al fundalului)
    Xc = X - np.outer(np.ones(M), mu)

    # 3. Matricea de covarianță între cele n secvențe: Σ_cov = 1/(m-1) X_c^T X_c
    Sigma_cov = (Xc.T @ Xc) / (M - 1)

    # 4. Valorile proprii λ_i și vectorii proprii (axele PCA), ordonate descrescător
    lam, V_pca = np.linalg.eigh(Sigma_cov)           # matrice simetrică
    ordine = np.argsort(lam)[::-1]
    lam = np.clip(lam[ordine], 0.0, None)            # eliminăm erorile numerice negative
    V_pca = V_pca[:, ordine]

    return mu, Xc, Sigma_cov, lam, V_pca


# =============================================================================
# ETAPA 3 — Descompunerea în valori singulare (Secțiunea 3.3)
# =============================================================================
def etapa_3_svd(Xc, lam, V_pca):
    """Aplică SVD pe X_c și verifică echivalența cu PCA."""
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    # Verificări: reconstrucția exactă și ortogonalitatea bazelor
    eroare_recon = np.linalg.norm(Xc - U @ np.diag(S) @ Vt, "fro")
    ortog_U = np.linalg.norm(U.T @ U - np.eye(N))
    ortog_V = np.linalg.norm(Vt @ Vt.T - np.eye(N))
    print(f"  ||X_c - U Σ V^T||_F = {eroare_recon:.3e}")
    print(f"  ||U^T U - I||       = {ortog_U:.3e}   ||V^T V - I|| = {ortog_V:.3e}")

    # Echivalența PCA ⟷ SVD: λ_i = σ_i² / (m - 1)
    lam_din_svd = S ** 2 / (M - 1)
    dif_valori = np.max(np.abs(lam - lam_din_svd))
    dif_vectori = np.max(np.abs(np.abs(V_pca) - np.abs(Vt.T)))  # up to semn
    print(f"  max |λ_i - σ_i²/(m-1)|         = {dif_valori:.3e}")
    print(f"  max | |v_i^PCA| - |v_i^SVD| |  = {dif_vectori:.3e}  (vectorii coincid până la semn)")

    return U, S, Vt


# =============================================================================
# ETAPA 4 — Selecția rangului optim k (Secțiunea 3.4)
# =============================================================================
def etapa_4_rang_optim(S):
    """Alege cel mai mic k pentru care EVR_cum(k) >= 0.95."""
    energie = S ** 2
    EVR = energie / energie.sum()                    # EVR_i
    EVR_cum = np.cumsum(EVR)                         # EVR_cum(k)
    k = int(np.argmax(EVR_cum >= PRAG_EVR)) + 1      # cel mai mic k cu EVR_cum >= 95%

    print(f"  {'i':>3} {'σ_i':>12} {'EVR_i (%)':>12} {'EVR_cum (%)':>13}")
    for i in range(len(S)):
        marcaj = "  <-- k optim" if i + 1 == k else ""
        print(f"  {i + 1:>3} {S[i]:>12.4f} {100 * EVR[i]:>12.2f} "
              f"{100 * EVR_cum[i]:>13.2f}{marcaj}")
    print(f"  Rang optim ales: k = {k}")

    return k, EVR, EVR_cum


# =============================================================================
# ETAPA 5 — Separarea și reconstrucția selectivă (Secțiunea 3.5)
# =============================================================================
def etapa_5_separare(Xc, U, S, Vt, k, truths):
    """
    Trunchiază SVD la rangul k, reconstruiește separat componentele de
    rang 1, le etichetează (leziune / inflamație) și corectează semnul.
    """
    if k < 2:
        raise ValueError("Separarea necesită k >= 2 (două surse patologice).")

    # 1. Trunchierea SVD: X̂_c = U_k Σ_k V_k^T = Σ_{i ≤ k} σ_i u_i v_i^T
    Xc_hat = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]

    # 2. Componentele de rang 1 corespunzătoare primelor două valori singulare
    L1 = S[0] * np.outer(U[:, 0], Vt[0, :])
    L2 = S[1] * np.outer(U[:, 1], Vt[1, :])

    # 3. Etichetare automată: comparăm fiecare componentă cu adevărul de bază
    #    (componentele reale centrate). Eroarea este invariantă la semn,
    #    deoarece σ u v^T nu se schimbă dacă u și v își schimbă semnul simultan.
    eps = np.array([
        [eroare_rel(L1, truths["Lc_lez"]), eroare_rel(L1, truths["Lc_inf"])],
        [eroare_rel(L2, truths["Lc_lez"]), eroare_rel(L2, truths["Lc_inf"])],
    ])
    if eps[0, 0] + eps[1, 1] <= eps[0, 1] + eps[1, 0]:
        i_lez, i_inf = 0, 1
    else:
        i_lez, i_inf = 1, 0

    # 4. Corecția ambiguității de semn din SVD: dacă corelația lui v_i cu
    #    semnătura reală este negativă, inversăm semnul atât la u_i cât și la v_i.
    U_fix = U.copy()
    Vt_fix = Vt.copy()
    for i, v_real in [(i_lez, truths["v_lez"]), (i_inf, truths["v_inf"])]:
        if np.dot(Vt_fix[i], v_real) < 0:
            U_fix[:, i] *= -1
            Vt_fix[i, :] *= -1

    # 5. Reconstrucția separată, ca matrice de rang 1
    L_lez_hat = S[i_lez] * np.outer(U_fix[:, i_lez], Vt_fix[i_lez, :])
    L_inf_hat = S[i_inf] * np.outer(U_fix[:, i_inf], Vt_fix[i_inf, :])

    # 6. Zgomotul rezidual: diferența dintre datele centrate și aproximarea de rang k
    E_hat = Xc - Xc_hat

    print(f"  Componenta {i_lez + 1} (σ = {S[i_lez]:.4f}) -> leziune  (L_lez_hat)")
    print(f"  Componenta {i_inf + 1} (σ = {S[i_inf]:.4f}) -> inflamație (L_inf_hat)")
    print(f"  Matricea erorilor relative (linii: L1, L2; coloane: lez, inf):")
    print(f"      [{eps[0, 0]:.4f}  {eps[0, 1]:.4f}]")
    print(f"      [{eps[1, 0]:.4f}  {eps[1, 1]:.4f}]")

    return {
        "Xc_hat": Xc_hat,
        "L1": L1, "L2": L2,
        "L_lez_hat": L_lez_hat, "L_inf_hat": L_inf_hat,
        "E_hat": E_hat,
        "u_lez_hat": U_fix[:, i_lez], "v_lez_hat": Vt_fix[i_lez, :],
        "u_inf_hat": U_fix[:, i_inf], "v_inf_hat": Vt_fix[i_inf, :],
        "i_lez": i_lez, "i_inf": i_inf,
    }


# =============================================================================
# ETAPA 6 — Validarea matematică (Secțiunea 3.6)
# =============================================================================
def etapa_6_validare(Xc, res, S, k, truths):
    """Verifică teoria aproximării de rang redus și calitatea separării."""
    Xc_hat = res["Xc_hat"]

    # 6.1 Norma Frobenius și Teorema Eckart–Young–Mirsky
    eroare_F = np.linalg.norm(Xc - Xc_hat, "fro")
    teorie_F = np.sqrt(np.sum(S[k:] ** 2))           # sqrt(Σ_{i>k} σ_i²)

    # 6.2 Norma spectrală (norma 2): eroarea = σ_{k+1}
    eroare_2 = np.linalg.norm(Xc - Xc_hat, 2)
    teorie_2 = S[k]                                  # σ_{k+1} în indexare 1-based

    # 6.3 Erori relative de reconstrucție pentru componentele reale (centrate)
    eps_lez = eroare_rel(res["L_lez_hat"], truths["Lc_lez"])
    eps_inf = eroare_rel(res["L_inf_hat"], truths["Lc_inf"])

    print("  6.1 Norma Frobenius (Eckart–Young–Mirsky):")
    print(f"      ||X_c - X̂_c||_F              = {eroare_F:.6e}")
    print(f"      sqrt(Σ_(i>k) σ_i²)            = {teorie_F:.6e}")
    print(f"      diferența                     = {abs(eroare_F - teorie_F):.3e}")
    print("  6.2 Norma spectrală:")
    print(f"      ||X_c - X̂_c||_2              = {eroare_2:.6e}")
    print(f"      σ_(k+1)                       = {teorie_2:.6e}")
    print(f"      diferența                     = {abs(eroare_2 - teorie_2):.3e}")
    print("  6.3 Erori relative de reconstrucție:")
    print(f"      ε_lez = ||L_lez - L̂_lez||_F / ||L_lez||_F = {eps_lez:.6f}")
    print(f"      ε_inf = ||L_inf - L̂_inf||_F / ||L_inf||_F = {eps_inf:.6f}")

    return {"eps_lez": eps_lez, "eps_inf": eps_inf}


# =============================================================================
# VIZUALIZĂRI (Figurile A, B, C)
# =============================================================================
def figura_a_scree_evr(S, EVR_cum, k):
    """Figura A — scree plot (valorile singulare) și EVR cumulativ cu pragul de 95%."""
    indici = np.arange(1, len(S) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Scree plot: valorile singulare σ_i (scară logaritmică)
    ax1.semilogy(indici, S, "o-", color="tab:blue", lw=2, label=r"$\sigma_i$")
    ax1.axvline(k, ls="--", color="gray", label=f"k = {k}")
    ax1.set_xlabel("Indexul i")
    ax1.set_ylabel(r"$\sigma_i$ (scară logaritmică)")
    ax1.set_title(r"Scree plot — valorile singulare $\sigma_i$ ale lui $X_c$")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # EVR cumulativ cu linia de prag 95%
    ax2.plot(indici, 100 * EVR_cum, "s-", color="tab:green", lw=2,
             label=r"$EVR_{cum}(k)$")
    ax2.axhline(100 * PRAG_EVR, ls="--", color="red", label=f"prag {100 * PRAG_EVR:.0f}%")
    ax2.axvline(k, ls=":", color="gray", label=f"k optim = {k}")
    ax2.set_xlabel("Numărul de componente k")
    ax2.set_ylabel("EVR cumulativ (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Rata varianței explicate cumulative")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig("figura_A_scree_EVR.png", dpi=200)
    return fig


def figura_b_separare_spatiala(X, truths, res, j=IDX_DCE_VARF):
    """Figura B — comparație spațială pe o secvență reprezentativă (faza de vârf DCE)."""

    def harta(Mat):
        return Mat[:, j].reshape(H, W)

    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))

    # Rândul 1: X observat | L_lez real | L_lez reconstruit
    _grafic(axs[0, 0], harta(X), r"$X$ (date observate)", "gray")
    lim = max(np.abs(harta(truths["Lc_lez"])).max(),
              np.abs(harta(res["L_lez_hat"])).max())
    _grafic(axs[0, 1], harta(truths["Lc_lez"]), r"$L_{lez}$ real (centrat)",
            "RdBu_r", -lim, lim)
    _grafic(axs[0, 2], harta(res["L_lez_hat"]), r"$\hat{L}_{lez}$ reconstruit (SVD)",
            "RdBu_r", -lim, lim)

    # Rândul 2: L_inf real | L_inf reconstruit | E izolat
    lim = max(np.abs(harta(truths["Lc_inf"])).max(),
              np.abs(harta(res["L_inf_hat"])).max())
    _grafic(axs[1, 0], harta(truths["Lc_inf"]), r"$L_{inf}$ real (centrat)",
            "RdBu_r", -lim, lim)
    _grafic(axs[1, 1], harta(res["L_inf_hat"]), r"$\hat{L}_{inf}$ reconstruit (SVD)",
            "RdBu_r", -lim, lim)
    lim_E = np.abs(harta(res["E_hat"])).max()
    _grafic(axs[1, 2], harta(res["E_hat"]), r"$\hat{E}$ zgomot izolat ($X_c - \hat{X}_c$)",
            "RdBu_r", -lim_E, lim_E)

    fig.suptitle(f"Secțiunea 3.5 — separarea spațială, secvența {ETICHETE[j]}", fontsize=14)
    fig.tight_layout()
    fig.savefig("figura_B_separare_spatiala.png", dpi=200)
    return fig


def figura_c_semnaturi(truths, res):
    """Figura C — semnăturile fiziologice v_lez și v_inf: reale vs. extrase prin SVD."""
    x = np.arange(N)
    w = 0.38
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))

    perechi = [
        (axs[0], r"Semnătura lezională ($v_{lez}$)", truths["v_lez"], res["v_lez_hat"]),
        (axs[1], r"Semnătura inflamatorie ($v_{inf}$)", truths["v_inf"], res["v_inf_hat"]),
    ]
    for ax, titlu, v_real, v_hat in perechi:
        v_real_n = v_real / np.linalg.norm(v_real)   # normalizare pentru comparație
        cos_val = cosinus(v_real_n, v_hat)
        ax.bar(x - w / 2, v_real_n, w, color="tab:blue", label="real (normalizat)")
        ax.bar(x + w / 2, v_hat, w, color="tab:orange",
               label=r"extras prin SVD ($\hat{v}$)")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(ETICHETE, rotation=45, ha="right")
        ax.set_ylabel("Valoare normalizată")
        ax.set_title(f"{titlu}\ncos(real, extras) = {cos_val:+.4f}")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Secțiunea 3.5 — semnăturile fiziologice pe cele n = 10 secvențe", fontsize=14)
    fig.tight_layout()
    fig.savefig("figura_C_semnaturi.png", dpi=200)
    return fig


# =============================================================================
# PROGRAM PRINCIPAL
# =============================================================================
def main():
    print("=" * 74)
    print("SEPARAREA PROCESELOR INFLAMATORII DE LEZIUNI PIRADS 4 — PCA ȘI SVD")
    print("=" * 74)

    # ---------------- ETAPA 1 ----------------
    print("\n[ETAPA 1] Modelarea datelor sintetice (Secțiunea 3.1)")
    date = etapa_1_modelare_date()
    X = date["X"]

    # Adevărul de bază, în spațiul centrat. Centrarea unei matrici de rang 1
    # u v^T dă (u - ū1) v^T, deci componentele centrate rămân de rang 1.
    truths = {
        "Lc_lez": centreaza(date["L_lez"]),
        "Lc_inf": centreaza(date["L_inf"]),
        "v_lez": date["v_lez"],
        "v_inf": date["v_inf"],
    }
    Ec = centreaza(date["E"])

    # ---------------- ETAPA 2 ----------------
    print("\n[ETAPA 2] Centrarea datelor și PCA (Secțiunea 3.2)")
    mu, Xc, Sigma_cov, lam, V_pca = etapa_2_centrare_pca(X)
    print(f"  Vectorul medie μ (primele 4 valori): {np.round(mu[:4], 4)}")
    print(f"  Verificare: max |X_c - (Lc_inf + Lc_lez + Ec)| = "
          f"{np.max(np.abs(Xc - (truths['Lc_inf'] + truths['Lc_lez'] + Ec))):.3e}")
    print(f"  Valori proprii λ_i (descrescător): {np.array2string(lam, precision=4)}")

    # ---------------- ETAPA 3 ----------------
    print("\n[ETAPA 3] Descompunerea în valori singulare (Secțiunea 3.3)")
    U, S, Vt = etapa_3_svd(Xc, lam, V_pca)

    # ---------------- ETAPA 4 ----------------
    print("\n[ETAPA 4] Selecția rangului optim k (Secțiunea 3.4)")
    k, EVR, EVR_cum = etapa_4_rang_optim(S)
    if k != 2:
        print(f"  ATENȚIE: k = {k} diferă de valoarea ideală k = 2 din model.")

    # ---------------- ETAPA 5 ----------------
    print("\n[ETAPA 5] Separarea și reconstrucția selectivă (Secțiunea 3.5)")
    res = etapa_5_separare(Xc, U, S, Vt, k, truths)

    # Verificări suplimentare: corelații cu semnăturile și cu mapele spațiale reale
    u_lez_real = date["u_lez"] - date["u_lez"].mean()
    u_inf_real = date["u_inf"] - date["u_inf"].mean()
    print(f"  cos(v̂_lez, v_lez) = {cosinus(res['v_lez_hat'], truths['v_lez']):+.4f}")
    print(f"  cos(v̂_inf, v_inf) = {cosinus(res['v_inf_hat'], truths['v_inf']):+.4f}")
    print(f"  corelația spațială corr(û_lez, u_lez) = "
          f"{np.corrcoef(res['u_lez_hat'], u_lez_real)[0, 1]:+.4f}")
    print(f"  corelația spațială corr(û_inf, u_inf) = "
          f"{np.corrcoef(res['u_inf_hat'], u_inf_real)[0, 1]:+.4f}")

    # ---------------- ETAPA 6 ----------------
    print("\n[ETAPA 6] Validarea matematică (Secțiunea 3.6)")
    etapa_6_validare(Xc, res, S, k, truths)

    # ---------------- VIZUALIZĂRI ----------------
    print("\n[VIZUALIZĂRI] Generarea figurilor A, B și C")
    figura_a_scree_evr(S, EVR_cum, k)
    figura_b_separare_spatiala(X, truths, res)
    figura_c_semnaturi(truths, res)
    print("  Salvate: figura_A_scree_EVR.png, figura_B_separare_spatiala.png, "
          "figura_C_semnaturi.png")

    plt.show()


if __name__ == "__main__":
    main()