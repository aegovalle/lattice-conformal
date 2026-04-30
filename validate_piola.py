"""
validate_piola.py  --  Prioridad 1
Compara dos enfoques para obtener C_eff de la celda deformada h0 x h0*K:

  A) DIRECTO:  FEM sobre la celda rectangulada h0 x h0*K con CBC lineales.
  B) PIOLA:    Pull-back del tensor C_eff de la celda cuadrada (K=1) via
               la transformada de Piola de cuarto orden:
               C_hat_ijkl = (1/J) F_ia F_jb Cref_abcd F_kc F_ld
               con F = diag(1, K), J = K.

El resultado esperado es que (B) sea una APROXIMACION de (A).
Si el error es grande, la aproximacion de Piola no es valida para ese K.
"""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt

E_S = 210_000.0   # MPa
H0  = 5.0         # mm

# ── Celda X-braced rectangular ─────────────────────────────────────────────
def cell_nodes_edges(K, h0=H0):
    """Nodos: 0=BL, 1=BR, 2=TL, 3=TR. Celda h0*K x h0."""
    Lx, Ly = h0 * K, h0
    nodes = np.array([[0,0],[Lx,0],[0,Ly],[Lx,Ly]], dtype=float)
    edges = np.array([[0,1],[2,3],[0,2],[1,3],[0,3],[1,2]])
    return nodes, edges

# ── C_eff DIRECTO (CBC lineal en celda de 4 nodos) ─────────────────────────
def ceff_direct(K, r_bar, h0=H0):
    """
    Deformacion prescrita u_i = eps_bar . x_i en todos los nodos.
    Para la celda de 4 nodos sin grados de libertad internos, esta es la
    unica solucion compatible con las CBC periodicas (fluctuacion nula).
    Devuelve C en Voigt [11, 22, 12].
    """
    nodes, edges = cell_nodes_edges(K, h0)
    Vol = h0 * K * h0

    load_cases = [
        np.array([[1.,0.],[0.,0.]]),   # eps11 = 1
        np.array([[0.,0.],[0.,1.]]),   # eps22 = 1
        np.array([[0.,.5],[.5,0.]]),   # eps12 = 0.5 (ingenieria: gamma=1)
    ]
    C = np.zeros((3, 3))
    for col, eps_mat in enumerate(load_cases):
        U = np.array([eps_mat @ nodes[i] for i in range(4)]).ravel()
        sig = np.zeros(3)
        for ni, nj in edges:
            dX = nodes[nj] - nodes[ni]
            L  = np.linalg.norm(dX);  t = dX / L
            du = U[2*nj:2*nj+2] - U[2*ni:2*ni+2]
            eps_axial  = du @ t / L
            F_axial    = E_S * np.pi * r_bar**2 * eps_axial
            w = F_axial * L / Vol
            sig[0] += w * t[0]**2
            sig[1] += w * t[1]**2
            sig[2] += w * t[0]*t[1]
        C[:, col] = sig
    return C   # units: MPa * mm^2 / mm^2 = MPa ... but actually N/mm^2

# ── PIOLA TRANSFORM ────────────────────────────────────────────────────────
def piola_transform(C_ref, K):
    """
    Piola transport de cuarto orden: C_hat_IJ = (1/J) Lam_I * Lam_J * C_ref_IJ
    (en Voigt 2D con F diagonal F=diag(1,K), J=K).
    Voigt: 0=(1,1), 1=(2,2), 2=(1,2)
    lam[I] = producto de los lambdas de los 4 indices tensoriales de I.
    Para I=0 (1111): 1*1*1*1=1   -> factor = 1/K
    Para I=1 (2222): K*K*K*K=K^4 -> factor = K^4/K = K^3
    Para I=2 (1122): 1*1*K*K=K^2 -> factor = K^2/K = K  (off-diag)
    """
    J   = float(K)
    lam = np.array([1.0, K])  # lambda_1=1, lambda_2=K
    idx = [(0,0),(1,1),(0,1)]  # Voigt index -> tensor indices (0-based)

    Chat = np.zeros((3,3))
    for I,(i,j) in enumerate(idx):
        for Jj,(k,l) in enumerate(idx):
            factor = lam[i]*lam[j]*lam[k]*lam[l] / J
            Chat[I,Jj] = factor * C_ref[I,Jj]
    return Chat

# ── BARRIDO ────────────────────────────────────────────────────────────────
K_vals    = np.linspace(1.0, 3.0, 9)
rbar_vals = np.array([0.02,0.04,0.06,0.08,0.10,0.12]) * H0

# Matriz de error relativo: shape (nK, nr, 3 componentes)
err_rel = np.zeros((len(K_vals), len(rbar_vals), 3))
C_dir_all  = np.zeros((len(K_vals), len(rbar_vals), 3, 3))
C_hat_all  = np.zeros_like(C_dir_all)

for ki, K in enumerate(K_vals):
    for ri, rb in enumerate(rbar_vals):
        C_dir = ceff_direct(K,   rb)
        C_ref = ceff_direct(1.0, rb)
        C_hat = piola_transform(C_ref, K)
        C_dir_all[ki,ri] = C_dir
        C_hat_all[ki,ri] = C_hat
        # Error relativo por componente diagonal (mas significativa)
        for c in range(3):
            ref_val = abs(C_dir[c,c])
            if ref_val > 1e-12:
                err_rel[ki,ri,c] = 100.0*abs(C_hat[c,c]-C_dir[c,c])/ref_val

# ── FIGURA 1: Error vs K por componente (promedio en r_bar) ────────────────
fig, axes = plt.subplots(1,3,figsize=(14,4.5))
comp_names = ['$C_{11}$ (radial)', '$C_{22}$ (tangencial)', '$C_{12}$ (acoplamiento)']
colors = plt.cm.viridis(np.linspace(0,0.85,len(rbar_vals)))

for c,ax in enumerate(axes):
    for ri,rb in enumerate(rbar_vals):
        ax.plot(K_vals, err_rel[:,ri,c], color=colors[ri], lw=2,
                label=f'$\\bar r={rb:.2f}$mm')
    ax.axhline(5,  ls='--', color='red',  lw=1.3, label='umbral 5%')
    ax.axhline(1,  ls=':',  color='gray', lw=1.0, label='umbral 1%')
    ax.set_title(comp_names[c], fontsize=12)
    ax.set_xlabel('K (distorsion)', fontsize=11)
    ax.set_ylabel('Error relativo (%)' if c==0 else '')
    ax.set_xlim(1,3); ax.grid(True, alpha=0.3)
    if c==2: ax.legend(fontsize=8)

fig.suptitle('Validacion Piola: error relativo de $\\hat{C}_{\\rm Piola}$ vs $C^{\\rm eff}_{\\rm directo}$',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('pres_figs/fig_piola_validation.png', dpi=150, bbox_inches='tight')
print("Figura guardada: pres_figs/fig_piola_validation.png")

# ── FIGURA 2: C_dir vs C_hat para C11 y C22 ───────────────────────────────
fig2, (ax1, ax2) = plt.subplots(1,2,figsize=(10,4.5))
ri_mid = 2  # r_bar = 0.06*h0

ax1.plot(K_vals, C_dir_all[:,ri_mid,0,0]/1e3, 'b-o', lw=2, label='FEM directo')
ax1.plot(K_vals, C_hat_all[:,ri_mid,0,0]/1e3, 'r--s', lw=2, label='Piola')
ax1.set_xlabel('K'); ax1.set_ylabel('$C_{11}$ (kN/mm$^2$)')
ax1.set_title('Componente radial $C_{11}$'); ax1.legend(); ax1.grid(True,alpha=0.3)

ax2.plot(K_vals, C_dir_all[:,ri_mid,1,1]/1e3, 'b-o', lw=2, label='FEM directo')
ax2.plot(K_vals, C_hat_all[:,ri_mid,1,1]/1e3, 'r--s', lw=2, label='Piola')
ax2.set_xlabel('K'); ax2.set_ylabel('$C_{22}$ (kN/mm$^2$)')
ax2.set_title('Componente tangencial $C_{22}$'); ax2.legend(); ax2.grid(True,alpha=0.3)

fig2.suptitle(f'Comparacion directa ($\\bar r = {rbar_vals[ri_mid]:.2f}$ mm)',
              fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('pres_figs/fig_piola_compare.png', dpi=150, bbox_inches='tight')
print("Figura guardada: pres_figs/fig_piola_compare.png")

# ── TABLA CONSOLA ──────────────────────────────────────────────────────────
print("\n=== Error relativo (%) diagonal -- promedio sobre r_bar ===")
print(f"{'K':>5}  {'C11':>8}  {'C22':>8}  {'C12':>8}  {'Max':>8}  {'Valida (<5%)':>14}")
for ki,K in enumerate(K_vals):
    e = err_rel[ki].mean(axis=0)
    ok = "SI" if e.max()<5 else "NO ***"
    print(f"{K:5.2f}  {e[0]:8.2f}  {e[1]:8.2f}  {e[2]:8.2f}  {e.max():8.2f}  {ok:>14}")
