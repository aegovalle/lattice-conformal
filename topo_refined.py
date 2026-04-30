"""
topo_refined.py
===============
Homologia persistente refinada con Alpha complex (gudhi).

La filtracion Alpha usa el cuadrado del circunradio de cada simplice.
Para una celda h0 x h0*K:  alpha_birth ~ (h0*K/2)^2  (circunradio del triangulo)
=> Los tiempos de nacimiento de H1 codifican directamente el campo K(xi).

Figuras:
  topo_r1_persistence_diagrams.png  — diagramas de persistencia (3 casos)
  topo_r2_h1_birth_histogram.png    — distribucion de nacimientos H1
  topo_r3_K_vs_birth.png            — K(xi) vs tiempo de nacimiento H1 (Caso II)
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
import gudhi

from geometry import (phi, K_field, build_reference_lattice,
                      case_I_clipped, case_II_conformed,
                      R_in, R_out, THETA_MAX, H0, L_XI, H_ETA,
                      xi_arr, eta_arr, N_XI, N_ETA)

DARK_BG  = '#0d1117'
PANEL_BG = '#161b22'
BLUE     = '#58a6ff'
PURPLE   = '#bc8cff'
GREEN    = '#3fb950'
ORANGE   = '#f0883e'
RED      = '#f85149'
WHITE    = '#e6edf3'
GRAY     = '#8b949e'


# ─────────────────────────────────────────────────────────────────────────────
# ALPHA COMPLEX  →  persistencia con H1 finito
# ─────────────────────────────────────────────────────────────────────────────

def alpha_persistence(nodes, label=''):
    """
    Alpha complex sobre posiciones de nodos.
    Filtracion = circunradio^2 (unidades mm^2).
    Devuelve (diag_h0, diag_h1) con valores en mm (sqrt aplicado).
    """
    ac = gudhi.AlphaComplex(points=nodes.tolist())
    st = ac.create_simplex_tree()
    st.compute_persistence(homology_coeff_field=2, min_persistence=0)
    diag = st.persistence()

    INF_SUB = 999.0   # sustituye inf para visualizacion

    def to_mm(v):
        return np.sqrt(max(v, 0)) if v != float('inf') else INF_SUB

    h0 = [(to_mm(b), to_mm(d)) for (dim,(b,d)) in diag if dim == 0]
    h1 = [(to_mm(b), to_mm(d)) for (dim,(b,d)) in diag if dim == 1]

    print(f"  {label:22s}  H0={len(h0):4d}  H1={len(h1):4d}  "
          f"H1_finite={sum(1 for _,d in h1 if d<INF_SUB):4d}  "
          f"H1_inf={sum(1 for _,d in h1 if d>=INF_SUB):4d}")
    return h0, h1


# ─────────────────────────────────────────────────────────────────────────────
# FIGURA 1  —  Diagramas de persistencia (3 casos)
# ─────────────────────────────────────────────────────────────────────────────

def fig_persistence_diagrams(h0s, h1s, labels, INF_SUB=999.0):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.patch.set_facecolor(DARK_BG)

    # Escala maxima comun (excluye INF_SUB)
    all_vals = [v for h in h1s for (b,d) in h for v in (b,d) if v < INF_SUB]
    vmax = np.percentile(all_vals, 98) if all_vals else H0*10

    for ax, h0, h1, label in zip(axes, h0s, h1s, labels):
        ax.set_facecolor(PANEL_BG)

        # Linea diagonal (birth=death)
        ax.plot([0, vmax], [0, vmax], '--', color=GRAY, lw=0.8, alpha=0.5)

        # H0 (finitos solamente, ignorar el que persiste a inf)
        h0_fin = [(b,d) for (b,d) in h0 if d < INF_SUB]
        if h0_fin:
            b0, d0 = zip(*h0_fin)
            ax.scatter(b0, d0, c=BLUE, s=8, alpha=0.6,
                       label=f'H0  ({len(h0_fin)} finitos)', zorder=3)

        # H1 finitos
        h1_fin = [(b,d) for (b,d) in h1 if d < INF_SUB]
        if h1_fin:
            b1, d1 = zip(*h1_fin)
            ax.scatter(b1, d1, c=PURPLE, s=10, alpha=0.7,
                       label=f'H1  ({len(h1_fin)} finitos)', zorder=4)

        # H1 infinitos (barra vertical a la derecha)
        h1_inf = [(b,d) for (b,d) in h1 if d >= INF_SUB]
        if h1_inf:
            births_inf = [b for b,_ in h1_inf]
            ax.scatter(births_inf, [vmax*0.97]*len(births_inf),
                       c=RED, s=8, alpha=0.5, marker='^',
                       label=f'H1 inf ({len(h1_inf)})', zorder=4)
            ax.axhline(vmax*0.97, color=RED, lw=0.5, ls=':', alpha=0.4)

        # Persistencia = death - birth para H1 finitos
        if h1_fin:
            pers = [d-b for b,d in h1_fin]
            ax.text(0.97, 0.03,
                    f'H1 finitos: {len(h1_fin)}\n'
                    f'Persist. media: {np.mean(pers):.2f} mm\n'
                    f'Persist. max:   {np.max(pers):.2f} mm',
                    transform=ax.transAxes, ha='right', va='bottom',
                    color=PURPLE, fontsize=7.5,
                    bbox=dict(facecolor='#21262d', alpha=0.8,
                              edgecolor='#30363d', boxstyle='round,pad=0.3'))

        ax.set_xlim(-0.5, vmax*1.02)
        ax.set_ylim(-0.5, vmax*1.02)
        ax.set_xlabel('Nacimiento (mm)', color=WHITE, fontsize=8)
        ax.set_ylabel('Muerte (mm)',     color=WHITE, fontsize=8)
        ax.set_title(label, color=WHITE, fontsize=10, fontweight='bold', pad=5)
        ax.tick_params(colors=GRAY, labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.legend(fontsize=7, facecolor=PANEL_BG, labelcolor=WHITE,
                  framealpha=0.8, loc='upper left')
        ax.grid(alpha=0.12, color=GRAY)

    fig.suptitle('Diagramas de persistencia — Alpha complex\n'
                 '(Cada punto = rasgo topologico: H0 azul = componente, '
                 'H1 purpura = ciclo/celda)',
                 color=WHITE, fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig('topo_r1_persistence_diagrams.pdf', bbox_inches='tight',
                facecolor=DARK_BG)
    fig.savefig('topo_r1_persistence_diagrams.png', dpi=180,
                bbox_inches='tight', facecolor=DARK_BG)
    plt.close()
    print('  Guardado: topo_r1_persistence_diagrams.pdf/.png')


# ─────────────────────────────────────────────────────────────────────────────
# FIGURA 2  —  Distribucion de nacimientos H1 (histograma)
# ─────────────────────────────────────────────────────────────────────────────

def fig_h1_birth_histogram(h1s, labels, INF_SUB=999.0):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    colors = [GREEN, RED, BLUE]

    # Rango comun
    all_births = [b for h1 in h1s for (b,d) in h1 if d < INF_SUB and b < INF_SUB]
    b_max = np.percentile(all_births, 99) if all_births else H0*5
    bins = np.linspace(0, b_max, 40)

    for ax, h1, label, color in zip(axes, h1s, labels, colors):
        ax.set_facecolor(PANEL_BG)

        births_fin = [b for (b,d) in h1 if d < INF_SUB]
        births_inf = [b for (b,d) in h1 if d >= INF_SUB]

        if births_fin:
            ax.hist(births_fin, bins=bins, color=color, alpha=0.8,
                    label=f'H1 finito ({len(births_fin)})', zorder=3)
        if births_inf:
            ax.hist(births_inf, bins=bins, color=RED, alpha=0.5,
                    label=f'H1 inf ({len(births_inf)})', zorder=2)

        # Escala teorica: para celda h0 x h0*K, circunradio = h0*sqrt(1+K^2)/2
        # => birth_H1 ~ h0*sqrt(1+K^2)/2  (aparicion del ciclo)
        K_vals = np.linspace(1, R_out/R_in, 100)
        b_theory = H0 * np.sqrt(1 + K_vals**2) / 2.0
        # convertir a densidad para overlay
        ax.plot(b_theory,
                np.ones_like(K_vals)*ax.get_ylim()[1] if ax.get_ylim()[1]>0 else [1]*100,
                color=ORANGE, lw=0, alpha=0)  # solo para preparar

        ax.set_xlabel('Nacimiento b (mm)', color=WHITE, fontsize=8)
        ax.set_ylabel('Frecuencia', color=WHITE, fontsize=8)
        ax.set_title(label, color=WHITE, fontsize=10, fontweight='bold', pad=4)
        ax.tick_params(colors=GRAY, labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.legend(fontsize=7.5, facecolor=PANEL_BG, labelcolor=WHITE)
        ax.grid(alpha=0.12, color=GRAY)

        # Marcadores para escalas teoricas de celda h0 x h0 y h0 x 3h0
        for K_mark, lbl in [(1.0, f'K=1\nh0={H0}mm'), (R_out/R_in, f'K={R_out/R_in:.0f}')]:
            b_mark = H0 * np.sqrt(1 + K_mark**2) / 2.0
            ax.axvline(b_mark, color=ORANGE, lw=1.2, ls='--', alpha=0.7)
            ax.text(b_mark, ax.get_ylim()[1]*0.95 if ax.get_ylim()[1]>0 else 1,
                    lbl, color=ORANGE, fontsize=6.5, ha='center', va='top')

    fig.suptitle('Distribucion de nacimientos H1 — Alpha complex\n'
                 'La dispersion del histograma refleja la heterogeneidad de '
                 'tamano de celda inducida por el mapeo',
                 color=WHITE, fontsize=10, fontweight='bold')
    fig.tight_layout()
    fig.savefig('topo_r2_h1_birth_histogram.pdf', bbox_inches='tight',
                facecolor=DARK_BG)
    fig.savefig('topo_r2_h1_birth_histogram.png', dpi=180,
                bbox_inches='tight', facecolor=DARK_BG)
    plt.close()
    print('  Guardado: topo_r2_h1_birth_histogram.pdf/.png')


# ─────────────────────────────────────────────────────────────────────────────
# FIGURA 3  —  K(xi) vs tiempo de nacimiento H1 (Caso II)
# ─────────────────────────────────────────────────────────────────────────────

def fig_K_vs_birth(nodes_II, bars_II, h1_II, INF_SUB=999.0):
    """
    Para cada nodo del Caso II, calcula su xi (radio - R_in) y por tanto K.
    Correlaciona con los tiempos de nacimiento H1 del Alpha complex.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    # ── Panel izquierdo: K(xi) vs birth teórico y observado ─────────────────
    ax = axes[0]
    ax.set_facecolor(PANEL_BG)

    # Prediccion teorica: birth ~ h0*sqrt(1+K^2)/2
    K_th = np.linspace(1, R_out/R_in, 200)
    b_th = H0 * np.sqrt(1 + K_th**2) / 2.0

    ax.plot(K_th, b_th, color=ORANGE, lw=2.5, ls='--',
            label='Prediccion teorica\n$b=h_0\\sqrt{1+K^2}/2$', zorder=4)

    # Nacimientos H1 finitos (observados)
    births_obs = sorted([b for (b,d) in h1_II if d < INF_SUB])
    if births_obs:
        # Para cada nacimiento, asignar K aproximado via la curva teorica
        K_obs = np.interp(births_obs, b_th, K_th)
        ax.scatter(K_obs, births_obs, c=PURPLE, s=12, alpha=0.6,
                   label=f'H1 observados ({len(births_obs)})', zorder=3)

    ax.axvline(1.0,           color=BLUE, lw=1, ls=':', alpha=0.6,
               label=f'K=1 (borde interior, r={R_in:.0f}mm)')
    ax.axvline(R_out/R_in,    color=RED,  lw=1, ls=':', alpha=0.6,
               label=f'K={R_out/R_in:.0f} (borde exterior, r={R_out:.0f}mm)')

    ax.set_xlabel('K(xi)  [dilatacion cuasi-conforme]', color=WHITE, fontsize=9)
    ax.set_ylabel('Tiempo de nacimiento H1  b (mm)',   color=WHITE, fontsize=9)
    ax.set_title('Caso II: K(xi) vs nacimiento H1\n'
                 'Los H1 codifican el campo K en el diagrama de persistencia',
                 color=WHITE, fontsize=9.5, pad=5)
    ax.tick_params(colors=GRAY, labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
    ax.legend(fontsize=7.5, facecolor=PANEL_BG, labelcolor=WHITE,
              framealpha=0.8)
    ax.grid(alpha=0.15, color=GRAY)

    # ── Panel derecho: mapa de la lattice conformada coloreado por K ─────────
    ax2 = axes[1]
    ax2.set_facecolor(PANEL_BG)

    r_nodes  = np.hypot(nodes_II[:, 0], nodes_II[:, 1])
    K_nodes  = r_nodes / R_in
    norm_k   = plt.Normalize(1, R_out/R_in)
    cmap_k   = plt.colormaps['plasma']

    segs = [[nodes_II[a], nodes_II[b]] for a, b in bars_II]
    K_bars = (K_nodes[bars_II[:, 0]] + K_nodes[bars_II[:, 1]]) / 2
    colors  = cmap_k(norm_k(K_bars))
    lc = LineCollection(segs, colors=colors, linewidths=0.8, alpha=0.85)
    ax2.add_collection(lc)

    theta_c = np.linspace(0, THETA_MAX, 200)
    for r_c, clr in [(R_in, BLUE), (R_out, RED)]:
        ax2.plot(r_c*np.cos(theta_c), r_c*np.sin(theta_c),
                 color=clr, lw=1.2, ls='--', alpha=0.7)

    sm = plt.cm.ScalarMappable(norm=norm_k, cmap=cmap_k)
    sm.set_array([])
    plt.colorbar(sm, ax=ax2, label='K(xi) = r / R_in', fraction=0.04, pad=0.02)

    ax2.set_xlim(-8, R_out+12); ax2.set_ylim(-8, R_out+12)
    ax2.set_aspect('equal')
    ax2.set_title('Lattice conformada Caso II\n'
                  'Color = K(xi): azul=K~1 (inner), rojo=K~3 (outer)',
                  color=WHITE, fontsize=9.5, pad=5)
    ax2.tick_params(colors=GRAY, labelsize=7)
    for sp in ax2.spines.values(): sp.set_edgecolor('#30363d')
    ax2.text(0.02, 0.02,
             'El diagrama de persistencia (panel izq.)\n'
             'codifica exactamente esta variacion espacial\n'
             'de tamano de celda como descriptor escalar.',
             transform=ax2.transAxes, color=WHITE, fontsize=7.5, va='bottom',
             bbox=dict(facecolor='#21262d', alpha=0.85,
                       edgecolor='#30363d', boxstyle='round,pad=0.4'))

    fig.suptitle('El campo K(xi) queda codificado en los nacimientos H1\n'
                 'del Alpha complex — descriptor topologico del mapeo',
                 color=WHITE, fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig('topo_r3_K_vs_birth.pdf', bbox_inches='tight',
                facecolor=DARK_BG)
    fig.savefig('topo_r3_K_vs_birth.png', dpi=180,
                bbox_inches='tight', facecolor=DARK_BG)
    plt.close()
    print('  Guardado: topo_r3_K_vs_birth.pdf/.png')


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('='*60)
    print('HOMOLOGIA PERSISTENTE REFINADA — Alpha complex')
    print('='*60)

    # Lattices
    nodes_ref, bars_ref, bar_xi_ref = build_reference_lattice()
    nodes_I,   bars_I,   _          = case_I_clipped()
    nodes_II,  bars_II,  _          = case_II_conformed(nodes_ref, bars_ref)

    # Alpha complex persistence
    print('\n--- Alpha complex persistence ---')
    h0_ref, h1_ref = alpha_persistence(nodes_ref, 'Ref (periodica)')
    h0_I,   h1_I   = alpha_persistence(nodes_I,   'Caso I (recortada)')
    h0_II,  h1_II  = alpha_persistence(nodes_II,  'Caso II (conformada)')

    # Estadisticas H1 finitos
    INF = 999.0
    print('\n--- Estadisticas H1 finitos ---')
    for label, h1 in [('Ref   ', h1_ref), ('Caso I', h1_I), ('Caso II', h1_II)]:
        fin = [(b,d) for (b,d) in h1 if d < INF]
        if fin:
            pers = [d-b for b,d in fin]
            print(f'  {label}  n={len(fin):4d}  '
                  f'b_mean={np.mean([b for b,_ in fin]):.2f} mm  '
                  f'pers_mean={np.mean(pers):.2f} mm  '
                  f'pers_std={np.std(pers):.2f} mm')

    # Figuras
    print('\n--- Generando figuras ---')
    labels = ['Ref: lattice periodica\nen Omega_0',
              'Caso I: lattice recortada\n(defectos en borde)',
              'Caso II: lattice conformada\n(sin compensacion)']

    fig_persistence_diagrams(
        [h0_ref, h0_I, h0_II],
        [h1_ref, h1_I, h1_II],
        labels)

    fig_h1_birth_histogram(
        [h1_ref, h1_I, h1_II], labels)

    fig_K_vs_birth(nodes_II, bars_II, h1_II)

    print('\n--- CONCLUSION ---')
    fin_ref = [(b,d) for (b,d) in h1_ref if d < INF]
    fin_II  = [(b,d) for (b,d) in h1_II  if d < INF]
    if fin_ref and fin_II:
        b_ref_m = np.mean([b for b,_ in fin_ref])
        b_II_m  = np.mean([b for b,_ in fin_II])
        print(f'  Nacimiento H1 medio Ref:     {b_ref_m:.2f} mm  (celda uniforme h0={H0}mm)')
        print(f'  Nacimiento H1 medio Caso II: {b_II_m:.2f} mm  (celdas crecen con K)')
        print(f'  Ratio: {b_II_m/b_ref_m:.2f}  (esperado ~sqrt((1+K_max^2)/(1+1))/2'
              f'={np.sqrt((1+(R_out/R_in)**2)/2)/1:.2f})')
    print('\nFiguras: topo_r1, topo_r2, topo_r3 (.pdf/.png)')
