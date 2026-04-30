"""
topo_descriptors.py
===================
Descriptores topologicos de lattices conformales.

Tres niveles de analisis:
  1. Numeros de Betti globales (beta0, beta1) vs valores esperados
  2. Mapa de completitud celular  — descriptor local espacial
  3. Homologia persistente (gudhi) — codigos de barras por caso

Casos comparados:
  Ref  — lattice periodica en Omega_0 (referencia perfecta)
  I    — lattice cuadrada recortada al sector (defectos en borde)
  II   — lattice conformada sin compensacion (topologicamente perfecta)
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle
import networkx as nx
import gudhi

from geometry import (phi, K_field,
                      build_reference_lattice, case_I_clipped,
                      case_II_conformed,
                      R_in, R_out, THETA_MAX, H0, R0, L_XI, H_ETA,
                      N_XI, N_ETA, xi_arr, eta_arr)

PYTHON = "C:/Users/aegovalle/AppData/Local/anaconda3/python.exe"

# ─────────────────────────────────────────────────────────────────────────────
# 1. NUMEROS DE BETTI  y  valores esperados
# ─────────────────────────────────────────────────────────────────────────────

def betti_numbers(nodes, bars):
    """beta0, beta1 de la lattice como grafo."""
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    G.add_edges_from([tuple(b) for b in bars])
    b0 = nx.number_connected_components(G)
    b1 = G.number_of_edges() - G.number_of_nodes() + b0
    return b0, b1


def expected_betti(n_cells_total, b0=1):
    """
    Para una lattice X-braced perfecta de n_cells celdas completas:
      beta0 = 1  (todo conectado)
      beta1 = E - V + 1

    Para un grid de n_xi x n_eta celdas de cuadrado-con-diagonales:
      V = (n_xi+1)*(n_eta+1)
      E = horizontal: n_xi*(n_eta+1)
          vertical:   (n_xi+1)*n_eta
          diagonales: 2*n_xi*n_eta
      beta1 = E - V + 1
    """
    # Usando el grid de la lattice de referencia
    V  = N_XI * N_ETA
    Eh = (N_XI-1) * N_ETA          # horizontales
    Ev = N_XI     * (N_ETA-1)      # verticales
    Ed = 2*(N_XI-1)*(N_ETA-1)     # diagonales
    E  = Eh + Ev + Ed
    b1_expected = E - V + b0
    return b0, b1_expected


# ─────────────────────────────────────────────────────────────────────────────
# 2. MAPA DE COMPLETITUD CELULAR
# ─────────────────────────────────────────────────────────────────────────────

def cell_completeness_reference(nodes_ref, bars_ref):
    """
    Para la lattice de referencia en Omega_0: todas las celdas completas.
    Devuelve mapa uniforme = 1.0.
    """
    xi_centers = 0.5*(xi_arr[:-1] + xi_arr[1:])
    eta_centers = 0.5*(eta_arr[:-1] + eta_arr[1:])
    cells = []
    for xi_c in xi_centers:
        for eta_c in eta_centers:
            cells.append((xi_c, eta_c, 1.0, 6))
    return cells


def cell_completeness_case_I(nodes_I, bars_I):
    """
    Para la lattice recortada (Caso I en coordenadas cartesianas):
    calcula cuantas de las 6 barras esperadas estan presentes en cada celda.
    Devuelve lista de (x_c, y_c, completitud[0-1], n_barras).
    """
    # Posicion de nodos → indice en la lattice Case I
    pos_to_idx = {(round(x,6), round(y,6)): i
                  for i, (x, y) in enumerate(nodes_I)}
    bar_set = set((min(a,b), max(a,b)) for a,b in bars_I)

    x_arr_c = np.arange(0.0, R_out + H0, H0)
    y_arr_c = np.arange(0.0, R_out + H0, H0)

    cells = []
    for ix in range(len(x_arr_c)-1):
        for iy in range(len(y_arr_c)-1):
            x_c = 0.5*(x_arr_c[ix]+x_arr_c[ix+1])
            y_c = 0.5*(y_arr_c[iy]+y_arr_c[iy+1])
            r_c = np.hypot(x_c, y_c)
            t_c = np.arctan2(y_c, x_c)
            # Celdas que intersectan el sector (centro dentro + margen)
            if r_c < R_in - H0 or r_c > R_out + H0: continue
            if t_c < -0.1 or t_c > THETA_MAX + 0.1:  continue

            # Cuatro esquinas en (x,y)
            cxy = [(x_arr_c[ix],   y_arr_c[iy]),
                   (x_arr_c[ix+1], y_arr_c[iy]),
                   (x_arr_c[ix],   y_arr_c[iy+1]),
                   (x_arr_c[ix+1], y_arr_c[iy+1])]
            n00,n10,n01,n11 = [pos_to_idx.get((round(x,6),round(y,6)))
                               for x,y in cxy]

            pairs = [(n00,n10),(n01,n11),(n00,n01),(n10,n11),
                     (n00,n11),(n10,n01)]
            n_pres = sum(1 for a,b in pairs
                         if a is not None and b is not None
                         and (min(a,b),max(a,b)) in bar_set)

            # Solo incluir si hay al menos 1 barra presente
            if n_pres > 0:
                cells.append((x_c, y_c, n_pres/6, n_pres))
    return cells


def cell_completeness_conformed(nodes_ref, bars_ref):
    """
    Para la lattice conformada: todas las celdas estan completas.
    Las posiciones de las celdas se obtienen mapeando los centros de Omega_0.
    """
    xi_centers = 0.5*(xi_arr[:-1] + xi_arr[1:])
    eta_centers = 0.5*(eta_arr[:-1] + eta_arr[1:])
    cells = []
    for xi_c in xi_centers:
        for eta_c in eta_centers:
            x_c, y_c = phi(xi_c, eta_c)
            cells.append((x_c, y_c, 1.0, 6))
    return cells


# ─────────────────────────────────────────────────────────────────────────────
# 3. HOMOLOGIA PERSISTENTE (gudhi)
# ─────────────────────────────────────────────────────────────────────────────

def persistence_from_lattice(nodes, bars, max_filt=None):
    """
    Filtracion por longitud de arista:
      - Nodos (0-simplices): filtration = 0
      - Aristas (1-simplices): filtration = longitud de la barra
    Computa H0 y H1.
    Devuelve lista de (dimension, (nacimiento, muerte)).
    """
    st = gudhi.SimplexTree()
    for i in range(len(nodes)):
        st.insert([i], filtration=0.0)
    for a, b in bars:
        L = np.linalg.norm(nodes[a] - nodes[b])
        st.insert([int(a), int(b)], filtration=float(L))

    st.compute_persistence(homology_coeff_field=2, min_persistence=0)
    return st.persistence()


def barcode_data(persistence, dim):
    """Extrae pares (nacimiento, muerte) de una dimension dada. inf → max_death."""
    pairs = [(b, d) for (dd, (b, d)) in persistence if dd == dim]
    max_d = max((d for _, d in pairs if d != float('inf')), default=H0*20)
    # reemplazar inf por max_d * 1.1
    pairs = [(b, d if d != float('inf') else max_d*1.05) for b,d in pairs]
    return sorted(pairs, key=lambda p: p[1]-p[0], reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURAS
# ─────────────────────────────────────────────────────────────────────────────

DARK_BG  = '#0d1117'
PANEL_BG = '#161b22'
GREEN    = '#2ea043'
ORANGE   = '#f0883e'
RED      = '#f85149'
BLUE     = '#58a6ff'
PURPLE   = '#bc8cff'
WHITE    = '#e6edf3'
GRAY     = '#8b949e'


def fig_completeness_maps(cells_ref, cells_I, cells_II, b_ref, b_I, b_II,
                           b_ref_exp):
    """
    Figura principal: 3 paneles con mapa de completitud + tabla de Betti.
    """
    fig = plt.figure(figsize=(17, 6.5))
    fig.patch.set_facecolor(DARK_BG)

    cmap_comp = plt.colormaps['RdYlGn']   # rojo=0 incompleta, verde=1 completa

    # Titulo
    fig.text(0.5, 0.97,
             'Descriptores topologicos de lattices conformales\n'
             'Mapa de completitud celular: cada celda coloreada por '
             'fraccion de barras presentes (verde=6/6, rojo=1/6)',
             ha='center', va='top', color=WHITE, fontsize=11, fontweight='bold')

    axes_pos = [[0.03, 0.10, 0.28, 0.80],
                [0.35, 0.10, 0.28, 0.80],
                [0.67, 0.10, 0.28, 0.80]]
    titles   = ['Ref: lattice periodica\nen Omega_0 (referencia)',
                'Caso I: lattice recortada\n(defectos en borde curvo)',
                'Caso II: lattice conformada\n(topologicamente perfecta)']
    all_cells = [cells_ref, cells_I, cells_II]
    bettis    = [b_ref, b_I, b_II]

    # Radio de celda para patches
    r_patch = H0 * 0.48

    for pos, cells, title, (b0,b1), b_exp in zip(
            axes_pos, all_cells, titles, bettis,
            [b_ref_exp, None, b_ref_exp]):

        ax = fig.add_axes(pos)
        ax.set_facecolor(PANEL_BG)

        xs = [c[0] for c in cells]
        ys = [c[1] for c in cells]
        cs = [c[2] for c in cells]   # completitud [0,1]

        sc = ax.scatter(xs, ys, c=cs, cmap=cmap_comp,
                        vmin=0.0, vmax=1.0,
                        s=max(4, (200//max(len(cells)//100,1))),
                        alpha=0.85, marker='s', zorder=3)

        # Contorno del sector para Caso I y II
        if title.startswith('Caso'):
            theta_c = np.linspace(0, THETA_MAX, 200)
            for r_c, clr in [(R_in, BLUE), (R_out, RED)]:
                ax.plot(r_c*np.cos(theta_c), r_c*np.sin(theta_c),
                        color=clr, lw=1.2, ls='--', alpha=0.7, zorder=2)
            ax.plot([R_in,R_out],[0,0], color=GRAY, lw=0.8, ls='--')
            ax.plot([R_in*np.cos(THETA_MAX), R_out*np.cos(THETA_MAX)],
                    [R_in*np.sin(THETA_MAX), R_out*np.sin(THETA_MAX)],
                    color=GRAY, lw=0.8, ls='--')

        # Betti info
        b1_exp = b_ref_exp[1] if b_exp else '?'
        deficit = (b1_exp - b1) if b_exp and isinstance(b1_exp, int) else 0
        n_incomplete = sum(1 for c in cells if c[2] < 1.0)
        n_complete   = sum(1 for c in cells if c[2] == 1.0)

        info = (f'beta0 = {b0}  (esperado: 1)\n'
                f'beta1 = {b1}  (esperado: {b1_exp})\n'
                f'deficit beta1 = {deficit}\n'
                f'Celdas completas:   {n_complete}\n'
                f'Celdas incompletas: {n_incomplete}')
        ax.text(0.02, 0.02, info, transform=ax.transAxes,
                color=WHITE, fontsize=7.5, va='bottom',
                bbox=dict(facecolor='#21262d', alpha=0.85,
                          edgecolor='#30363d', boxstyle='round,pad=0.4'))

        ax.set_title(title, color=WHITE, fontsize=9.5, pad=5)
        ax.tick_params(colors=GRAY, labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.set_aspect('equal')

    # Colorbar compartida
    cax = fig.add_axes([0.97, 0.15, 0.012, 0.65])
    sm  = plt.cm.ScalarMappable(cmap=cmap_comp,
                                 norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax)
    cb.set_label('Completitud de celda  (barras presentes / 6)',
                 color=WHITE, fontsize=8)
    cb.ax.tick_params(colors=WHITE, labelsize=7)
    cb.set_ticks([0, 1/6, 2/6, 3/6, 4/6, 5/6, 1])
    cb.set_ticklabels(['0/6','1/6','2/6','3/6','4/6','5/6','6/6'])
    cb.outline.set_edgecolor('#30363d')

    fig.savefig('topo_fig1_completeness.pdf', bbox_inches='tight',
                facecolor=DARK_BG)
    fig.savefig('topo_fig1_completeness.png', dpi=180, bbox_inches='tight',
                facecolor=DARK_BG)
    plt.close()
    print('  Guardado: topo_fig1_completeness.pdf/.png')


def fig_betti_bars(labels, b0s, b1s, b1_expected):
    """Grafico de barras de beta0 y beta1 con valor esperado marcado."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    colors = [GREEN, RED, BLUE]
    x = np.arange(len(labels))

    for ax, vals, expected, ylabel, title in [
        (axes[0], b0s, 1,           'beta_0', 'beta_0: componentes conexas\n(esperado = 1)'),
        (axes[1], b1s, b1_expected, 'beta_1', f'beta_1: ciclos independientes\n(esperado = {b1_expected})')]:

        ax.set_facecolor(PANEL_BG)
        bars = ax.bar(x, vals, color=colors, width=0.5, zorder=3)
        ax.axhline(expected, color=ORANGE, lw=2, ls='--',
                   label=f'Esperado = {expected}', zorder=4)
        ax.set_xticks(x); ax.set_xticklabels(labels, color=WHITE, fontsize=9)
        ax.set_ylabel(ylabel, color=WHITE, fontsize=10)
        ax.set_title(title, color=WHITE, fontsize=9, pad=5)
        ax.tick_params(colors=GRAY, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
        ax.legend(fontsize=8, facecolor=PANEL_BG, labelcolor=WHITE)
        ax.grid(axis='y', alpha=0.2, color=GRAY)

        # Etiquetas en barras
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    str(val), ha='center', color=WHITE, fontsize=9,
                    fontweight='bold')

    fig.suptitle('Numeros de Betti como descriptores topologicos globales',
                 color=WHITE, fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig('topo_fig2_betti.pdf', bbox_inches='tight', facecolor=DARK_BG)
    fig.savefig('topo_fig2_betti.png', dpi=180, bbox_inches='tight',
                facecolor=DARK_BG)
    plt.close()
    print('  Guardado: topo_fig2_betti.pdf/.png')


def fig_persistence_barcodes(pers_ref, pers_I, pers_II, nodes_ref,
                              nodes_I, nodes_II):
    """
    Codigos de barras de homologia persistente para los 3 casos.
    Fila superior: H0 (conectividad).  Fila inferior: H1 (ciclos/celdas).
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.patch.set_facecolor(DARK_BG)

    cases    = [('Ref (periodica)', pers_ref, len(nodes_ref)),
                ('Caso I (recortada)', pers_I, len(nodes_I)),
                ('Caso II (conformada)', pers_II, len(nodes_II))]
    dim_info = [(0, 'H_0: conectividad\n(barras = componentes conexas)',
                 BLUE),
                (1, 'H_1: ciclos/celdas\n(barras = ciclos independientes)',
                 PURPLE)]

    for col, (label, pers, n_nodes) in enumerate(cases):
        for row, (dim, dim_title, color) in enumerate(dim_info):
            ax = axes[row, col]
            ax.set_facecolor(PANEL_BG)

            pairs = barcode_data(pers, dim)
            # Mostrar solo los primeros 40 para legibilidad
            pairs = pairs[:40]

            for i, (b, d) in enumerate(pairs):
                ax.plot([b, d], [i, i], color=color,
                        lw=1.5 if dim==1 else 1.0, alpha=0.8)

            ax.set_xlabel('Longitud de filtracion (mm)',
                          color=GRAY, fontsize=7)
            ax.set_yticks([])
            ax.tick_params(colors=GRAY, labelsize=7)
            for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
            ax.grid(axis='x', alpha=0.15, color=GRAY)

            if row == 0:
                ax.set_title(label, color=WHITE, fontsize=9.5,
                             fontweight='bold', pad=4)
            if col == 0:
                ax.set_ylabel(dim_title, color=WHITE, fontsize=8,
                              labelpad=4)

            n = len(pairs)
            ax.text(0.98, 0.02, f'{n} barras',
                    transform=ax.transAxes, ha='right', va='bottom',
                    color=color, fontsize=8)

    fig.suptitle('Codigos de barras de homologia persistente\n'
                 '(filtracion por longitud de arista — '
                 'barras largas = rasgos topologicos robustos)',
                 color=WHITE, fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig('topo_fig3_barcodes.pdf', bbox_inches='tight',
                facecolor=DARK_BG)
    fig.savefig('topo_fig3_barcodes.png', dpi=180, bbox_inches='tight',
                facecolor=DARK_BG)
    plt.close()
    print('  Guardado: topo_fig3_barcodes.pdf/.png')


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    print('='*60)
    print('DESCRIPTORES TOPOLOGICOS DE LATTICES CONFORMALES')
    print('='*60)

    # ── Construir lattices ──────────────────────────────────────────────────
    nodes_ref, bars_ref, bar_xi_ref = build_reference_lattice()
    nodes_I,   bars_I,   _         = case_I_clipped()
    nodes_II,  bars_II,  _         = case_II_conformed(nodes_ref, bars_ref)

    print(f'\nRef:    {len(nodes_ref):4d} nodos, {len(bars_ref):4d} barras')
    print(f'Caso I: {len(nodes_I):4d} nodos, {len(bars_I):4d} barras')
    print(f'Caso II:{len(nodes_II):4d} nodos, {len(bars_II):4d} barras')

    # ── 1. Numeros de Betti ─────────────────────────────────────────────────
    print('\n--- Numeros de Betti ---')
    b0_ref, b1_ref = betti_numbers(nodes_ref, bars_ref)
    b0_I,   b1_I   = betti_numbers(nodes_I,   bars_I)
    b0_II,  b1_II  = betti_numbers(nodes_II,  bars_II)
    _, b1_exp      = expected_betti(None)

    print(f'  Esperado: beta0=1, beta1={b1_exp}')
    print(f'  Ref:    beta0={b0_ref}, beta1={b1_ref}  '
          f'(deficit={b1_exp-b1_ref})')
    print(f'  Caso I: beta0={b0_I},   beta1={b1_I}    '
          f'(deficit={b1_exp-b1_I})')
    print(f'  Caso II:beta0={b0_II},  beta1={b1_II}   '
          f'(deficit={b1_exp-b1_II})')

    # ── 2. Mapas de completitud ─────────────────────────────────────────────
    print('\n--- Mapas de completitud celular ---')
    cells_ref = cell_completeness_reference(nodes_ref, bars_ref)
    cells_I   = cell_completeness_case_I(nodes_I, bars_I)
    cells_II  = cell_completeness_conformed(nodes_II, bars_II)

    for label, cells in [('Ref   ', cells_ref),
                          ('Caso I', cells_I),
                          ('Caso II',cells_II)]:
        nc = sum(1 for c in cells if c[2] == 1.0)
        ni = sum(1 for c in cells if c[2] < 1.0)
        print(f'  {label}: {nc} completas, {ni} incompletas '
              f'({ni/(nc+ni)*100:.1f}% defectuosas)')

    # ── 3. Homologia persistente ────────────────────────────────────────────
    print('\n--- Homologia persistente (gudhi) ---')
    print('  Computando Ref...')
    pers_ref = persistence_from_lattice(nodes_ref, bars_ref)
    print('  Computando Caso I...')
    pers_I   = persistence_from_lattice(nodes_I,   bars_I)
    print('  Computando Caso II...')
    pers_II  = persistence_from_lattice(nodes_II,  bars_II)

    for label, pers in [('Ref   ',  pers_ref),
                         ('Caso I',  pers_I),
                         ('Caso II', pers_II)]:
        h0 = sum(1 for d,_ in pers if d==0)
        h1 = sum(1 for d,_ in pers if d==1)
        print(f'  {label}: H0={h0} barras, H1={h1} barras')

    # ── Figuras ─────────────────────────────────────────────────────────────
    print('\n--- Generando figuras ---')

    fig_completeness_maps(
        cells_ref, cells_I, cells_II,
        (b0_ref, b1_ref), (b0_I, b1_I), (b0_II, b1_II),
        (1, b1_exp))

    fig_betti_bars(
        ['Ref\n(periodica)', 'Caso I\n(recortada)', 'Caso II\n(conformada)'],
        [b0_ref, b0_I, b0_II],
        [b1_ref, b1_I, b1_II],
        b1_exp)

    fig_persistence_barcodes(
        pers_ref, pers_I, pers_II,
        nodes_ref, nodes_I, nodes_II)

    print('\n--- RESUMEN ---')
    print(f'  deficit beta1 Caso I  = {b1_exp - b1_I}  '
          f'(ciclos faltantes por celdas incompletas en borde)')
    print(f'  deficit beta1 Caso II = {b1_exp - b1_II}  '
          f'(0 = lattice conformada topologicamente perfecta)')
    print('\nFiguras guardadas:')
    print('  topo_fig1_completeness.pdf/.png')
    print('  topo_fig2_betti.pdf/.png')
    print('  topo_fig3_barcodes.pdf/.png')
