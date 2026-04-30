"""
run_example.py  (v2)
====================
Cuatro casos + metrica de rigidez efectiva radial.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
import networkx as nx

from geometry import (phi, K_field,
                      r_compensated_tangential, r_compensated_radial,
                      build_reference_lattice,
                      case_I_clipped, case_II_conformed,
                      case_III_compensated, case_IV_compensated_radial,
                      xi_arr, eta_arr,
                      R_in, R_out, THETA_MAX, L_XI, H_ETA, R0, H0)
from fem2d_bars import solve, bar_stresses

E_MAT = 210_000.0   # MPa


# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES FEM
# ─────────────────────────────────────────────────────────────────────────────

def fem_radial_compression(nodes, bars, radii, delta=0.5, tol=1.8):
    """
    Compresion radial: nodos interiores fijos, exteriores con desplazamiento
    radial delta hacia adentro.
    Devuelve (u, sigma, K_eff) donde K_eff es la rigidez radial efectiva
    K_eff = F_reaccion / delta  [N/mm].
    """
    if len(nodes) == 0 or len(bars) == 0:
        return None, None, None

    r_n  = np.hypot(nodes[:, 0], nodes[:, 1])
    th_n = np.arctan2(nodes[:, 1], nodes[:, 0])

    inner = np.where(r_n < R_in + tol)[0]
    outer = np.where(r_n > R_out - tol)[0]

    if len(inner) == 0 or len(outer) == 0:
        return None, None, None

    fixed_dofs = [dof for n in inner for dof in (2*n, 2*n+1)]

    prescribed_dofs, prescribed_vals = [], []
    for n in outer:
        th = th_n[n]
        prescribed_dofs += [2*n, 2*n+1]
        prescribed_vals += [-delta*np.cos(th), -delta*np.sin(th)]

    u, f = solve(nodes, bars, radii, E_MAT,
                 fixed_dofs, prescribed_dofs, prescribed_vals)
    sigma = bar_stresses(nodes, bars, radii, u, E_MAT)

    # Fuerza de reaccion radial total en borde interior
    F_react = sum(
        f[2*n]*np.cos(th_n[n]) + f[2*n+1]*np.sin(th_n[n])
        for n in inner
    )
    K_eff = abs(F_react) / delta
    return u, sigma, K_eff


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORIA TOPOLOGICA
# ─────────────────────────────────────────────────────────────────────────────

def topological_audit(nodes, bars, label):
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    G.add_edges_from([tuple(b) for b in bars])
    b0 = nx.number_connected_components(G)
    b1 = G.number_of_edges() - G.number_of_nodes() + b0
    print(f"  {label:40s}  |V|={G.number_of_nodes():4d}  "
          f"|E|={G.number_of_edges():4d}  b0={b0}  b1={b1}")
    return b0, b1


# ─────────────────────────────────────────────────────────────────────────────
# FIGURAS
# ─────────────────────────────────────────────────────────────────────────────

def draw_lattice(ax, nodes, bars, values=None, cmap='RdBu_r',
                 vmin=None, vmax=None, lw=0.6, title='', cb_label=''):
    if len(nodes) == 0 or len(bars) == 0:
        ax.set_title(title + '\n(sin datos)'); return
    segs = [[nodes[a], nodes[b]] for a, b in bars]
    if values is not None:
        v1 = vmin if vmin is not None else np.percentile(values, 2)
        v2 = vmax if vmax is not None else np.percentile(values, 98)
        norm   = plt.Normalize(v1, v2)
        colors = plt.colormaps[cmap](norm(values))
        lc = LineCollection(segs, colors=colors, linewidths=lw)
        sm = cm.ScalarMappable(norm=norm, cmap=plt.colormaps[cmap])
        sm.set_array([])
        plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.03, label=cb_label)
    else:
        lc = LineCollection(segs, colors='steelblue', linewidths=lw)
    ax.add_collection(lc)
    theta = np.linspace(0, THETA_MAX, 300)
    for r in (R_in, R_out):
        ax.plot(r*np.cos(theta), r*np.sin(theta), 'k--', lw=0.6)
    ax.plot([R_in, R_out], [0, 0], 'k--', lw=0.6)
    ax.plot([0, 0], [R_in, R_out], 'k--', lw=0.6)
    ax.set_xlim(-8, R_out+8); ax.set_ylim(-8, R_out+8)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=9, pad=4)



def fig_before_after(nodes_ref, bars_ref, bar_xi_ref):
    """
    Figura principal de presentacion:
    Panel 1 — Lattice en dominio de referencia Omega_0 (plano, antes del mapeo)
    Panel 2 — Flecha + ecuacion del mapeo
    Panel 3 — Lattice conformada en Omega (sector anular, despues del mapeo)
    El color de cada barra indica K(xi): azul=K~1 (sin distorsion), rojo=K~3.
    """
    # Nodos mapeados al dominio fisico
    x_phys, y_phys = phi(nodes_ref[:, 0], nodes_ref[:, 1])
    nodes_phys = np.column_stack([x_phys, y_phys])

    # K para colorear barras (por barra, segun xi del punto medio)
    K_bars = K_field(bar_xi_ref)

    fig = plt.figure(figsize=(16, 6))
    fig.patch.set_facecolor('#1a1a2e')   # fondo oscuro para impacto visual

    # ── Colores ──────────────────────────────────────────────────────────────
    cmap_k  = plt.colormaps['coolwarm']
    norm_k  = plt.Normalize(vmin=1.0, vmax=3.0)

    # ── Panel 1: dominio de referencia ───────────────────────────────────────
    ax1 = fig.add_axes([0.03, 0.10, 0.38, 0.82])
    ax1.set_facecolor('#0d1117')

    segs_ref = [[nodes_ref[a], nodes_ref[b]] for a, b in bars_ref]
    colors_k = cmap_k(norm_k(K_bars))
    lc1 = LineCollection(segs_ref, colors=colors_k, linewidths=0.9, alpha=0.9)
    ax1.add_collection(lc1)

    # Nodos del borde interior y exterior (en coordenadas de referencia)
    #   xi=0 → borde interior,  xi=L_XI → borde exterior
    n_inner_ref = np.where(nodes_ref[:, 0] < 0.5)[0]
    n_outer_ref = np.where(nodes_ref[:, 0] > L_XI - 0.5)[0]
    ax1.scatter(nodes_ref[n_inner_ref, 0], nodes_ref[n_inner_ref, 1],
                c='#00d4ff', s=12, zorder=5, label='borde interior')
    ax1.scatter(nodes_ref[n_outer_ref, 0], nodes_ref[n_outer_ref, 1],
                c='#ff6b6b', s=12, zorder=5, label='borde exterior')

    # Recuadro del dominio
    xmin, xmax = -3, L_XI+3
    ymin, ymax = -3, H_ETA+3
    for spine in ['top','right','left','bottom']:
        ax1.spines[spine].set_color('#444466')
    ax1.set_facecolor('#0d1117')
    ax1.set_xlim(xmin, xmax); ax1.set_ylim(ymin, ymax)
    ax1.set_aspect('equal')
    ax1.set_xlabel('xi  (direccion radial)', color='white', fontsize=9)
    ax1.set_ylabel('eta  (direccion tangencial)', color='white', fontsize=9)
    ax1.tick_params(colors='white', labelsize=7)
    ax1.set_title('ANTES del mapeo\nDominio de referencia $\\Omega_0$\n'
                  f'Lattice regular  ({len(nodes_ref)} nodos, {len(bars_ref)} barras)',
                  color='white', fontsize=10, pad=6)
    ax1.text(L_XI*0.5, -8, f'$\\xi \\in [0, {L_XI:.0f}]$ mm',
             ha='center', color='#aaaacc', fontsize=8)
    ax1.legend(fontsize=7, loc='upper right',
               facecolor='#1a1a2e', labelcolor='white', framealpha=0.7)

    # ── Panel central: flecha + ecuacion ────────────────────────────────────
    ax_mid = fig.add_axes([0.41, 0.25, 0.12, 0.50])
    ax_mid.set_facecolor('#1a1a2e')
    ax_mid.axis('off')

    # Flecha
    ax_mid.annotate('', xy=(0.85, 0.50), xytext=(0.15, 0.50),
                    xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='#f0a500',
                                   lw=2.5, mutation_scale=20))
    # Ecuacion del mapeo
    ax_mid.text(0.50, 0.65, '$\\Phi(\\xi,\\eta)$',
                ha='center', va='bottom', color='#f0a500',
                fontsize=12, fontweight='bold',
                transform=ax_mid.transAxes)
    ax_mid.text(0.50, 0.35,
                '$x = r(\\xi)\\cos\\theta(\\eta)$\n'
                '$y = r(\\xi)\\sin\\theta(\\eta)$\n\n'
                '$r = R_{in}+\\xi$\n'
                '$\\theta = \\eta\\,\\theta_{max}/H$\n\n'
                '$K(\\xi)=r(\\xi)/R_{in}$\n'
                f'$K \\in [1,\\,{R_out/R_in:.0f}]$',
                ha='center', va='top', color='#ccccee',
                fontsize=7.5, transform=ax_mid.transAxes,
                linespacing=1.6)

    # Colorbar de K (en el panel central)
    sm = cm.ScalarMappable(norm=norm_k, cmap=cmap_k)
    sm.set_array([])
    cax = fig.add_axes([0.44, 0.08, 0.06, 0.06])
    cb  = plt.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_label('$K(\\xi)$', color='white', fontsize=8)
    cb.ax.tick_params(colors='white', labelsize=7)
    cb.outline.set_edgecolor('#444466')

    # ── Panel 2: dominio fisico ──────────────────────────────────────────────
    ax2 = fig.add_axes([0.54, 0.05, 0.44, 0.92])
    ax2.set_facecolor('#0d1117')

    segs_phys = [[nodes_phys[a], nodes_phys[b]] for a, b in bars_ref]
    lc2 = LineCollection(segs_phys, colors=colors_k, linewidths=0.9, alpha=0.9)
    ax2.add_collection(lc2)

    # Contorno del sector
    theta_c = np.linspace(0, THETA_MAX, 300)
    for r_c, color_c in [(R_in, '#00d4ff'), (R_out, '#ff6b6b')]:
        ax2.plot(r_c*np.cos(theta_c), r_c*np.sin(theta_c),
                 color=color_c, lw=1.5, ls='--', alpha=0.8)
    # Bordes radiales
    ax2.plot([R_in*np.cos(0),    R_out*np.cos(0)],
             [R_in*np.sin(0),    R_out*np.sin(0)],    color='#aaaacc', lw=1, ls='--')
    ax2.plot([R_in*np.cos(THETA_MAX), R_out*np.cos(THETA_MAX)],
             [R_in*np.sin(THETA_MAX), R_out*np.sin(THETA_MAX)], color='#aaaacc', lw=1, ls='--')

    # Nodos borde
    ax2.scatter(nodes_phys[n_inner_ref, 0], nodes_phys[n_inner_ref, 1],
                c='#00d4ff', s=12, zorder=5)
    ax2.scatter(nodes_phys[n_outer_ref, 0], nodes_phys[n_outer_ref, 1],
                c='#ff6b6b', s=12, zorder=5)

    ax2.set_xlim(-10, R_out+15); ax2.set_ylim(-10, R_out+15)
    ax2.set_aspect('equal')
    for spine in ['top','right','left','bottom']:
        ax2.spines[spine].set_color('#444466')
    ax2.tick_params(colors='white', labelsize=7)
    ax2.set_title('DESPUES del mapeo\nDominio fisico $\\Omega$ (sector anular)\n'
                  f'$R_{{in}}={R_in:.0f}$ mm,  $R_{{out}}={R_out:.0f}$ mm,  '
                  f'$\\theta_{{max}}=90°$',
                  color='white', fontsize=10, pad=6)

    # Anotaciones K en el dominio fisico
    ax2.text(R_in*0.6, 5,  '$K\\approx 1$\n(sin distorsion)',
             color='#6699ff', fontsize=8, ha='center', style='italic')
    ax2.text(R_out*0.72, R_out*0.72,  '$K=3$\n(max distorsion)',
             color='#ff6666', fontsize=8, ha='center', style='italic')

    fig.suptitle('Mapeo cuasi-conforme: lattice periodica → lattice conformal sobre superficie curva',
                 color='white', fontsize=12, fontweight='bold', y=0.99)

    fig.savefig('fig0_before_after.pdf', bbox_inches='tight',
                facecolor=fig.get_facecolor())
    fig.savefig('fig0_before_after.png', dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("  Guardado: fig0_before_after.pdf / .png")

def fig_K_and_laws():
    xi_f = np.linspace(0, L_XI, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Colormap K en Omega_0
    ax = axes[0]
    Xi, Eta = np.meshgrid(xi_arr, eta_arr, indexing='ij')
    im = ax.pcolormesh(Xi, Eta, K_field(Xi), cmap='plasma',
                       shading='auto', vmin=1, vmax=3)
    plt.colorbar(im, ax=ax, label='K(xi)')
    ax.set_xlabel('xi (mm)'); ax.set_ylabel('eta (mm)')
    ax.set_title('Campo K(xi) en Omega_0   [K_max=R_out/R_in=3]')
    ax.set_aspect('equal')

    # Leyes de compensacion
    ax = axes[1]
    ax.plot(xi_f, K_field(xi_f), 'k-',  lw=2,   label='K(xi)')
    ax.plot(xi_f, r_compensated_tangential(xi_f)/R0, 'r--', lw=2,
            label="r_tan/r0 = sqrt(K)  [preserva rigidez tangencial]")
    ax.plot(xi_f, r_compensated_radial(xi_f)/R0,    'b-',  lw=2,
            label="r_rad/r0  [preserva rigidez radial]")
    ax.axhline(1.0, color='gray', ls=':', lw=1)
    ax.set_xlabel('xi (mm)'); ax.set_ylabel('valor normalizado')
    ax.set_title('Dos leyes de compensacion')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig('fig1_K_laws.pdf', bbox_inches='tight')
    plt.close()

    print("Leyes en xi=L_XI (K=3):")
    print(f"  r_tan/r0 = {r_compensated_tangential(L_XI)/R0:.3f}")
    print(f"  r_rad/r0 = {r_compensated_radial(L_XI)/R0:.3f}")


def fig_geometries(cases):
    """4 paneles: I recortada, II conformada, III comp.tang, IV comp.radial"""
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    titles = ['Caso I\nRecortada\n(r=r0)',
              'Caso II\nConformada\n(r=r0 uniforme)',
              'Caso III\nComp. tangencial\nr=r0*sqrt(K)',
              'Caso IV\nComp. radial\nr=r0*f(K) [homog.]']
    for ax, (n, b, r), t in zip(axes, cases, titles):
        draw_lattice(ax, n, b, values=r, cmap='viridis',
                     lw=0.8, title=t, cb_label="r' (mm)")
    fig.suptitle('Geometrias (color = radio de barra r)', fontsize=11)
    fig.tight_layout()
    fig.savefig('fig2_geometries.pdf', bbox_inches='tight')
    plt.close()


def fig_stress(cases_stress, K_effs):
    """4 paneles de tension axial."""
    # escala comun
    all_s = [s for _,_,_,s in cases_stress if s is not None]
    v_abs = max(np.percentile(np.abs(s), 98) for s in all_s)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    titles = ['Caso I\nRecortada',
              'Caso II\nConformada sin comp.',
              'Caso III\nComp. tangencial',
              'Caso IV\nComp. radial']
    for ax, (n, b, r, s), t, K in zip(axes, cases_stress, titles, K_effs):
        if s is not None:
            draw_lattice(ax, n, b, values=s, cmap='RdBu_r',
                         vmin=-v_abs, vmax=v_abs, lw=0.7,
                         title=f"{t}\nK_eff={K:.0f} N/mm",
                         cb_label='sigma (MPa)')
        else:
            ax.set_title(t + '\n(sin datos)'); ax.axis('off')
    fig.suptitle('Tension axial sigma bajo compresion radial (delta=0.5 mm)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig('fig3_stress.pdf', bbox_inches='tight')
    plt.close()


def fig_metrics(labels, K_effs, cvs, bar_counts):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ['#e74c3c','#f39c12','#2980b9','#27ae60']
    x = np.arange(len(labels))

    ax = axes[0]
    ax.bar(x, K_effs, color=colors, width=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('K_eff (N/mm)')
    ax.set_title('Rigidez efectiva radial\n(mayor = mejor estructura rigida)')
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1]
    ax.bar(x, cvs, color=colors, width=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('CV de |sigma| (%)')
    ax.set_title('Coef. de variacion de tension\n(menor = mas uniforme)')
    ax.grid(axis='y', alpha=0.3)

    ax = axes[2]
    ax.bar(x, bar_counts, color=colors, width=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('Numero de barras')
    ax.set_title('Barras unicas (sin duplicados)')
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig('fig4_metrics.pdf', bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    print(f"Parametros: R_in={R_in}, R_out={R_out}, K_max={R_out/R_in:.1f}, "
          f"theta_max={np.degrees(THETA_MAX):.0f} deg, h0={H0}, r0={R0}")

    # Lattice de referencia (con barras deduplicadas)
    nodes_ref, bars_ref, bar_xi_ref = build_reference_lattice()
    print(f"\nReferencia: {len(nodes_ref)} nodos, {len(bars_ref)} barras unicas")

    # Cuatro casos
    n1, b1, r1 = case_I_clipped()
    n2, b2, r2 = case_II_conformed(nodes_ref, bars_ref)
    n3, b3, r3 = case_III_compensated(nodes_ref, bars_ref, bar_xi_ref)
    n4, b4, r4 = case_IV_compensated_radial(nodes_ref, bars_ref, bar_xi_ref)

    # Figuras de campo K y leyes
    print("\n--- Figura antes/despues del mapeo ---")
    fig_before_after(nodes_ref, bars_ref, bar_xi_ref)
    print("\n--- Campo K y leyes de compensacion ---")
    fig_K_and_laws()
    fig_geometries([(n1,b1,r1),(n2,b2,r2),(n3,b3,r3),(n4,b4,r4)])

    # Auditoria topologica
    print("\n--- Auditoria topologica (aristas deduplicadas) ---")
    for n, b, lab in [(n1,b1,"I  recortada"),
                      (n2,b2,"II conformada"),
                      (n3,b3,"III comp.tang"),
                      (n4,b4,"IV comp.radial")]:
        topological_audit(n, b, lab)

    # FEM
    print("\n--- FEM: compresion radial delta=0.5 mm ---")
    results = []
    for n, b, r, lab in [(n1,b1,r1,"Caso I  "),
                          (n2,b2,r2,"Caso II "),
                          (n3,b3,r3,"Caso III"),
                          (n4,b4,r4,"Caso IV ")]:
        u, s, Ke = fem_radial_compression(n, b, r)
        if s is not None:
            cv = np.std(s) / (np.mean(np.abs(s)) + 1e-9) * 100
            print(f"  {lab}  K_eff={Ke:8.1f} N/mm  "
                  f"s_max={np.max(np.abs(s)):7.1f} MPa  "
                  f"CV={cv:5.1f}%  nbarras={len(b)}")
            results.append((n, b, r, s, Ke, cv, len(b)))
        else:
            print(f"  {lab}  FEM omitido.")
            results.append((n, b, r, None, 0, 0, len(b)))

    # Figuras de resultados
    cases_stress = [(r[0],r[1],r[2],r[3]) for r in results]
    K_effs  = [r[4] for r in results]
    cvs     = [r[5] for r in results]
    bcounts = [r[6] for r in results]

    fig_stress(cases_stress, K_effs)
    labels = ['I\nRecortada','II\nConformada','III\nComp.tan','IV\nComp.rad']
    fig_metrics(labels, K_effs, cvs, bcounts)

    print("\n--- RESUMEN ---")
    print(f"{'Caso':<14} {'K_eff (N/mm)':>14} {'CV (%)':>8} {'nbarras':>8}")
    print("-"*46)
    for lab, (_, _, _, _, Ke, cv, nb) in zip(labels, results):
        print(f"  {lab.replace(chr(10),' '):<12}  {Ke:14.1f}  {cv:8.1f}  {nb:8d}")
