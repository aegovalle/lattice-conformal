"""
geometry.py
===========
Mapeo polar (rectangulo → sector anular), campo K, y generación de los tres
casos de lattice (recortada, conformada, compensada).

Celda madre: cuadrado con diagonales (4 aristas + 2 diagonales = 6 barras/celda)
Tipo: stretching-dominated, 2D.
"""

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PARÁMETROS GLOBALES
# ─────────────────────────────────────────────────────────────────────────────
R_in      = 40.0        # mm – radio interior
R_out     = 120.0       # mm – radio exterior  → K_max = R_out/R_in = 3.0
THETA_MAX = np.pi / 2   # rad – ángulo del sector (90°)
H0        = 5.0         # mm – tamaño de celda de referencia
R0        = 0.30        # mm – radio de barra de referencia

# Dominio de referencia Ω₀  (elección que da K=1 en borde interior)
#   λ₁ = (R_out-R_in)/L_xi = 1   → L_xi = R_out - R_in
#   K  = r(ξ)/R_in                → K=1 en ξ=0, K=2 en ξ=L_xi
L_XI  = R_out - R_in            # = 40 mm  (dirección radial)
H_ETA = R_in * THETA_MAX        # = 20π ≈ 62.83 mm (dirección tangencial)

N_XI  = round(L_XI  / H0) + 1  # 9 nodos radiales
N_ETA = round(H_ETA / H0) + 1  # 14 nodos tangenciales

xi_arr  = np.linspace(0, L_XI,  N_XI)
eta_arr = np.linspace(0, H_ETA, N_ETA)


# ─────────────────────────────────────────────────────────────────────────────
# MAPEO Φ Y CAMPO K
# ─────────────────────────────────────────────────────────────────────────────

def phi(xi, eta):
    """Mapeo polar Φ(ξ,η) → (x,y)."""
    r     = R_in + xi
    theta = eta * (THETA_MAX / H_ETA)
    return r * np.cos(theta), r * np.sin(theta)


def K_field(xi):
    """
    Dilatación cuasi-conforme K(ξ).

    Valores singulares del gradiente F:
      λ₁ = (R_out - R_in) / L_xi = 1     (estiramiento radial, constante)
      λ₂ = r(ξ) · θ_max / H_eta = r/R_in  (estiramiento tangencial)
    K = λ₂ / λ₁ = (R_in + ξ) / R_in
    """
    return (R_in + xi) / R_in


def r_compensated_tangential(xi):
    """
    Ley simple: r'(ξ) = r0 · √K(ξ)
    Preserva rigidez tangencial (dirección η) de la celda deformada.
    Sobrecompensa para la dirección radial.
    """
    return R0 * np.sqrt(K_field(xi))


def r_compensated_radial(xi):
    """
    Ley de homogenización: preserva la rigidez RADIAL (dirección ξ).

    Para una celda rectangular a×b (a=h0 radial, b=h0·K tangencial)
    con barras horizontales + verticales + 2 diagonales, la rigidez radial es:
        k_r(r,K) ∝ r² · [1/h0 + h0²/(h0²+b²)^{3/2}]
               = r²/h0 · [1 + 1/(1+K²)^{3/2}]

    Igualando con la celda madre (K=1):
        r_comp = r0 · √{ [1 + 1/2^{3/2}] / [1 + 1/(1+K²)^{3/2}] }
    """
    K  = K_field(xi)
    num = 1.0 + 1.0 / (2.0 ** 1.5)           # referencia K=1 → ≈ 1.354
    den = 1.0 + 1.0 / (1.0 + K**2) ** 1.5
    return R0 * np.sqrt(num / den)


# Alias por defecto para compatibilidad
r_compensated = r_compensated_tangential


# ─────────────────────────────────────────────────────────────────────────────
# LATTICE DE REFERENCIA EN Ω₀
# ─────────────────────────────────────────────────────────────────────────────

def build_reference_lattice():
    """
    Crea la lattice de referencia en Ω₀ (cuadrado con diagonales).
    Las aristas compartidas entre celdas adyacentes se añaden UNA sola vez
    usando orden canónico (min, max) para la deduplicación.

    Returns
    -------
    nodes_ref : (N_nodes, 2)  – coordenadas (ξ, η)
    bars      : (N_bars, 2)   – pares de índices de nodo (sin duplicados)
    bar_xi    : (N_bars,)     – ξ del punto medio de la barra
    """
    Xi, Eta = np.meshgrid(xi_arr, eta_arr, indexing='ij')
    nodes_ref = np.column_stack([Xi.ravel(), Eta.ravel()])

    def nid(i, j):
        return i * N_ETA + j

    seen = set()
    bars, bar_xi = [], []
    for i in range(N_XI - 1):
        for j in range(N_ETA - 1):
            n00, n10 = nid(i, j),   nid(i+1, j)
            n01, n11 = nid(i, j+1), nid(i+1, j+1)
            for a, b in [(n00,n10),(n01,n11),(n00,n01),
                         (n10,n11),(n00,n11),(n10,n01)]:
                edge = (min(a, b), max(a, b))
                if edge not in seen:
                    seen.add(edge)
                    bars.append(edge)
                    # ξ del punto medio usando posición de nodos
                    xi_mid = 0.5 * (nodes_ref[a, 0] + nodes_ref[b, 0])
                    bar_xi.append(xi_mid)

    return nodes_ref, np.array(bars, dtype=int), np.array(bar_xi)


# ─────────────────────────────────────────────────────────────────────────────
# CASO I – Lattice cuadrada recortada al sector
# ─────────────────────────────────────────────────────────────────────────────

def case_I_clipped():
    """
    Lattice cuadrada uniforme en (x,y), recortada al sector anular.
    Muestra celdas incompletas en los bordes curvos.
    Las aristas compartidas se añaden una sola vez (deduplicadas).
    """
    x_arr = np.arange(0.0, R_out + H0, H0)
    y_arr = np.arange(0.0, R_out + H0, H0)

    kept, node_map = [], {}
    for ix, x in enumerate(x_arr):
        for iy, y in enumerate(y_arr):
            r = np.hypot(x, y)
            t = np.arctan2(y, x)
            if R_in - 1e-9 <= r <= R_out + 1e-9 and -1e-9 <= t <= THETA_MAX + 1e-9:
                node_map[(ix, iy)] = len(kept)
                kept.append([x, y])

    nodes = np.array(kept) if kept else np.zeros((0, 2))

    seen = set()
    bars = []
    for ix in range(len(x_arr) - 1):
        for iy in range(len(y_arr) - 1):
            corners = [(ix,iy),(ix+1,iy),(ix,iy+1),(ix+1,iy+1)]
            pairs = [(corners[0],corners[1]),(corners[2],corners[3]),
                     (corners[0],corners[2]),(corners[1],corners[3]),
                     (corners[0],corners[3]),(corners[1],corners[2])]
            for a, b in pairs:
                if a in node_map and b in node_map:
                    ia, ib = node_map[a], node_map[b]
                    edge = (min(ia, ib), max(ia, ib))
                    if edge not in seen:
                        seen.add(edge)
                        bars.append(edge)

    bars = np.array(bars, dtype=int) if bars else np.zeros((0,2), dtype=int)
    radii = np.full(len(bars), R0)
    return nodes, bars, radii


# ─────────────────────────────────────────────────────────────────────────────
# CASO II – Lattice conformada, sin compensación
# ─────────────────────────────────────────────────────────────────────────────

def case_II_conformed(nodes_ref, bars):
    """Aplica Phi a los nodos de referencia, radio de barra uniforme r0."""
    x, y = phi(nodes_ref[:, 0], nodes_ref[:, 1])
    nodes = np.column_stack([x, y])
    radii = np.full(len(bars), R0)
    return nodes, bars.copy(), radii


# ─────────────────────────────────────────────────────────────────────────────
# CASO III – Conformada + compensación tangencial  (r' = r0*sqrt(K))
# CASO IV  – Conformada + compensación radial      (ley de homogenización)
# ─────────────────────────────────────────────────────────────────────────────

def case_III_compensated(nodes_ref, bars, bar_xi):
    """Aplica Phi y ley TANGENCIAL: r'=r0*sqrt(K). Preserva rigidez tangencial."""
    x, y = phi(nodes_ref[:, 0], nodes_ref[:, 1])
    nodes = np.column_stack([x, y])
    radii = r_compensated_tangential(bar_xi)
    return nodes, bars.copy(), radii


def case_IV_compensated_radial(nodes_ref, bars, bar_xi):
    """Aplica Phi y ley RADIAL (homogenizacion de celda). Preserva rigidez radial."""
    x, y = phi(nodes_ref[:, 0], nodes_ref[:, 1])
    nodes = np.column_stack([x, y])
    radii = r_compensated_radial(bar_xi)
    return nodes, bars.copy(), radii
