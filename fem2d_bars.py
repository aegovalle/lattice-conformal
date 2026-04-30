"""
fem2d_bars.py
=============
Solver FEM 2D para estructuras de barras (truss).
Cada barra: 4 DOF, sección circular de radio r.
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


def bar_stiffness(xa, ya, xb, yb, E, r):
    """
    Matriz de rigidez local de una barra (4×4).
    A = π·r²,  L = longitud de la barra.
    """
    dx, dy = xb - xa, yb - ya
    L  = np.hypot(dx, dy)
    A  = np.pi * r**2
    k  = E * A / L
    c, s = dx / L, dy / L
    T = np.array([ c*c,  c*s, -c*c, -c*s,
                   c*s,  s*s, -c*s, -s*s,
                  -c*c, -c*s,  c*c,  c*s,
                  -c*s, -s*s,  c*s,  s*s]).reshape(4, 4)
    return k * T


def assemble(nodes, bars, radii, E):
    """Ensambla la matriz de rigidez global K (sparse)."""
    ndof = 2 * len(nodes)
    K = lil_matrix((ndof, ndof))
    for (a, b), r in zip(bars, radii):
        xa, ya = nodes[a]
        xb, yb = nodes[b]
        ke = bar_stiffness(xa, ya, xb, yb, E, r)
        dofs = [2*a, 2*a+1, 2*b, 2*b+1]
        for i, di in enumerate(dofs):
            for j, dj in enumerate(dofs):
                K[di, dj] += ke[i, j]
    return K.tocsr()


def solve(nodes, bars, radii, E,
          fixed_dofs, prescribed_dofs, prescribed_vals):
    """
    Resuelve K·u = f con condiciones de contorno mixtas.

    Parameters
    ----------
    fixed_dofs       : lista de DOFs con u=0
    prescribed_dofs  : lista de DOFs con desplazamiento impuesto
    prescribed_vals  : valores impuestos (misma longitud)

    Returns
    -------
    u   : vector de desplazamientos (ndof,)
    f   : vector de fuerzas nodales (ndof,)
    """
    ndof = 2 * len(nodes)
    K = assemble(nodes, bars, radii, E)

    # DOFs libres
    all_constrained = list(set(fixed_dofs) | set(prescribed_dofs))
    free = [d for d in range(ndof) if d not in all_constrained]

    # Vector de desplazamientos conocidos
    u = np.zeros(ndof)
    for d, v in zip(prescribed_dofs, prescribed_vals):
        u[d] = v

    # Lado derecho
    rhs = -K[:, all_constrained].dot(
        np.array([u[d] for d in all_constrained]))
    rhs = np.array(rhs).ravel()

    # Resolver sistema reducido
    K_free = K[np.ix_(free, free)]
    u_free = spsolve(K_free, rhs[free])
    for i, d in enumerate(free):
        u[d] = u_free[i]

    f = K.dot(u)
    return u, f


def bar_stresses(nodes, bars, radii, u, E):
    """Calcula tensión axial σ en cada barra."""
    sigma = np.zeros(len(bars))
    for idx, ((a, b), r) in enumerate(zip(bars, radii)):
        xa, ya = nodes[a]
        xb, yb = nodes[b]
        dx, dy = xb - xa, yb - ya
        L  = np.hypot(dx, dy)
        c, s = dx / L, dy / L
        ua = u[[2*a, 2*a+1]]
        ub = u[[2*b, 2*b+1]]
        eps = (c*(ub[0]-ua[0]) + s*(ub[1]-ua[1])) / L
        sigma[idx] = E * eps
    return sigma
