# lattice-conformal

Código fuente de la propuesta de investigación:
**"Lattices Conformales sobre Superficies Curvas mediante Mapeos Quasi-Conformes"**

Álvaro E. Gómez-Ovalle · 2025-2026

---

## Descripción

Este repositorio contiene la implementación computacional del marco teórico propuesto para el diseño de lattices conformales sobre dominios curvos. El enfoque combina:

- **Mapeos quasi-conformes** (mapeo polar como caso de referencia) para adaptar una lattice periódica plana a una geometría curva de forma controlada.
- **Homogenización discreta** (fórmula de Dos Reis y Ganghoffer, 2012) evaluada explícitamente para la celda X-braced deformada, con derivación exacta en función del parámetro de distorsión local K(ξ).
- **Ley de compensación de radio**: r'(ξ) = r₀ · √K(ξ), que recupera la rigidez radial original con error < 0.5%.
- **Descriptores topológicos** (números de Betti, homología persistente via Alpha complex) como métrica de calidad de la lattice generada.

---

## Archivos principales

| Archivo | Descripción |
|---|---|
| `geometry.py` | Mapeo polar φ: Ω₀ → Ω, campo de dilatación K(ξ), generación de la lattice de referencia y lattice conformada con ley de compensación |
| `run_example.py` | Ensamblaje FEM de barras, comparación de los cuatro casos (recortada, conformada, comp. tangencial, comp. radial), cálculo de rigidez efectiva global K_eff |
| `fem2d_bars.py` | Módulo de ensamblaje y resolución del sistema FEM para truss 2D pin-jointed |
| `topo_refined.py` | Números de Betti (β₀, β₁) via NetworkX, Alpha complex y homología persistente via GUDHI |
| `topo_descriptors.py` | Descriptores topológicos auxiliares y estadísticas de diagramas de persistencia H₁ |
| `validate_piola.py` | Validación sistemática de la aproximación de Piola: comparación de Ĉ_Piola vs. C^disc_FEM directo sobre la celda deformada |

---

## Instalación

```bash
pip install -r requirements.txt
```

### Dependencias
- numpy >= 1.24
- scipy >= 1.10
- matplotlib >= 3.7
- networkx >= 3.0
- gudhi >= 3.7

---

## Uso rápido

```bash
# Ejecutar los cuatro casos y generar figuras
python run_example.py

# Calcular descriptores topológicos
python topo_refined.py

# Validar aproximación de Piola vs. homogenización discreta
python validate_piola.py
```

---

## Resultados principales

| Caso | K_eff (N/mm) | ΔK (%) | N_barras |
|---|---|---|---|
| I — Recortada | 19 644 | ref. | 1539 |
| II — Conformada | 10 450 | −46.8 | 861 |
| III — Comp. tangencial | 19 728 | +0.4 | 861 |
| IV — Comp. radial | 12 717 | −35.2 | 861 |

La compensación tangencial recupera la rigidez con el mismo número de barras que la lattice conformada.

---

## Referencia

Dos Reis, F. y Ganghoffer, J. F. (2012). Construction of micropolar continua from the asymptotic homogenization of beam lattices. *Computers & Structures*, 112–113, 354–363.
