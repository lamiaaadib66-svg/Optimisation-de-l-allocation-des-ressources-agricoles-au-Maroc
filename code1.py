# Programme 1 : Résolution graphique - Optimisation agricole (2 variables)
# Cultures : blé (x1), tomates (x2)
# Max Z = 4000*x1 + 10000*x2

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# --- Résolution numérique avec SciPy ---
c = [-4000, -10000]          # négatifs pour maximisation
A = [[1,    1   ],           # surface <= 100 ha
     [1500, 3000],           # eau <= 200 000 m³
     [10,   25  ]]           # main-d'œuvre <= 1800 jours
b = [100, 200000, 1800]
x_bounds = [(0, None), (0, None)]

res = linprog(c, A_ub=A, b_ub=b, bounds=x_bounds, method='highs')
x1_opt, x2_opt = res.x
Z_opt = -res.fun

print("=== SOLUTION OPTIMALE ===")
print(f"x1 (blé)    = {x1_opt:.2f} ha")
print(f"x2 (tomates)= {x2_opt:.2f} ha")
print(f"Profit Z*   = {Z_opt:.2f} DH")

# --- Tracé graphique ---
x1v = np.linspace(0, 150, 400)
c1 = 100 - x1v                        # contrainte surface
c2 = (200000 - 1500*x1v) / 3000       # contrainte eau
c3 = (1800 - 10*x1v) / 25             # contrainte main-d'œuvre
feas = np.maximum(np.minimum(np.minimum(c1, c2), c3), 0)

plt.figure(figsize=(8, 6))
plt.fill_between(x1v, 0, feas, alpha=0.3, color='green', label='Région réalisable')
plt.plot(x1v, c1, label='Surface : x1+x2=100', color='blue')
plt.plot(x1v, c2, label='Eau : 1500x1+3000x2=200000', color='orange')
plt.plot(x1v, c3, label="Main-d'œuvre : 10x1+25x2=1800", color='red')
plt.plot(x1v, (Z_opt - 4000*x1v) / 10000, '--',
         label=f'Objectif Z={Z_opt:.0f} DH', color='purple')
plt.plot(x1_opt, x2_opt, 'r*', markersize=15,
         label=f'Optimal ({x1_opt:.1f}, {x2_opt:.1f})')
plt.xlim(0, 150); plt.ylim(0, 150)
plt.xlabel('x1 - Blé (ha)'); plt.ylabel('x2 - Tomates (ha)')
plt.title('Résolution graphique — Optimisation agricole (2 variables)')
plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()