# Programme 2 : Résolution par la méthode Simplexe (4 variables)
# Cultures : blé(x1), tomates(x2), agrumes(x3), betterave(x4)
# Max Z = 4000x1 + 10000x2 + 15000x3 + 8000x4

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# Coefficients de la fonction objectif (négatifs : maximisation)
c = [-4000, -10000, -15000, -8000]

# Matrice des contraintes
A_ub = [
    [1,    1,    1,    1   ],   # surface       <= 150 ha
    [1500, 3000, 4000, 2500],   # eau           <= 300 000 m³
    [10,   25,   30,   15  ],   # main-d'œuvre  <= 2 500 jours
    [2000, 5000, 8000, 3500],   # budget        <= 500 000 DH
    [0,    0,    0,    -1  ],   # betterave     >= 0.5 ha
]
b_ub = [150, 300000, 2500, 500000, -0.5]
x_bounds = [(0, None)] * 4

# Résolution avec la méthode Simplexe révisée
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=x_bounds, method='revised simplex')

# Affichage des résultats
cultures = ['Blé', 'Tomates', 'Agrumes', 'Betterave']
print("\n=== SOLUTION OPTIMALE ===")
for i, (cult, val) in enumerate(zip(cultures, res.x)):
    print(f"  x{i+1} ({cult:<10}) = {val:.4f} ha")
print(f"\nProfit maximal Z* = {-res.fun:,.2f} DH")
print(f"Statut            : {res.message}")

# Vérification des contraintes
noms_contraintes = ['Surface (ha)', 'Eau (m³)', "Main-d'œuvre (j)", 'Budget (DH)', 'Betterave (ha)']
limites = [150, 300000, 2500, 500000, 0.5]
print("\n=== CONSOMMATION DES RESSOURCES ===")
A_check = np.array([[1,1,1,1],[1500,3000,4000,2500],[10,25,30,15],[2000,5000,8000,3500],[0,0,0,1]])
for nom, lim, cons in zip(noms_contraintes, limites, A_check @ res.x):
    print(f"  {nom:<22}: {cons:>10.2f} / {lim}")

# Visualisation : histogramme des surfaces allouées
plt.figure(figsize=(8, 5))
colors = ['wheat', 'tomato', 'orange', 'purple']
bars = plt.bar(cultures, res.x, color=colors, edgecolor='black')
for bar, val in zip(bars, res.x):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.3,
             f'{val:.2f} ha', ha='center', fontweight='bold')
plt.ylabel('Surface allouée (ha)')
plt.title(f'Allocation optimale des cultures — Z* = {-res.fun:,.0f} DH')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()