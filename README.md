# Prédiction de Volatilité Implicite : Machine Learning vs Deep Learning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://iv-prediction-rf-xgb-mlp.streamlit.app/)

## Projet
La volatilité implicite ($\sigma$) n'a pas de formule fermée : on l'obtient en inversant numériquement Black-Scholes. Ce projet compare la capacité de trois algorithmes à apprendre cette inversion à partir du prix d'un call, du strike, de la maturité et du taux. Les données sont simulées : ce n'est pas une modélisation du smile observé sur un marché.

Cette application interactive permet de comparer en temps réel les prédictions de trois modèles (**Random Forest**, **XGBoost** et un **Réseau de Neurones PyTorch MLP**) entraînés sur un jeu de données simulé de 100 000 options européennes, tout en intégrant une couche d'explicabilité financière (XAI).

---

## Fonctionnalités clés
* **Benchmark Multi-Modèles :** Comparaison instantanée de la précision de tarification. Le réseau de neurones PyTorch surpasse les méthodes arborescentes avec un score $R^2 > 97\%$ et une erreur moyenne absolue (MAE) de $1.4\%$.
* **Animation 4D ("Respiration du Marché") :** Visualisation interactive et dynamique de la déformation de la surface de volatilité complète lors d'un choc sur le prix du sous-jacent $S_0$ (analyse des régimes *Sticky-Strike* vs *Sticky-Delta*).
* **Surfaces 3D vectorisées des Grecques :** Génération spatio-temporelle interactive des sensibilités de l'option ($\Delta$, $\Gamma$, $\nu$, $\theta$, $\rho$) calculées dynamiquement à partir des prédictions continues du modèle Deep Learning.
* **Cartographie des Régimes de Domination :** Graphique 3D isolant les zones de l'espace (Strike / Maturité) où les arbres de décision performent mieux que le réseau de neurones (et inversement).
* **Explicabilité du Modèle (XAI) :** Intégration de l'algorithme **SHAP** (*TreeExplainer* et *DeepExplainer*) pour décrypter le poids des variables (Moneyness, Maturité, Taux) et justifier localement chaque prédiction (graphiques Waterfall).

---

## Stack technique
* **Deep Learning & ML :** PyTorch, XGBoost, Scikit-Learn
* **Explainable AI (XAI) :** SHAP, Joblib
* **Data Visualisation :** Plotly (3D & Express), Matplotlib, Seaborn
* **Interface & Cloud :** Streamlit Community Cloud

---

## Performances des modèles (sur Test Set)

| Modèle | Score $R^2$ | MAE (Erreur Moyenne) | Avantage principal observé |
| :--- | :--- | :--- | :--- |
| **PyTorch MLP** | **0.9701** | **0.0146** | Surfaces prédites lisses et continues. |
| **XGBoost Opt** | 0.9637 | 0.0171 | Robustesse accrue sur les strikes extrêmes et inférence rapide. |
| **Random Forest Opt** | 0.9122 | 0.0303 | Grande stabilité globale (Bagging) et interprétabilité directe. |

---

## Limites

* **Données simulées :** les prix viennent de Black-Scholes avec un bruit de 2 %. La volatilité est tirée au hasard, indépendamment du strike et de la maturité : le jeu d'entraînement ne contient ni smile ni structure à terme.
* **Smile dans l'application :** les courbes et surfaces traduisent la façon dont le modèle inverse les prix qu'on lui donne, pas un comportement de marché appris.
* **Sous-jacent fixe :** l'entraînement est fait avec $S_0 = 100$. Les résultats pour d'autres valeurs de $S_0$ (animation) sortent du cadre appris et sont illustratifs.
* **Jeux de test :** les arbres sont évalués sur 20 % des données, le MLP sur la moitié de ces 20 % (l'autre moitié sert de validation). L'écart entre XGBoost et le MLP est faible et doit être lu avec cette réserve.

---

## Installation et exécution locale

1. **Cloner le dépôt :**
   git clone [https://github.com/Leandr75e/Implied-Volatility-Prediction---RF-vs-XGB-vs-MLP.git](https://github.com/Leandr75e/Implied-Volatility-Prediction---RF-vs-XGB-vs-MLP.git)
   cd Implied-Volatility-Prediction---RF-vs-XGB-vs-MLP

2. **Installer les dépendances :**
    pip install -r requirements.txt

3. **Lancer l'application interactive :**
    streamlit run app.py
