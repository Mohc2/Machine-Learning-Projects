# Text Generation: LSTM vs Transformer (PyTorch)

Ce projet pédagogique explore la génération de texte en **Deep Learning** en comparant deux architectures fondamentales implémentées avec **PyTorch** : un **LSTM** (récurrent) et un **Transformer** (basé sur le mécanisme de *Self-Attention*).

L'objectif est de comprendre de bout en bout le fonctionnement d'un modèle de langage (LLM miniature) : de la tokenisation à l'entraînement, la visualisation des performances et la génération de texte.

---

## Structure du Projet

```text
04-Text-Generation-LSTM-vs-Transformer/
├── images/
│   └── loss_comparison.png  # Graphique comparatif des courbes de Loss
├── models/                  # Dossier pour sauvegarder les poids entraînés (.pth)
├── src/                     # Modules et utilitaires Python
├── EDA.ipynb                # Exploration du dataset TinyStories & tokenisation (GPT-2)
├── model.ipynb              # Implémentation, comparaison (LSTM vs Transformer) & plots
├── train.py                 # Script d'entraînement complet du modèle Transformer
├── requirements.txt         # Dépendances Python
└── README.md                # Documentation du projet