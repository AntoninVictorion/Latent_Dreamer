# JEPA from scratch : I-JEPA (CIFAR-10) → world model conditionné par action → planification

Projet personnel : réimplémentation depuis zéro en PyTorch.

- Phase 1 : I-JEPA sur CIFAR-10
- Phase 2 : world model conditionné par action (Gymnasium)
- Phase 3 : planification basique dans l'espace latent

## Structure du projet

```
.
├── src/
│   ├── ijepa/          # phase 1 : encodeur, prédicteur, masquage, loss
│   ├── worldmodel/     # phase 2 : modèle conditionné par action
│   ├── planning/       # phase 3 : planification
│   └── utils/          # logging, checkpoints, seeds...
├── configs/            # fichiers de config (yaml)
├── notebooks/
│   └── colab_launcher.ipynb
├── scripts/            # points d'entrée (train_ijepa.py, ...)
├── tests/              # tests de formes de tenseurs, masques, etc.
├── requirements.txt
└── README.md
```

## Installation locale (Windows, PowerShell)

Prérequis : Python 3.11 ou 3.12 (idéalement la même version mineure que Colab : vérifie avec `!python --version` dans un notebook Colab), Git, VS Code.

```powershell
# 1. Créer les dossiers
mkdir src\ijepa, src\worldmodel, src\planning, src\utils, configs, notebooks, scripts, tests

# 2. Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\Activate.ps1
# Si PowerShell bloque l'activation :
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 3. PyTorch en version CPU (suffisant pour déboguer en local)
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Le reste
pip install -r requirements.txt

# 5. Vérification
python -c "import torch, torchvision, numpy, gymnasium; print(torch.__version__, torchvision.__version__, numpy.__version__, gymnasium.__version__)"
```

Dans VS Code : `Ctrl+Shift+P` → *Python: Select Interpreter* → choisir `.venv`.

## Git

```powershell
git init
git add .
git commit -m "Initial project structure"
# Créer un dépôt vide sur GitHub, puis :
git branch -M main
git remote add origin https://github.com/TON_PSEUDO/TON_REPO.git
git push -u origin main
```

## Entraînement sur Colab

1. Ouvrir `notebooks/colab_launcher.ipynb` dans Colab (via *Fichier → Ouvrir → GitHub*, ou en l'important).
2. *Exécution → Modifier le type d'exécution → T4 GPU*.
3. Ajouter ta clé W&B dans les **Secrets** de Colab (icône clé à gauche), nom : `WANDB_API_KEY`.
4. Exécuter les cellules dans l'ordre.

Règle d'or : **les checkpoints vont sur Google Drive**, jamais dans le dossier cloné.

## Versions utilisées (à remplir une fois que tout tourne sur Colab)

| Lib | Version |
|---|---|
| Python | |
| torch | |
| torchvision | |
| numpy | |
| gymnasium | |
| wandb | |