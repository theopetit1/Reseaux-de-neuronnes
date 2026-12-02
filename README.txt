NeuroVision — Classification d'images (Base Wang)
================================================

Contenu du dossier :
- index.html                      : interface web (import d'image + mosaïque 2x3 de test)
- static/style.css                : feuille de style
- static/app.js                   : inférence locale Flask (/api/predict) ou navigateur (LiteRT TFLite)
- static/model_wang_quant.tflite  : modèle ResNet50 quantifié (batch [1, 224, 224, 3], ~23,3 Mo) pour GitHub Pages
- static/samples/                 : 6 images issues du jeu de test pour démonstration directe
- app.py                          : serveur Python Flask + chargement du modèle Keras sauvegardé
- model_wang.keras                : modèle Keras complet (généré par ../projet2_wang.ipynb, ignoré par Git)
- model_meta.json                 : métadonnées (classes et taille d'entrée)

1) Lancement local avec Python / Flask :
    cd "Projet/WEB"
    /opt/homebrew/bin/python3.13 app.py
    -> Ouvrir http://127.0.0.1:5001

2) Déploiement statique (GitHub Pages) :
    Le site fonctionne directement sans serveur Python grâce à static/model_wang_quant.tflite
    et LiteRT WebAssembly (@litertjs/core).
