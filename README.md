une voiture s'affiche (poids, puissance, cylindrée), vous proposez sa consommation en L/100 km, l'IA propose la sienne, puis la vraie valeur est révélée. Le plus proche marque le point.

Le projet utilise 392 vraies voitures de 1970 à 1982

Fichiers
notebook.py : jours 1 à 3 (données, IA à la main, scikit-learn)
game.py : le jeu en console
cars.csv : les données
Lancer le jeu

Dans le dossier du projet :

python game.py

Entrez votre estimation pour chaque voiture (la virgule est acceptée, par exemple 9,5). À la fin, votre erreur moyenne est comparée à celle de l'IA.

Ce que j'ai compris de ce qu'est une IA
Une IA, ici, est une droite dont les nombres a et b sont trouvés à partir d'exemples : des vraies voitures.
« Apprendre », c'est chercher les nombres qui font le moins d'erreurs sur ces exemples.
On la mesure sur des voitures qu'elle n'a jamais vues, sinon la mesure ne prouve rien.
Une erreur n'est bonne que comparée à une référence : environ 1,2 L/100 km contre environ 3 pour « toujours la moyenne ».
Elle ne connaît que des voitures de 1970 à 1982, et rien des voitures d'aujourd'hui.
