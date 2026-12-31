# piano-id

On lui donne un enregistrement de piano, il indique la marque du piano et, si possible, le modèle.

[English version](README.md)

## Utilisation

Il faut Python 3.9 ou plus récent.

```
pip install https://github.com/coriff/piano-id/archive/refs/tags/v1.0.0.zip
piano-id enregistrement.mp3
```

Le modèle (320 Mo) est téléchargé à la première utilisation. Ensuite, tout se passe sur votre ordinateur, sous Mac, Windows ou Linux, avec ou sans carte graphique.

Tous les fichiers audio ou vidéo conviennent, ainsi que les dossiers. Prenez du piano seul, deux minutes ou plus si possible. Le pourcentage affiché est la probabilité estimée que la réponse soit juste. Sous 50 %, le programme indique qu'il n'est pas sûr (« not sure ») et donne sa meilleure piste.

Pour éviter le téléchargement séparé, prenez `piano-id.zip` sur la [page de publication](https://github.com/coriff/piano-id/releases/latest). Il contient le code et le modèle. Décompressez-le, puis :

```
pip install -r requirements.txt
python piano_id.py enregistrement.mp3
```

## Fonctionnement

Une corde de piano ne vibre pas à des multiples exacts de sa fondamentale : elle est raide, donc ses harmoniques sont un peu trop hauts. L'écart dépend de la longueur, du diamètre et de la tension de chaque corde, que choisit le facteur. C'est ce profil, sur l'ensemble du clavier, que le programme reconnaît.

1. Un Audio Spectrogram Transformer garde les passages de piano seul.
2. Un réseau convolutif et récurrent (CRNN) transcrit les notes.
3. Pour chaque touche, le programme mesure à quel point chaque valeur d'inharmonicité explique les harmoniques. On obtient une empreinte de l'instrument de 73 × 192 valeurs.
4. L'empreinte est comparée à 3 629 empreintes de référence, avec une similarité apprise pour cette tâche. Les dix plus proches votent pour la marque et le modèle.

## Résultats

Mesurés sur 650 enregistrements, de concert et ordinaires, provenant de sources absentes de l'entraînement.

| | Première réponse | Dans les trois premières |
|---|---|---|
| Marque (46 marques) | 61 % | 76 % |
| Modèle (206 enregistrements d'un modèle pris en charge) | 81 % | 90 % |

Quand la fiabilité affichée atteint 80 % ou plus, la marque est juste dans 94 % des cas. Cela concerne 41 % des enregistrements.

Le modèle publié a ensuite été réajusté sur tous les enregistrements, test compris.

Limites : les instruments anciens et les marques moins courantes sont plus difficiles à reconnaître, et les pianos numériques ne sont pas signalés comme tels.

La liste des pianos pris en charge est dans la [version anglaise](README.md#supported-pianos).

## Données d'entraînement

Les données d'entraînement ne sont ni publiées ni décrites. Les poids du modèle le sont.

## Licence

MIT. Le fichier du modèle contient des poids issus de deux autres projets, cités dans [THIRD_PARTY.md](THIRD_PARTY.md).
