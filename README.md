# piano-id

Give it a piano recording, it tells you the brand of the piano and, when possible, the model.

[Version française](README.fr.md)

## Use

You need Python 3.9 or later.

```
pip install https://github.com/coriff/piano-id/archive/refs/tags/v1.0.0.zip
piano-id recording.mp3
```

The model (320 MB) is downloaded on first use. Everything then runs on your computer, on Mac, Windows or Linux, with or without a graphics card.

```
recording.mp3
  Brand: Steinway (92%)   then: Wendl & Lung, Schimmel
  Model: Steinway A-188 (76%)   then: Steinway O-180, Estonia L190
```

Any audio or video file works, and so does a folder. Use solo piano, two minutes or more if you can. The percentage is the estimated chance that the answer is right. Below 50% the program says it is not sure and gives its best guess.

From Python:

```python
from piano_id import PianoID

PianoID().identify("recording.mp3")
```

To avoid the separate download, get `piano-id.zip` from the [release page](https://github.com/coriff/piano-id/releases/latest). It holds the code and the model. Unzip it, then:

```
pip install -r requirements.txt
python piano_id.py recording.mp3
```

## How it works

A piano string does not vibrate at exact multiples of its fundamental: it is stiff, so its partials are slightly sharp. How sharp depends on the length, diameter and tension of each string, which the maker chooses. That pattern across the keyboard is what the program recognises.

1. An Audio Spectrogram Transformer keeps the passages with solo piano.
2. A convolutional and recurrent network (CRNN) transcribes the notes.
3. For each key, the program measures how well each possible inharmonicity value explains the partials. This gives a 73 × 192 fingerprint of the instrument.
4. The fingerprint is compared with 3,629 reference fingerprints, using a similarity learned for this task. The ten closest vote for the brand and the model.

## Results

Measured on 650 recordings, both concert and ordinary ones, from sources absent from training.

| | First answer | In the first three |
|---|---|---|
| Brand (46 brands) | 61% | 76% |
| Model (206 recordings of a supported model) | 81% | 90% |

When the displayed confidence is 80% or more, the brand is right 94% of the time. That covers 41% of the recordings.

The published model was then refitted on all the recordings, test set included.

Limits: old instruments and less common brands are harder to recognise, and digital pianos are not reported as such.

## Supported pianos

Brand and model:

- **Bechstein**: A (vintage), B-212, C-234, D-282, upright
- **Blüthner**: 10, 2, 4, 6
- **Bösendorfer**: 170, 185, 200, 214, 225, 280, 290 Imperial, upright
- **Estonia**: L168, L190, L210, L274
- **Fazioli**: F156, F183, F212, F278, F308
- **Kawai**: GL, GX, K-upright, KG/GS, RX, SK, SK-EX
- **Mason & Hamlin**: A, AA, BB, CC
- **Petrof**: P173, P194, P210
- **Steinway**: A-188, B-211, C-227, D-274, K-132, L, M-170, O-180, S-155
- **Yamaha**: B-upright, C1-C2, C3, C5, C6, C7, CFIII, CFX, G, GB1, GC, SX, U1, U3, YUS/UX

Brand only: August Förster, Baldwin, Boston, Broadwood, Brodmann, Challen, Chappell, Chickering, Érard, Essex, Feurich, Gaveau, Grotrian, Hailun, Hoffmann, Ibach, Kemble, Knabe, Kohler, Pearl River, Perzina, Pleyel, Ritmüller, Samick, Sauter, Schimmel, Seiler, Sohmer, Steingraeber, Story & Clark, Stuart & Sons, Weber, Welmar, Wendl & Lung, Wurlitzer, Young Chang, Zimmermann.

## Training data

The training data is not published or described. The weights are.

## Licence

MIT. The model file includes weights from two other projects, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
