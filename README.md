# Face Verification with a Siamese Network and Contrastive Loss

A small Siamese CNN, written in PyTorch and trained with contrastive loss on Labeled Faces in the Wild (LFW), that decides whether two face photos show the same person. The repository contains training, an evaluation on people the model has never seen, and a command that compares two images.

Verification accuracy has not been measured yet: the original run recorded only the training and validation loss (see [Results](#results)).

## Problem

Face verification answers a yes/no question about a pair of images: is this the same person? It differs from face recognition, which names the person out of a fixed list. A verification model never needs retraining when new people are added, because it learns a distance between faces rather than a set of classes.

The original notebook is titled "face recognition", but what it builds, and what this repository contains, is verification.

## Where it is useful

One-to-one identity checks are the building block of photo-based login, matching a selfie to an ID photo, and grouping photos of the same person. This project is a learning exercise that shows the method end to end. It is not accurate or tested enough to make decisions about real people.

## Key features

- A shared CNN encoder that maps a face to a 128-dimensional unit-length embedding
- Contrastive loss written by hand
- People are split into train, validation and test before any pair is built, so evaluation uses unseen identities
- Seeded, balanced pair generation that can be reproduced exactly; the split is saved with the checkpoint
- Evaluation with a threshold chosen on validation pairs, then accuracy, ROC AUC and equal error rate on test pairs
- Tests that run on synthetic images in under a minute on a CPU

## How it works

```mermaid
flowchart LR
    A[Image 1<br/>105 x 105] --> E[Shared CNN encoder]
    B[Image 2<br/>105 x 105] --> E
    E --> F[Two 128-d<br/>unit embeddings]
    F --> G[Euclidean distance]
    G --> H{Below threshold?}
    H -->|yes| I[Same person]
    H -->|no| J[Different people]
```

Both images go through the same weights. During training, the contrastive loss pulls the embeddings of a same-person pair together (the loss is the squared distance) and pushes a different-person pair apart until the distance reaches the margin (the loss is `max(0, margin - distance)` squared). Labels follow the notebook: 0 means same person, 1 means different people.

| Setting | Value |
|---|---|
| Input | RGB, resized to 105 x 105, pixels scaled to [0, 1], no augmentation |
| Encoder | Conv 5x5 (64) → Conv 5x5 (128) → Conv 3x3 (256), each followed by ReLU and 2x2 max pooling |
| Head | Linear 25,600 → 256, ReLU, Linear 256 → 128, L2 normalisation |
| Loss | Contrastive, margin 1.0 |
| Optimiser | Adam, learning rate 1e-3 |
| Batch size / epochs | 32 / 2 |
| Positive pairs | Consecutive images of each person with at least two images |
| Negative pairs | Same number as positives, two different people chosen at random with a fixed seed |
| Split | By person: 80% train, 10% validation, 10% test |
| Default decision threshold | 0.5 (notebook value); evaluation also reports one tuned on validation pairs |

All of these are set in [`configs/default.yaml`](configs/default.yaml). The model and loss are in [`model.py`](src/siamese_faces/model.py).

## Dataset

Labeled Faces in the Wild, "funneled" (aligned) version, created at the University of Massachusetts Amherst (Huang, Ramesh, Berg and Learned-Miller, 2007). The notebook read it from the Kaggle dataset `atulanandjha/lfwpeople`, which provides `lfw-funneled.tgz` together with the official `pairs.txt` files. The dataset authors describe it as 13,233 images of 5,749 people, of whom 1,680 have two or more images. Only those 1,680 people are used here, because a positive pair needs two images of one person.

The original Kaggle run built 14,968 pairs (11,974 for training and 2,994 for validation), half of them positive by construction.

The dataset is not included. Download the archive, check the licence and terms of use for LFW and for the Kaggle copy, and extract it:

```bash
mkdir -p data
tar -xzf lfw-funneled.tgz -C data
```

The code expects one folder per person. Loose files such as `pairs.txt` are ignored.

```
data/lfw_funneled/
├── Aaron_Eckhart/
│   └── Aaron_Eckhart_0001.jpg
├── Aaron_Peirsol/
│   ├── Aaron_Peirsol_0001.jpg
│   └── ...
└── ...
```

If the folder is somewhere else, set `data.root` in the config or pass `--data-root`.

## Results

**Verification accuracy, ROC AUC and equal error rate have not been measured.** The original notebook did not compute them, and the corrected code in this repository has not been trained yet.

What the original Kaggle run (GPU, 375 batches per epoch) recorded is the contrastive loss:

| Epoch | Train loss | Validation loss |
|---|---|---|
| 1 | 0.2284 | 0.2003 |
| 2 | 0.1859 | 0.1806 |

These numbers need two caveats:

- **The validation loss is optimistic.** In that run, pairs were split at random after they were built, so the validation pairs contain the same people, and many of the same images, as the training pairs. This repository splits by person instead, so its validation loss will not be comparable and is likely to be higher.
- **A loss value is not an accuracy.** For reference, a model that places every pair at distance 0.5 scores 0.25 on balanced pairs with margin 1.0, so 0.18 does not by itself show that faces are well separated.

The notebook's only other check was two hand-picked pairs at threshold 0.5: two images of one person at distance 0.2398 and two different people at distance 0.8262, both classified correctly. Two pairs are not evidence of quality.

To produce real numbers, train and then evaluate on the held-out people:

```bash
python -m siamese_faces.train --config configs/default.yaml
python -m siamese_faces.evaluate --checkpoint outputs/best.pt
```

## Getting started

Requires Python 3.10 or later. A GPU is recommended for training.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# Train (settings are in configs/default.yaml)
python -m siamese_faces.train --config configs/default.yaml

# Evaluate on the test people
python -m siamese_faces.evaluate --checkpoint outputs/best.pt

# Compare two images
python -m siamese_faces.predict first.jpg second.jpg --checkpoint outputs/best.pt

# Run the tests (synthetic images, no download needed)
pytest
```

Training writes to `outputs/`:

- `best.pt`: the weights with the lowest validation loss, plus the configuration
- `splits.json`: the people and the exact pairs in each split
- `history.json`: the loss per epoch

Evaluation reads `splits.json`, chooses the distance threshold that gives the best accuracy on the validation pairs, and applies it unchanged to the test pairs. It writes `test_metrics.json` (accuracy, false accept and false reject rates, ROC AUC, equal error rate, and the accuracy at the fixed 0.5 threshold) and `pair_distances.csv` (the distance of every validation and test pair).

`predict` uses the 0.5 threshold unless you pass `--threshold`, for example the tuned value from `test_metrics.json`. The images should be face crops similar to LFW; no face detection is applied.

The notebook in `notebooks/` follows the same steps as the original Kaggle notebook and imports the package. It needs `pip install -e ".[notebook]"`.

## Project structure

```
siamese-face-verification/
├── configs/default.yaml          # paths and hyperparameters
├── src/siamese_faces/
│   ├── data.py                   # identity split, pair generation, pair dataset
│   ├── model.py                  # Siamese network and contrastive loss
│   ├── train.py                  # training loop, checkpoint, saved split
│   ├── evaluate.py               # threshold selection, accuracy, ROC AUC, EER
│   ├── predict.py                # compare two images
│   └── utils.py                  # config, seeding, checkpoints
├── tests/test_pipeline.py
└── notebooks/siamese_face_verification.ipynb
```

## Changes from the original notebook

The architecture, input size, loss, margin, optimiser, learning rate, batch size, number of epochs, the way positive pairs are formed and the 0.5 default threshold are unchanged. The following was changed, with the reason for each:

| Change | Reason |
|---|---|
| People are split 80/10/10 into train, validation and test, and pairs are built inside each split. The original built all pairs first and split them 80/20 at random. | With a random split of pairs, the same people and the same images appear on both sides, so the validation loss does not measure generalisation to new faces, which is the point of verification. |
| A test split and `evaluate.py` were added: threshold chosen on validation pairs, then accuracy, ROC AUC and equal error rate on test pairs, with pair distances saved. | The original "evaluation" printed the distance for two pairs. That cannot show how well the model works. |
| Pair generation uses a seeded generator and sorted file lists. | The original used the global `random` state and `os.listdir` order, so the pairs changed from run to run. |
| Negative pairs are drawn only from people in the same split. | Needed for the identity split. As in the original, the two people in a negative pair are always different; this is now covered by a test. |
| The checkpoint with the lowest validation loss is saved, together with the split and the loss history. | The original saved no model, so nothing could be evaluated or reused after the run. |
| Training prints the mean loss every 50 batches (`training.log_every`). | The original printed one line per batch, 750 lines for two epochs. |
| The dataset location is a config value pointing at an extracted folder. | The original hardcoded `/kaggle` paths and extracted the archive inside the notebook. |
| The size of the first linear layer is computed from the input size. | The original hardcoded `256 * 10 * 10`, which only works for 105 x 105 inputs. The value is the same at the default size. |
| Every image is loaded through one helper that converts it to RGB. | The dataset class already did this; the exploration cells did not. |
| The project is described as face verification. | The notebook title says "face recognition", but the model compares pairs and never names a person. |
| Exploration cells in the notebook were corrected. | One cell printed the length of each folder name instead of the number of images. The negative-pair plot reused the file names of the positive pair as titles. Two cells did not filter out loose files when listing people. |

## Limitations

- **Not evaluated yet.** No verification metric exists for this model, and the recorded validation loss comes from a split that leaked identities.
- **Not the standard LFW protocol.** The pairs here are generated from the folders, not read from the official `pairs.txt`, so future results will not be comparable with published LFW accuracies.
- **Uneven pairs per person.** Consecutive-image pairing gives a person with n images n - 1 positive pairs, so the few people with very many photos dominate the positive pairs, and the number of pairs in each split depends on where those people land.
- **Fixed negatives.** Negative pairs are sampled once and reused every epoch. Most are likely to be easy, because two random people usually look quite different.
- **Small model, short training.** Three convolution layers trained for two epochs, with no augmentation and no input normalisation.
- **No face detection.** The whole image, background included, is resized to 105 x 105.
- **Dataset bias.** LFW consists of news photos of public figures and is not balanced across age, gender or ethnicity, so behaviour on other populations is unknown.

## Next steps

- Train with the identity split and record accuracy, ROC AUC and equal error rate
- Evaluate on the official LFW pairs so results can be compared with published work
- Sample pairs more evenly across people and add harder negatives
- Train longer with augmentation, and compare with triplet loss or a pretrained backbone

## Source

Refactored from my Kaggle notebook, [FaceRecognition(SiameseNetwork+ConstactiveLoss2)](https://www.kaggle.com/code/maramkhalid67/facerecognition-siamesenetwork-constactiveloss2).

The method is the standard Siamese formulation and is not original to this project. The contrastive loss is from Hadsell, Chopra and LeCun, "Dimensionality Reduction by Learning an Invariant Mapping" (2006). The 105 x 105 input size is the one used by Koch, Zemel and Salakhutdinov in "Siamese Neural Networks for One-shot Image Recognition" (2015); the network here is smaller than theirs.

## Licence

Released under the [MIT License](LICENSE).
