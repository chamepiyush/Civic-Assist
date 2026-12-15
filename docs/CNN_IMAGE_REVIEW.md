# CivicAssist image CNN

## What is implemented

The backend has a four-block convolutional CNN with two independently labeled output heads:

- **Authenticity cues:** authentic-like or suspicious (edited or synthetic). The UI calls low-confidence results inconclusive. This is a visual-pattern detector, not proof of who took a photo or whether it depicts the reported place and time.
- **Issue severity:** low, medium, high, or critical. The CNN displays this as a separate advisory alongside NLP triage; it does not change priority automatically. Admin review remains required.

The same inference runs on complaint photos and community fix proof. CNN results are stored with the complaint/proof and shown in the admin dashboard. The model never verifies a fix or awards credits. A missing model or failed inference produces `not_assessed` and leaves the image for human review.

## Training data and labels

Place images under `data/vision/images/` and prepare `data/vision/manifest.csv` using the columns in `manifest.example.csv`:

| Column | Meaning |
| --- | --- |
| `image_path` | Path relative to the manifest (absolute paths also work) |
| `split` | `train`, `validation`, or `test` |
| `group_id` | Source report, photo burst, or event. A group must stay in one split. |
| `authenticity` | `authentic` or `suspicious`; may be blank for severity-only rows. `real`/`fake`, `edited`, and `synthetic` are accepted aliases. |
| `severity` | `low`, `medium`, `high`, or `critical`; may be blank for authenticity-only rows. |

Use source-verified labels. For authenticity, retain original images and controlled edited/generated examples, with diverse phone cameras, lighting, resolutions, compression, and generation/editing methods. Do not label an image “fake” merely because its metadata is missing. For severity, use civic issue photos labeled against a written rubric by at least two reviewers; include the issue type and location context in the annotation process. Split by report/event/capture group before training so near-duplicate photos cannot appear in both training and test data. Keep a genuinely untouched test split. The training command requires every class to appear in all three splits so it can produce meaningful per-class test metrics.

Aim for hundreds to thousands of reviewed examples per class, with balanced coverage across classes and devices. A larger dataset does not fix inconsistent labels or leakage. Add civic data from local reports before using the severity head for operational prioritization.

## Public dataset choices

TensorFlow Datasets' catalog includes CIFAR-10, whose images are real-world object photos but which has no real/fake or civic severity labels. CIFAKE is hosted separately on Hugging Face and contains 100,000 training and 20,000 test images. The `--dataset cifake` option downloads and caches it in code, then creates a stratified 90/10 train/validation split and uses the publisher's held-out test split. It does not require manually creating an image folder or manifest. CIFAKE images are only 32×32 and come from a narrow synthetic-image domain; they do not validate authenticity of civic phone photos. A civic pothole/garbage dataset can help issue recognition, but binary issue-present labels are not severity or authenticity labels. Use public starter data only for a prototype, then validate on source-verified CivicAssist reports.

## Run training

For the CIFAKE route, no manual image download, extraction, or manifest generation is needed. The training command automatically downloads and caches the dataset. The local manifest route is for your own reviewed civic images.

1. Install dependencies: `pip install -r requirements.txt`.
2. For the automatic CIFAKE demo, run `python -m app.vision --dataset cifake --epochs 20 --batch-size 32`.
3. For civic severity training, copy `data/vision/manifest.example.csv` to `data/vision/manifest.csv`, replace examples with real paths and labels, and create the three disjoint splits. Then run `python -m app.vision --manifest data/vision/manifest.csv`.
4. Check `data/vision/metrics.json` for held-out test accuracy, balanced accuracy, per-class precision/recall/F1, confusion matrices, sample counts, and epoch history. `data/vision/training_log.csv` records losses and learning rate by epoch. The selected checkpoint is `data/vision/civic_cnn.pt`.
5. Restart the backend. The admin dashboard reads `/vision/status` and displays the current checkpoint's measured test metrics.

Training uses 32×32 RGB for CIFAKE and 128×128 for local civic manifests, AdamW, class-weighted cross entropy, a validation loss learning-rate scheduler, and early stopping. The CIFAKE train/validation split is seeded. Metrics in the dashboard are loaded from the test split; they are not estimates or values hard-coded into the UI.

## Current training state

No trained checkpoint ships with the application. The `--dataset cifake` command downloads its public images automatically for an authenticity-only demo. Civic severity predictions remain unavailable until you supply civic images with severity labels and train that head. The dashboard shows no accuracy before training completes.
