# Cotton Leaf Doctor – segmentation + features + CNN

Pipeline: **Input → Pre-processing → Segmentation → Feature extraction → Classification → Output**

| Stage | What it does | File |
|---|---|---|
| Pre-processing | resize, bilateral denoise, CLAHE lighting fix, sharpen | `segmentation.py` |
| Segmentation | HSV leaf mask (hole filling) → lesion mask = non-green tissue inside leaf; severity % | `segmentation.py` |
| Features | colour (HSV/Lab stats, hue histogram, ExG, lesion colour), texture (GLCM, LBP, edge density), lesion shape | `features.py` |
| Classifier A | Random Forest / SVM on the features above | `train_ml.py` |
| Classifier B | Fine-tuned Xception CNN (transfer learning, as in the paper) | `train_cnn.py` |
| Output | final class = weighted average of A and B, disease info + solution | `predict.py`, `knowledge.py`, `app.py` |

## Run
```bash
pip install -r requirements.txt

# 1. put the Kaggle cotton dataset in data/cotton/  (one sub-folder per class;
#    a train/ val/ layout also works)
# 2. train
python train_ml.py          # minutes on CPU
python train_cnn.py         # GPU recommended
# 3. launch the interface
streamlit run app.py
```
The app works with either model alone, and shows segmentation even before training.

## Notes
* The Kaggle dataset has 4 classes (diseased/fresh × leaf/plant) – it does **not** name the pathogen,
  so advice is general for cotton foliar diseases. For named diseases, use a dataset with those labels
  and extend `knowledge.py`.
* Colour-based segmentation assumes a mostly green leaf. Very pale lesions touching the leaf edge may be
  under-counted; tune the HSV ranges in `segment()` for your photos.
* Treat results as screening, not a lab diagnosis.
