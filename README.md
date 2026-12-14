# Chest X-ray Pneumonia Classifier with Grad-CAM

Deep learning model that classifies paediatric chest X-rays as **Normal** or **Pneumonia**, explains each prediction with **Grad-CAM** heatmaps, and runs as an interactive **Streamlit web app**.

> ⚠️ Research and education project only. Not a medical device and not for clinical use.

![Grad-CAM examples](results/gradcam_examples.png)
*Top: test X-rays with true label and predicted pneumonia probability. Bottom: Grad-CAM heatmaps (red = strongest evidence for pneumonia).*

## Highlights

- **Transfer learning:** EfficientNetB0 pretrained on ImageNet, trained in two phases (frozen backbone, then fine-tuning of the top 40 layers)
- **Class imbalance handling:** balanced class weights (about 3× more pneumonia than normal images)
- **Clinically relevant metrics:** sensitivity, specificity and ROC AUC, not just accuracy
- **Explainability:** Grad-CAM shows which image regions drove each prediction
- **Deployment:** Streamlit app with image upload, adjustable decision threshold and heatmap overlay

## Results (held-out test set, n = 624)

| Metric | Value |
|---|---|
| Accuracy | 92.3% |
| Sensitivity (pneumonia recall) | 97.2% |
| Specificity (normal recall) | 84.2% |
| Precision (Normal / Pneumonia) | 0.947 / 0.911 |
| F1 (Normal / Pneumonia) | 0.891 / 0.940 |
| ROC AUC | 0.977 |

|  | Predicted Normal | Predicted Pneumonia |
|---|---|---|
| **Actual Normal** | 197 | 37 |
| **Actual Pneumonia** | 11 | 379 |

The model favours sensitivity: it misses 11 of 390 pneumonia cases (2.8%), while 37 of 234 healthy X-rays (15.8%) are flagged as pneumonia. In a screening setting, a missed case is usually worse than a false alarm, so this trade-off is acceptable, and the threshold can be tuned in the app.

![Confusion matrix and ROC curve](results/confusion_matrix_roc.png)

![Training curves](results/training_curves.png)

### What Grad-CAM shows

For several pneumonia cases the heatmap sits on the lung fields, which is where the model should be looking. But the heatmaps are coarse (7×7 grid), and in some images the strongest activation falls on the shoulders, the mediastinum or below the diaphragm. Two of the four normal examples above are false positives. This suggests the model partly relies on cues outside the lungs (for example patient positioning or image exposure), which is a known problem with this dataset and a reason to be careful with the headline accuracy.

## Dataset

[PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2/v3, 224×224 version), derived from the paediatric chest X-ray dataset of Kermany et al., *Cell* 2018. Official train/val/test split: 4,708 / 524 / 624 images. License: CC BY 4.0.

![Sample images](results/sample_images.png)

## Project structure

```
chest-xray-pneumonia-ai/
├── notebooks/
│   └── 01_train_pneumonia_classifier.ipynb   # data → training → evaluation → Grad-CAM
├── models/                                   # pneumonia_model.keras (from the notebook)
├── results/                                  # plots used in this README
├── sample_images/                            # test X-rays to try in the app
├── app.py                                    # Streamlit web app
├── gradcam.py                                # Grad-CAM helper functions
└── requirements.txt
```

## How to run

**1. Train (Google Colab, free GPU):** open `notebooks/01_train_pneumonia_classifier.ipynb` in Colab, select a T4 GPU and run all cells (about 20 minutes). The last cell downloads `project_outputs.zip` with the trained model, plots and sample images.

**2. Run the app locally:**

```bash
git clone https://github.com/Jenimon1011/chest-xray-pneumonia-ai.git
cd chest-xray-pneumonia-ai
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
# copy models/pneumonia_model.keras and sample_images/ from project_outputs.zip
streamlit run app.py
```

Upload an X-ray or pick one of the bundled test images. The sidebar slider changes the decision threshold.

## Limitations

- Paediatric images from a single hospital, so performance on adult or other-hospital X-rays is unknown (domain shift). No external validation.
- Binary task only; it can't tell bacterial from viral pneumonia or detect other findings.
- Grad-CAM is a coarse explanation and doesn't prove the model "understands" pathology (see above).
- If this were developed as a real product, it would be software as a medical device under EU MDR, requiring risk management (ISO 14971), software life-cycle processes (IEC 62304) and clinical evaluation.

## Next steps

- [ ] Test on an external dataset (e.g. RSNA Pneumonia Detection) to measure generalisation
- [ ] Choose the decision threshold on the validation set for a target sensitivity
- [ ] Mask or crop to the lung fields and check whether Grad-CAM focus improves
- [ ] Deploy publicly on Streamlit Community Cloud

## Author

**Jenimon Hariprasad**, M.Sc. Biomedical Engineering, Hochschule Anhalt
[LinkedIn](https://linkedin.com/in/jenimon-hariprasad-1ab964198) · [Portfolio](https://jenimon1011.github.io/jenimon-hariprasad/)

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0 (MedMNIST / Kermany et al.).
