# SMS Spam Classifier

An NLP classification project that identifies whether an SMS message is legitimate (`ham`) or spam.

## Results

The reproducible SVM pipeline reaches approximately **97.6% accuracy** on a stratified test split, with strong precision and recall for spam messages. The original course notebook also compares the SVM with a Random Forest classifier.

## Pipeline

- Text normalization with regular expressions.
- Word and bigram features using `CountVectorizer`.
- SVM classification.
- Accuracy, per-class metrics, and confusion-matrix evaluation.

## Run

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py "Congratulations, you won a free prize"
```
