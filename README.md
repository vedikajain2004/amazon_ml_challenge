# Amazon ML Challenge 2025: price prediction from catalogue text and label images

My solution to the Smart Product Pricing problem in the Amazon ML Challenge 2025. It reads the text printed on each product image with OCR, joins it to the catalogue text, and fine-tunes TinyBERT to predict the price.

**Team:** not_taken (Vedika Jain, Rahul Pardasani and Vasu Dhull), IIIT-Delhi. This notebook is my approach, and it became the team's final submission.

## Result

| | SMAPE (%, lower is better) |
|---|---:|
| Validation, best epoch (6 of 10) | 51.63 |
| Leaderboard, final submission | 50.786 |
| Winning team | 40.074 |

The submission ranked 1,542nd ([leaderboard screenshot](amazon%20ml%20challenge%20result.png)).

SMAPE is the mean of 100 × |prediction − price| / ((|price| + |prediction|) / 2) over all products.

## Approach

1. **Read the text on the product images.** Product labels use wording aimed at the intended buyer, which hints at their spending habits and so at the price. EasyOCR reads every image from its URL: 75,000 training and 75,000 test images. The images are processed in batches of 2,000, and each batch is cached to a CSV file, so an interrupted run resumes where it stopped.
2. **Build one string per product.** The catalogue text and the OCR text are joined, and the result is truncated to 256 tokens.
3. **Fine-tune TinyBERT for regression.** [`huawei-noah/TinyBERT_General_4L_312D`](https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D) (4 layers, 312-dimensional hidden states) with a single-output regression head, trained on mean squared error with the Hugging Face `Trainer`. Training uses 90% of the training set, and the other 10% is held out for validation (seed 42).
4. **Select the checkpoint on SMAPE.** Ten epochs at learning rate 5e-5, batch size 8, 10% warm-up and weight decay 0.01. The checkpoint with the lowest validation SMAPE (epoch 6) is kept, and negative predictions are clipped to zero.

## Training log

| Epoch | Training loss | Validation loss | Validation SMAPE (%) |
|---:|---:|---:|---:|
| 1 | 667.52 | 948.46 | 61.11 |
| 2 | 596.75 | 807.39 | 56.19 |
| 3 | 553.76 | 718.27 | 57.88 |
| 4 | 585.13 | 727.79 | 54.96 |
| 5 | 2,879.08 | 688.61 | 54.44 |
| 6 | 437.86 | 674.66 | **51.63** |
| 7 | 377.53 | 675.28 | 52.26 |
| 8 | 448.07 | 678.59 | 59.84 |
| 9 | 408.86 | 668.30 | 52.65 |
| 10 | 304.37 | 675.80 | 56.35 |

Losses are mean squared errors on the raw price. Validation SMAPE swings by several points between neighbouring epochs, so selecting the checkpoint on SMAPE rather than taking the last epoch mattered: the final epoch was almost 5 points worse than the best.

## What else the team considered

From the team's [submission write-up](not_taken%20doc.txt):

- A CLIP model was tried, without useful results.
- The packaging itself (material, colours, look) also hints at the target buyer. A CNN on the images could have been added to make an ensemble.

## Files

| File | What it is |
|---|---|
| [`amazon.ipynb`](amazon.ipynb) | The full pipeline: OCR, dataset, training and prediction |
| [`not_taken doc.txt`](not_taken%20doc.txt) | The team's submission write-up |
| [`amazon ml challenge result.png`](amazon%20ml%20challenge%20result.png) | The final leaderboard result |

## Running it

The competition data isn't included: Amazon provided it only to registered participants, through Unstop. If you have it, put the challenge's `dataset/` folder (with `train.csv` and `test.csv`) next to the notebook, then install the libraries it imports:

```bash
pip install torch transformers accelerate easyocr pandas numpy scikit-learn tqdm evaluate
```

OCR downloads each image from its URL, so the first run needs a network connection. Later runs reuse the cached batches in `ocr_cache/`. On my GPU, the 10 training epochs took about 65 minutes. Package versions weren't recorded.
