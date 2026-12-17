# Satellite Explorer

Land-use classification of Sentinel-2 satellite images, with a Gemini chatbot that explains the classifier's predictions.

## Method
- **Dataset:** [EuroSAT](https://github.com/phelber/EuroSAT) RGB, 10 classes
- **Model:** ImageNet-pretrained ResNet18, frozen backbone, trained linear head (Adam, lr 1e-3, 3 epochs)
- **App:** Gradio interface; the top 3 predictions are passed to Gemini, which never sees the image itself

## Results
Test accuracy: **92.1%** (single run)

![Confusion matrix](confusion_matrix.png)

- Lowest recall: Permanent Crop (83%), Highway (84%), River (86%)
- River is predicted as Highway 7% of the time, and Highway as River 6%, possibly because both are long linear features
- Permanent Crop is predicted as Herbaceous Vegetation 8% of the time

## Prompt design
In early testing, the chatbot described softmax scores as real-world probabilities. The prompt was revised to treat them as uncalibrated scores and to state what extra data is needed for questions about flood risk or population. This was checked manually, not systematically evaluated.

## How to run
1. Open `satellite_explorer.ipynb` in Google Colab with a T4 GPU
2. Add a Gemini API key to Colab Secrets as `GEMINI_API_KEY` and enable notebook access
3. Run the first two cells (training, evaluation and classifier demo)
4. For the chatbot, run the last cell (selects an available Gemini model), then the third cell (launches the chatbot)

## Limitations and next steps
- Single training run; report mean and variance over several seeds
- Scores are uncalibrated; try temperature scaling
- Not tested outside EuroSAT; evaluate on Indian regions for domain shift
- Inspect River/Highway errors with Grad-CAM
