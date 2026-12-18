# Satellite Explorer

Land-use classification of Sentinel-2 satellite images, with a Gemini chatbot that explains the classifier's predictions.

**Live demo:** https://satellite-explorer-cvfyrr5ub4mhzjnfhv527u.streamlit.app/

Upload a satellite image to get the top 3 land-use predictions, then ask questions about it. The demo limits each image to 5 questions, and the chatbot may be briefly unavailable when the free API quota is busy.

## Method
- **Dataset:** [EuroSAT](https://github.com/phelber/EuroSAT) RGB, 10 classes
- **Model:** ImageNet-pretrained ResNet18, frozen backbone, trained linear head (Adam, lr 1e-3, 3 epochs)
- **Chatbot:** the top 3 predictions are passed to Gemini, which never sees the image itself
- **Deployment:** Streamlit app (`app.py`) loads the pretrained ResNet18 and the trained head (`fc.pth`, ~22 KB). The Gemini API key is stored as a Streamlit secret, not in the repository.

## Results
Test accuracy: **92.1%** (single run)

![Confusion matrix](confusion_matrix.png)

- Lowest recall: Permanent Crop (83%), Highway (84%), River (86%)
- River is predicted as Highway 7% of the time, and Highway as River 6%, possibly because both are long linear features
- Permanent Crop is predicted as Herbaceous Vegetation 8% of the time

## Prompt design
In early testing, the chatbot described softmax scores as real-world probabilities. The prompt was revised to treat them as uncalibrated scores and to state what extra data is needed for questions about flood risk or population. This was checked manually, not systematically evaluated.

## Files
- `satellite_explorer.ipynb`: training, evaluation, Gradio demo and Gemini chatbot (Google Colab)
- `app.py`, `requirements.txt`, `fc.pth`: Streamlit app for the live demo
- `confusion_matrix.png`: per-class test results

## How to run the notebook
1. Open `satellite_explorer.ipynb` in Google Colab with a T4 GPU
2. Add a Gemini API key to Colab Secrets as `GEMINI_API_KEY` and enable notebook access
3. Run the cells in order

## Limitations and next steps
- Single training run; report mean and variance over several seeds
- Scores are uncalibrated; try temperature scaling
- The chatbot only sees the predicted labels, so it cannot answer questions about objects, counts or locations in the image
- Not tested outside EuroSAT (64x64 Sentinel-2 patches, mostly Europe); evaluate on Indian regions for domain shift
- Inspect River/Highway errors with Grad-CAM
