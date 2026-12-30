# Makeup Transfer System

An experimental computer vision application that transfers makeup characteristics from a reference face image to a target face image.

## Workflow

1. Select a reference image that shows the makeup style.
2. Select the target face image.
3. Resize and normalize both images for the model.
4. Run the generator to produce a transformed image.
5. Compare the reference, target and generated result.

## Technology

- Python
- PyTorch
- Streamlit
- torchvision
- Pillow
- gdown for retrieving the trained model weights

## Setup

Use Python 3.11 and the versions listed in `requirements.txt`.

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application downloads the generator weights from the configured Google Drive file the first time it starts. An internet connection is required for this step. The model runs on CPU when a supported GPU is not available.

## Limitations

The output depends on face alignment, image quality, lighting and the training data. Some generated results may be blurred or may not preserve every facial detail. This is an experimental image-to-image project, not a production photo-editing service.

## Repository

[View source code](https://github.com/Tommy278710/makeup-transfer-system)
