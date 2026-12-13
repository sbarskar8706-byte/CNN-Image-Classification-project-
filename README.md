# CNN Image Classification - CIFAR-10

## Run on Windows
##Open this folder in Visual Studio Code, then open Terminal > New Terminal.

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
```

If Python 3.11 is not installed, use `py -m venv .venv` instead.

The first run needs internet access to download CIFAR-10 (about 170 MB).
The script retries an interrupted download up to five times. If it still fails,
check your internet connection or try another network. Do not reinstall
TensorFlow for a dataset-download interruption.

## Outputs
After a successful run, the outputs folder contains:
- cnn_model.keras
- classification_report.txt
- confusion_matrix.png
- accuracy_plot.png
- loss_plot.png
- training_history.csv

The CNN has three convolutional layers, image augmentation, dropout,
validation-loss monitoring and early stopping. It trains for up to 25 epochs
and will not early-stop before 10 completed epochs. Accuracy is determined
by your actual training run.
