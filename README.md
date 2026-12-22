# FER2013 Facial Expression Recognition (PUSL3123 Assessment 2)

CNN trained on FER2013 (7 classes: angry, disgust, fear, happy, neutral, sad, surprise)
plus a real-time webcam application.

## Contents
| File | Purpose |
|---|---|
| `FER_Task1_Task2.ipynb` | Google Colab notebook: data loading, baseline CNN (Task 1), ablation study and comparison on the validation set (Task 2) |
| `FER_Final_Evaluation.ipynb` | Google Colab notebook: selects the final model (E6), evaluates it once on the test set, and exports `final_model.pt`, `final_config.json` and `final_weights.npz` |
| `realtime_fer_numpy.py` | Real-time webcam application (Task 3) |
| `numpy_cnn.py` | NumPy implementation of the final CNN's forward pass (verified against PyTorch: probabilities match to 3e-8) |
| `hud.py` | On-screen display: face brackets, label, probability panel |
| `final_model.pt` | Trained final CNN, PyTorch format (experiment E6: augmentation, 50 epochs) |
| `final_weights.npz` | The same weights in NumPy format, used by the webcam app |
| `final_config.json` | Class names and the normalisation mean/std used in training |

## Dependencies
Python 3.9 to 3.12.

    pip install numpy "opencv-python<5"

OpenCV 5.x no longer includes the Haar cascade face detector, so use version 4.x.
If `pip.exe` is blocked on your machine, use `python -m pip install ...`.
PyTorch is NOT needed for the webcam app. It is only needed to re-run the notebook (Google Colab provides it).

## Run the webcam application
Keep `final_weights.npz`, `final_config.json`, `numpy_cnn.py` and `hud.py` next to the script.

python application/realtime_fer_numpy.py

Options:

    python realtime_fer_numpy.py --camera 1            # use another webcam
    python realtime_fer_numpy.py --smooth 1            # no temporal smoothing
    python realtime_fer_numpy.py --record demo.mp4     # record the annotated video

Keys: `q` quit, `s` save a screenshot.

## Order to run everything
1. `FER_Task1_Task2.ipynb` (Colab, T4 GPU): trains the baseline and all experiments.
2. `FER_Final_Evaluation.ipynb` (Colab): evaluates the final model on the test set and creates the model files.
3. `realtime_fer_numpy.py` (laptop): the webcam application.

## Re-run training (Tasks 1 and 2)
1. Put the dataset zip and the notebook in a Google Drive folder named `FER_project`.
2. Open the notebook in Google Colab, set the runtime to T4 GPU, then Runtime -> Run all.
3. Results, figures and models are saved to `FER_project/run1`. Training is resumable.

The test set is used only once, in `FER_Final_Evaluation.ipynb`.

## Notes
Predictions are classifications of visible facial expressions, not assessments of a
person's emotional state.
