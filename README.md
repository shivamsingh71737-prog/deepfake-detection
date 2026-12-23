# deepfake-detection
Deepfake video detection using a fine-tuned Xception CNN, MTCNN face extraction and a Gradio web app. Trained on FaceForensics++.
# Deepfake Detection System

A deep learning project that estimates whether a face in a video is real or a face-swap deepfake, using a fine-tuned Xception CNN.

## Features
- Samples 15 frames from each video
- Detects and crops faces using MTCNN
- Scores each face and averages the scores
- Gradio web app showing the verdict and highest-scoring frames

## Workflow
Video → Frame sampling → Face detection → Xception → Average score → Result

## Tech Stack
Python, PyTorch, timm, facenet-pytorch, OpenCV, scikit-learn, Gradio, Google Colab

## Dataset
[FaceForensics++](https://github.com/ondyari/FaceForensics) (c23): 100 real and 100 Deepfakes videos, split into 140 training, 28 validation and 32 test videos. The dataset is not included and must be requested from its authors.

## Results (32 test videos)
| Accuracy | Precision | Recall | AUC |
|---|---|---|---|
| 96.9% | 100% | 93.8% | 0.996 |

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 16 | 0 |
| **Actual Fake** | 1 | 15 |

## How to Run
1. Open `deepfake_detection.ipynb` in Google Colab and select a GPU.
2. Get dataset access and upload the download script to Colab.
3. Run the cells in order.
4. Open the Gradio link and upload a video.

## Limitations
- Analyzes faces only, not audio or lip-sync
- Trained on a small dataset with one manipulation method
- May give wrong results on other kinds of videos
- The score is an estimate, not proof

## Future Scope
- Train on more manipulation methods and datasets
- Add temporal and audio-visual analysis
- Reject blurry or low-confidence face detections
