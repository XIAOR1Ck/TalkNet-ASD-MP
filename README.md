This is a lightweight version of the [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) by Ruijie Tao.
## Key changes
- All the training and testing code from the original repo has been remove.
- The `cli.py` is updated from `demoTalkNet.py` from the original repo.
- Video pre-processing(frame extraction) is done by opencv as opposed to ffmpeg in original repo.
- scenedetect is removed completely from the pipeline
- `Mediapipe` is used as face detector as opposed to `S3FD` in the original.
- Model weights is hosted at my [huggingface](https://huggingface.co/taaranath/TalkNet_ASD) whereas the original was on GoogleDrive 

## USAGE
### Install Dependencies
`uv sync`
### Run
`uv run cli.py [ags] {video}`

---
### flags
`--out` : output folder. default: {video}_asd

`--model`: model path. default: download from Huggingface

`--device`: auto | cuda | cpu

`--wav`: pre-extracted 16 kHz mono wav (skips ffmpeg) 

`--det-stride`: run face detection every N frames

`--det-conf`: minimum detection confidence

`--face-model`: local MediaPipe face detector .tflite (default: auto-download)

`--no-cuts`: disable histogram cut detection(used in place of scenedetect step) 

`--cut-thr`: Bhattacharyya distance for a cut

`--min-track`: sets minimum number of frames for face to be present to count as detection

`--min-track`: minimum no of faces for detection. default: 1

`--fast`: fewer scoring window sizes (faster, a bit less stable)

`--visualize`: write annotated video to output folder
