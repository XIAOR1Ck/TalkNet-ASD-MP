This is a lightweight version of the [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) by Ruijie Tao.
## Key changes
- All the training and testing code from the original repo has been remove.
- The `cli.py` is updated from `demoTalkNet.py` from the original repo.
- Video pre-processing(frame extraction) is done by opencv as opposed to ffmpeg in original repo.
- scenedetect is removed completely from the pipeline
- `Mediapipe` is used as face detector as opposed to `S3FD` in the original.
- Model weights is hosted at my [huggingface](https://huggingface.co/taaranath/TalkNet_ASD) whereas the original was on GoogleDrive 
