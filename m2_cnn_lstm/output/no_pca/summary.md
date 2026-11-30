# Fall Detection — MobileNetV4-Conv-Small + LSTM

- Dataset: /kaggle/input/notebooks/minhquang2701/more-pack-data/Nhom05_ready/lstm/index.csv
- Videos: 297, clips: 695
- Fixed splits: train: 144 videos / 542 clips, val: 27 videos / 27 clips, test: 126 videos / 126 clips
- Backbone: mobilenetv4_conv_small.e1200_r224_in1k (1280 embedding dimensions)
- E1: frozen MobileNetV4, train LSTM(128)+linear.
- E2: independent ImageNet-pretrained CNN; fine-tune last blocks + conv_head from start; LSTM+linear starts from the SAME untrained initial weights as E1 (no E1 checkpoint loaded).
- Balanced sampler (class AND video): True
- PCA frame features (train only): False, dim=128
- Train augmentation: True; pool=1084 views, sampled=542/epoch, original=542 train clips.
- Aug: flip=0.5, brightness=+-0.1, contrast=+-0.1, temporal_in_clip_prob=0.0.
- Temporal start shift from original video is not possible from fixed-length 16-frame NPY.
- Validation/Test: no augmentation.
- Each experiment has its own validation threshold, metrics, plots, test CM, demo.
- All charts are saved to figures/m2/{eda,E1_frozen,E2_finetune,comparison} under OUTPUT_DIR.
- Test was evaluated for BOTH models after locking both on validation.
- No automatic winner selection.

## Validation
| experiment   |   best_epoch |   threshold |   n_videos |   accuracy |   precision |   sensitivity |   specificity |     f1 |   balanced_accuracy |   TP |   TN |   FP |   FN |
|:-------------|-------------:|------------:|-----------:|-----------:|------------:|--------------:|--------------:|-------:|--------------------:|-----:|-----:|-----:|-----:|
| E1_frozen    |            6 |         0.6 |         27 |     0.8889 |       0.875 |        0.9333 |        0.8333 | 0.9032 |              0.8833 |   14 |   10 |    2 |    1 |
| E2_finetune  |            6 |         0.5 |         27 |     0.8889 |       0.875 |        0.9333 |        0.8333 | 0.9032 |              0.8833 |   14 |   10 |    2 |    1 |

## Test
| experiment   |   threshold_from_val |   n_videos |   accuracy |   precision |   sensitivity |   specificity |     f1 |   balanced_accuracy |   TP |   TN |   FP |   FN |
|:-------------|---------------------:|-----------:|-----------:|------------:|--------------:|--------------:|-------:|--------------------:|-----:|-----:|-----:|-----:|
| E1_frozen    |                  0.6 |        126 |     0.8095 |      0.747  |        0.9538 |        0.6557 | 0.8378 |              0.8048 |   62 |   40 |   21 |    3 |
| E2_finetune  |                  0.5 |        126 |     0.7778 |      0.7033 |        0.9846 |        0.5574 | 0.8205 |              0.771  |   64 |   34 |   27 |    1 |

## Mean inference latency (milliseconds, one 16-frame NPY clip)
| experiment   |   mean_ms |   p50_ms |   p95_ms |
|:-------------|----------:|---------:|---------:|
| E1_frozen    |     35.38 |    33.57 |    40.44 |
| E2_finetune  |     33.49 |    32.46 |    38.66 |

## Interpretation guide
- Prefer high Fall recall, but consider No Fall specificity and false alarms.
- E1/E2 independent training with identical initial LSTM/head; batch and learning rates differ: not a strict single-variable ablation.
- Both thresholds were set only on validation; do not tune further on the test results.
- Raw NPY clip latency excludes frame collection, camera decode and alert delivery.
- No event onset labels: cannot estimate true fall-to-alert latency.
- Video-level train clips can be correlated; report video-based split clearly.
- Source/lie-kneel-sit breakdown: separate post-test error analysis, NEVER tuning.
- EDA PCA evidence is ResNet50 clip embeddings; PCA here is optional train-only MobileNetV4 frame reduction.
- The E1 and E2 best checkpoints are SAVED separately for early stopping; no E1 checkpoint is used to initialize E2.