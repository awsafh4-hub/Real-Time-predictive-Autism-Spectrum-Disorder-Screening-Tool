### Columbia test people (6 unseen people, 630 photos, 90 eye contact)

| Model                           |   Accuracy |   Sensitivity |   Specificity |   F1 score |   AUC |
|:--------------------------------|-----------:|--------------:|--------------:|-----------:|------:|
| VGG16 (BN)                      |      0.862 |         0.911 |         0.854 |      0.653 | 0.957 |
| ResNet-18                       |      0.838 |         0.989 |         0.813 |      0.636 | 0.982 |
| ResNet-50                       |      0.887 |         0.867 |         0.891 |      0.687 | 0.963 |
| MobileNetV2                     |      0.870 |         1.000 |         0.848 |      0.687 | 0.985 |
| EfficientNet-B0                 |      0.941 |         0.944 |         0.941 |      0.821 | 0.983 |
| ResNet-18 (live model, epoch 9) |      0.851 |         1.000 |         0.826 |      0.657 | 0.984 |

### Own webcam captures (one person, 9,557 frames)

| Model                           |   Accuracy |   Sensitivity |   Specificity |   F1 score |   AUC |
|:--------------------------------|-----------:|--------------:|--------------:|-----------:|------:|
| VGG16 (BN)                      |      0.457 |         0.024 |         0.984 |      0.046 | 0.454 |
| ResNet-18                       |      0.492 |         0.129 |         0.935 |      0.218 | 0.595 |
| ResNet-50                       |      0.451 |         0.000 |         1.000 |      0.000 | 0.539 |
| MobileNetV2                     |      0.639 |         0.557 |         0.740 |      0.629 | 0.736 |
| EfficientNet-B0                 |      0.448 |         0.172 |         0.783 |      0.255 | 0.541 |
| ResNet-18 (live model, epoch 9) |      0.613 |         0.525 |         0.719 |      0.598 | 0.666 |

Positive class = eye contact. Sensitivity = eye contact correctly detected; specificity = looking away correctly detected. Cutoff chosen on the 6 Columbia validation people (Youden's J) and applied unchanged to both test sets.
