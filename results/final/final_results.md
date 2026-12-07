# Glasses study: final results

11 participants, 2497 hand-labelled frames. The method for each person is picked by the rule (NITEC if it calls ≥70% of the calibration 'eyes' step contact, else calibrated MediaPipe), using the calibration clip only, never the labels.

## Summary

| Group                   |   People | Rule (mean κ, 95% range by person)   |   Always calibrated |   Always NITEC |   Better of the two, chosen with labels | Rule right   |   People with κ ≥ 0.8 |
|:------------------------|---------:|:-------------------------------------|--------------------:|---------------:|----------------------------------------:|:-------------|----------------------:|
| All                     |       11 | 0.69 (0.60–0.76)                     |                0.7  |           0.39 |                                    0.72 | 10/11        |                     3 |
| Designed on (P01–P04)   |        4 | 0.67 (0.62–0.71)                     |                0.62 |           0.29 |                                    0.67 | 4/4          |                     0 |
| New people (P05 onward) |        7 | 0.70 (0.58–0.81)                     |                0.74 |           0.44 |                                    0.75 | 6/7          |                     3 |

## All labelled frames pooled

| Method                          |   Frames |   Accuracy % |   Sensitivity % |   Specificity % |   F1 % |    κ |
|:--------------------------------|---------:|-------------:|----------------:|----------------:|-------:|-----:|
| Picked by the rule              |     2497 |         85.7 |            86.1 |            85.2 |   87.7 | 0.71 |
| Columbia fine-tuned on glasses* |     2497 |         86.9 |            86   |            88.1 |   88.5 | 0.73 |

## Per participant

| Participant   | Session    | Group       |   Labels | Contact (labels)   | NITEC on eyes step   | Picked     | κ picked (95% range)   |   Accuracy | Rule right   |
|:--------------|:-----------|:------------|---------:|:-------------------|:---------------------|:-----------|:-----------------------|-----------:|:-------------|
| P01           | 1 (31 Oct) | designed on |       99 | 48%                | 0%                   | Calibrated | 0.74 (0.58–0.86)       |       86.9 | yes          |
| P02           | 1 (31 Oct) | designed on |      100 | 50%                | 0%                   | Calibrated | 0.64 (0.49–0.78)       |       82   | yes          |
| P03           | 1 (31 Oct) | designed on |      100 | 67%                | 91%                  | NITEC      | 0.61 (0.43–0.77)       |       84   | yes          |
| P04           | 1 (31 Oct) | designed on |      100 | 66%                | 94%                  | NITEC      | 0.68 (0.51–0.83)       |       86   | yes          |
| P05           | 2 (10 Nov) | new people  |      298 | 63%                | 100%                 | NITEC      | 0.88 (0.81–0.93)       |       94.3 | yes          |
| P06           | 2 (10 Nov) | new people  |      300 | 57%                | 48%                  | Calibrated | 0.74 (0.67–0.82)       |       87   | yes          |
| P07           | 2 (10 Nov) | new people  |      300 | 33%                | 0%                   | Calibrated | 0.83 (0.76–0.89)       |       92.3 | yes          |
| P08           | 2 (10 Nov) | new people  |      300 | 57%                | 11%                  | Calibrated | 0.50 (0.40–0.60)       |       75   | yes          |
| P09           | 3 (12 Nov) | new people  |      300 | 80%                | 98%                  | NITEC      | 0.73 (0.63–0.82)       |       91.3 | yes          |
| P10           | 3 (12 Nov) | new people  |      300 | 50%                | 59%                  | Calibrated | 0.81 (0.74–0.87)       |       90.3 | yes          |
| P11           | 3 (12 Nov) | new people  |      300 | 73%                | 71%                  | NITEC      | 0.41 (0.31–0.50)       |       71.3 | no           |

## Every method, κ per participant

| Participant   |   Calibrated MediaPipe |   NITEC (published) |   NITEC fine-tuned |   Columbia (own ResNet-18) |   MediaPipe, uncalibrated |   Columbia fine-tuned on glasses* |
|:--------------|-----------------------:|--------------------:|-------------------:|---------------------------:|--------------------------:|----------------------------------:|
| P01           |                   0.74 |               -0.08 |              -0.18 |                       0.18 |                      0    |                              0.49 |
| P02           |                   0.64 |               -0.04 |              -0.08 |                       0.26 |                      0    |                              0.52 |
| P03           |                   0.52 |                0.61 |              -0.1  |                       0.3  |                      0    |                              0.91 |
| P04           |                   0.58 |                0.68 |               0    |                       0.11 |                      0    |                              0.58 |
| P05           |                   0.84 |                0.88 |               0.85 |                       0.34 |                      0    |                              0.83 |
| P06           |                   0.74 |                0.22 |               0.01 |                       0.02 |                      0.05 |                              0.39 |
| P07           |                   0.83 |                0.05 |               0.01 |                       0    |                      0    |                              0.81 |
| P08           |                   0.5  |                0.39 |               0.18 |                       0.35 |                      0.08 |                              0.83 |
| P09           |                   0.7  |                0.73 |               0.56 |                      -0.15 |                      0    |                              0.68 |
| P10           |                   0.81 |                0.41 |               0.33 |                       0.22 |                      0.03 |                              0.75 |
| P11           |                   0.79 |                0.41 |              -0.04 |                       0.27 |                      0.22 |                              0.81 |
| Mean          |                   0.7  |                0.39 |               0.14 |                       0.17 |                      0.03 |                              0.69 |

*A separate experiment (`columbia_glasses_loso.py`), not part of the system. The Columbia model was fine-tuned on the hand labels of 8 other people; 2 more people set the epoch and the cutoff; the person scored was never seen. Unlike every other method here it needed hand labels from the glasses. One run, labelled frames only, no 5-frame smoothing.

Labelled frames with no face in the picture (should have been skipped): dropping them changes the picked κ by at most 0.05.
