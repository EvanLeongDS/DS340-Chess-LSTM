Top-1 accuracy with the legal-move mask.

| architecture   |   trained on |   1200 test |   2200 test |   mixed test |
|:---------------|-------------:|------------:|------------:|-------------:|
| board_cnn      |         1200 |       0.475 |       0.420 |        0.442 |
| board_cnn      |         2200 |       0.423 |       0.516 |        0.480 |
| lstm           |         1200 |       0.370 |       0.313 |        0.336 |
| lstm           |         2200 |       0.320 |       0.381 |        0.354 |
| hybrid         |         1200 |       0.461 |       0.398 |        0.421 |
| hybrid         |         2200 |       0.409 |       0.480 |        0.450 |

Own-band advantage: accuracy of the model trained on that band minus the model trained on the other band.

| architecture   |   on 1200 games |   on 2200 games |
|:---------------|----------------:|----------------:|
| board_cnn      |          +0.052 |          +0.096 |
| lstm           |          +0.050 |          +0.068 |
| hybrid         |          +0.052 |          +0.082 |
