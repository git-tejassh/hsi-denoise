## Mean over test scenes

```
                             mpsnr  mssim     sam
cond    level method                             
gauss   high  dncnn         32.627  0.811  21.166
              gauss_filter  27.140  0.476  35.142
              nafnet        39.982  0.962   6.958
              noisy         17.381  0.082  48.883
        low   dncnn         38.721  0.959   8.326
              gauss_filter  36.028  0.882  17.524
              nafnet        44.980  0.986   4.568
              noisy         29.680  0.534  32.689
        mid   dncnn         35.303  0.897  14.794
              gauss_filter  31.384  0.689  27.879
              nafnet        42.178  0.975   5.694
              noisy         22.411  0.210  43.064
poisson high  dncnn         38.806  0.962   6.528
              gauss_filter  36.416  0.915  12.996
              nafnet        44.733  0.987   4.161
              noisy         29.568  0.626  28.787
        low   dncnn         42.212  0.984   3.990
              gauss_filter  39.264  0.969   5.294
              nafnet        47.791  0.994   3.313
              noisy         39.732  0.933  12.057
        mid   dncnn         40.607  0.976   5.096
              gauss_filter  38.288  0.955   8.126
              nafnet        46.500  0.991   3.642
              noisy         34.454  0.820  19.754
stripe  high  dncnn         33.960  0.865  17.399
              gauss_filter  29.649  0.608  30.663
              nafnet        41.302  0.970   6.243
              noisy         20.471  0.145  44.995
        low   dncnn         38.602  0.958   8.393
              gauss_filter  35.959  0.883  17.344
              nafnet        45.076  0.986   4.552
              noisy         29.403  0.524  32.100
        mid   dncnn         35.769  0.914  13.209
              gauss_filter  32.413  0.742  25.337
              nafnet        42.891  0.978   5.413
              noisy         23.810  0.253  40.443
```

## Inference time per cube (31, 512, 512)

| model | params (M) | GPU fp32 ms | CPU fp32 ms |
|---|---|---|---|
| dncnn | 0.56 | 1542 | 61927 |
| nafnet | 4.51 | 40 | 842 |

GPU: NVIDIA GeForce RTX 3060 Laptop GPU

## Failure cases

- worst_dncnn: cloth / gauss / high -> worst_dncnn_cloth_gauss_high.png
- worst_nafnet: cloth / gauss / high -> worst_nafnet_cloth_gauss_high.png
- max_disagreement: balloons / poisson / low -> max_disagreement_balloons_poisson_low.png