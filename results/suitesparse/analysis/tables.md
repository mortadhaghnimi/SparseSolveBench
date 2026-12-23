### spmv h100 heldout

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cop20k_A | fp32 | 1 | cuda_adaptive | 0.0212 | cuda_short_rows | 0.0130 | 0.0389 | 0.54 | 0.986 |
| cop20k_A | fp64 | 1 | cuda_adaptive | 0.0313 | cuda_generated_lpr8 | 0.0149 | 0.0597 | 0.53 | 1.026 |
| lp_osa_60 | fp32 | 1 | cuda_adaptive | 0.4913 | cuda_warp_per_row | 0.4913 | 0.0202 | 24.35 | 1.238 |
| lp_osa_60 | fp64 | 1 | cuda_adaptive | 0.8102 | cuda_warp_per_row | 0.8090 | 0.0225 | 36.01 | 0.878 |
| mc2depi | fp32 | 1 | cuda_adaptive | 0.0265 | cuda_thread_per_row | 0.0114 | 0.0222 | 1.19 | 1.014 |
| mc2depi | fp64 | 1 | cuda_adaptive | 0.0292 | cuda_thread_per_row | 0.0137 | 0.0268 | 1.09 | 0.542 |
| pdb1HYS | fp32 | 1 | cuda_adaptive | 0.0149 | cuda_generated_lpr16 | 0.0138 | 0.0252 | 0.59 | 1.117 |
| pdb1HYS | fp64 | 1 | cuda_adaptive | 0.0232 | cuda_generated_lpr16 | 0.0227 | 0.0320 | 0.72 | 1.020 |
| scircuit | fp32 | 1 | cuda_adaptive | 0.0255 | cuda_generated_lpr8 | 0.0137 | 0.0186 | 1.37 | 0.856 |
| scircuit | fp64 | 1 | cuda_adaptive | 0.0384 | cuda_generated_lpr8 | 0.0172 | 0.0195 | 1.97 | 0.545 |
| webbase-1M | fp32 | 1 | cuda_adaptive | 0.2514 | cuda_short_rows | 0.0808 | 0.0279 | 9.01 | 2.065 |
| webbase-1M | fp64 | 1 | cuda_adaptive | 0.6925 | cuda_generated_lpr16 | 0.1124 | 0.0345 | 20.09 | 2.258 |

### spmv h100 tuning

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cant | fp32 | 1 | cuda_adaptive | 0.0172 | cuda_generated_lpr8 | 0.0135 | 0.0250 | 0.69 | 1.040 |
| cant | fp64 | 1 | cuda_adaptive | 0.0233 | cuda_generated_lpr8 | 0.0195 | 0.0307 | 0.76 | 0.960 |
| mac_econ_fwd500 | fp32 | 1 | cuda_adaptive | 0.0141 | cuda_thread_per_row | 0.0140 | 0.0193 | 0.73 | 0.625 |
| mac_econ_fwd500 | fp64 | 1 | cuda_adaptive | 0.0169 | cuda_generated_lpr8 | 0.0159 | 0.0214 | 0.79 | 0.413 |
| poisson512 | fp32 | 1 | cuda_adaptive | 0.0167 | cuda_thread_per_row | 0.0092 | 0.0195 | 0.86 | 0.652 |
| poisson512 | fp64 | 1 | cuda_adaptive | 0.0172 | cuda_thread_per_row | 0.0102 | 0.0220 | 0.78 | 0.459 |

### spmv rtx8000 heldout

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cop20k_A | fp32 | 1 | cuda_adaptive | 0.1544 | cuda_generated_lpr8 | 0.0522 | 0.0886 | 1.74 | 1.039 |
| cop20k_A | fp64 | 1 | cuda_adaptive | 0.2566 | cuda_generated_lpr8 | 0.0819 | 0.2104 | 1.22 | 1.189 |
| lp_osa_60 | fp32 | 1 | cuda_adaptive | 0.8382 | cuda_warp_per_row | 0.8302 | 0.0348 | 24.08 | 1.274 |
| lp_osa_60 | fp64 | 1 | cuda_adaptive | 0.8472 | cuda_warp_per_row | 0.8501 | 0.0498 | 17.01 | 0.930 |
| mc2depi | fp32 | 1 | cuda_adaptive | 0.0949 | cuda_thread_per_row | 0.0562 | 0.0676 | 1.40 | 1.026 |
| mc2depi | fp64 | 1 | cuda_adaptive | 0.1513 | cuda_thread_per_row | 0.0828 | 0.1113 | 1.36 | 0.600 |
| pdb1HYS | fp32 | 1 | cuda_adaptive | 0.0748 | cuda_warp_per_row | 0.0750 | 0.0858 | 0.87 | 1.136 |
| pdb1HYS | fp64 | 1 | cuda_adaptive | 0.1167 | cuda_warp_per_row | 0.1165 | 0.1230 | 0.95 | 1.039 |
| scircuit | fp32 | 1 | cuda_adaptive | 0.0430 | cuda_generated_lpr8 | 0.0389 | 0.0336 | 1.28 | 1.006 |
| scircuit | fp64 | 1 | cuda_adaptive | 0.0655 | cuda_generated_lpr8 | 0.0551 | 0.0451 | 1.45 | 0.565 |
| webbase-1M | fp32 | 1 | cuda_adaptive | 0.2623 | cuda_generated_lpr8 | 0.1787 | 0.1167 | 2.25 | 2.179 |
| webbase-1M | fp64 | 1 | cuda_adaptive | 0.4198 | cuda_generated_lpr8 | 0.2931 | 0.1742 | 2.41 | 2.484 |

### spmv rtx8000 tuning

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cant | fp32 | 1 | cuda_adaptive | 0.0794 | cuda_generated_lpr16 | 0.0724 | 0.0812 | 0.98 | 1.075 |
| cant | fp64 | 1 | cuda_adaptive | 0.1175 | cuda_generated_lpr16 | 0.1150 | 0.1148 | 1.02 | 0.981 |
| mac_econ_fwd500 | fp32 | 1 | cuda_adaptive | 0.0445 | cuda_generated_lpr8 | 0.0451 | 0.0371 | 1.20 | 0.768 |
| mac_econ_fwd500 | fp64 | 1 | cuda_adaptive | 0.0702 | cuda_generated_lpr8 | 0.0655 | 0.0546 | 1.29 | 0.420 |
| poisson512 | fp32 | 1 | cuda_adaptive | 0.0515 | cuda_thread_per_row | 0.0338 | 0.0393 | 1.31 | 0.802 |
| poisson512 | fp64 | 1 | cuda_adaptive | 0.0783 | cuda_thread_per_row | 0.0508 | 0.0632 | 1.24 | 0.469 |

### spmv v100s heldout

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cop20k_A | fp32 | 1 | cuda_adaptive | 0.1004 | cuda_generated_lpr8 | 0.0317 | 0.1024 | 0.98 | 0.938 |
| cop20k_A | fp64 | 1 | cuda_adaptive | 0.1587 | cuda_generated_lpr8 | 0.0460 | 0.1106 | 1.44 | 1.205 |
| lp_osa_60 | fp32 | 1 | cuda_adaptive | 0.8786 | cuda_warp_per_row | 0.8786 | 0.0246 | 35.75 | 1.176 |
| lp_osa_60 | fp64 | 1 | cuda_adaptive | 1.2790 | cuda_warp_per_row | 1.2754 | 0.0297 | 43.07 | 0.937 |
| mc2depi | fp32 | 1 | cuda_adaptive | 0.0583 | cuda_thread_per_row | 0.0348 | 0.0440 | 1.33 | 0.956 |
| mc2depi | fp64 | 1 | cuda_adaptive | 0.0676 | cuda_thread_per_row | 0.0481 | 0.0671 | 1.01 | 0.586 |
| pdb1HYS | fp32 | 1 | cuda_adaptive | 0.0420 | cuda_generated_lpr16 | 0.0420 | 0.0481 | 0.87 | 1.122 |
| pdb1HYS | fp64 | 1 | cuda_adaptive | 0.0584 | cuda_warp_per_row | 0.0584 | 0.0666 | 0.88 | 1.044 |
| scircuit | fp32 | 1 | cuda_adaptive | 0.0389 | cuda_short_rows | 0.0236 | 0.0246 | 1.58 | 0.732 |
| scircuit | fp64 | 1 | cuda_adaptive | 0.0696 | cuda_generated_lpr8 | 0.0317 | 0.0297 | 2.34 | 0.552 |
| webbase-1M | fp32 | 1 | cuda_adaptive | 0.3942 | cuda_short_rows | 0.1330 | 0.0687 | 5.74 | 2.353 |
| webbase-1M | fp64 | 1 | cuda_adaptive | 0.6799 | cuda_short_rows | 0.1955 | 0.0962 | 7.07 | 2.536 |

### spmv v100s tuning

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cant | fp32 | 1 | cuda_adaptive | 0.0430 | cuda_generated_lpr16 | 0.0410 | 0.0461 | 0.93 | 1.064 |
| cant | fp64 | 1 | cuda_adaptive | 0.0573 | cuda_warp_per_row | 0.0573 | 0.0645 | 0.89 | 0.995 |
| mac_econ_fwd500 | fp32 | 1 | cuda_adaptive | 0.0338 | cuda_generated_lpr8 | 0.0287 | 0.0266 | 1.27 | 0.526 |
| mac_econ_fwd500 | fp64 | 1 | cuda_adaptive | 0.0630 | cuda_generated_lpr8 | 0.0348 | 0.0338 | 1.86 | 0.434 |
| poisson512 | fp32 | 1 | cuda_adaptive | 0.0328 | cuda_thread_per_row | 0.0225 | 0.0276 | 1.19 | 0.543 |
| poisson512 | fp64 | 1 | cuda_adaptive | 0.0379 | cuda_generated_lpr8 | 0.0379 | 0.0409 | 0.93 | 0.470 |

### spmm h100 heldout

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cop20k_A | fp32 | 8 | cuda_tiled4 | 0.0546 | cuda_warp | 0.1236 | 1.5226 | 0.04 | 4.037 |
| cop20k_A | fp32 | 32 | cuda_tiled4 | 0.0669 | cuda_warp | 0.5884 | 1.6307 | 0.04 | 8.325 |
| cop20k_A | fp32 | 128 | cuda_tiled4 | 0.2480 | cuda_warp | 2.2797 | 1.6632 | 0.15 | 32.070 |
| cop20k_A | fp64 | 8 | cuda_tiled1 | 0.0466 | cuda_warp | 0.1534 | 1.6142 | 0.03 | 4.756 |
| cop20k_A | fp64 | 32 | cuda_tiled1 | 0.1087 | cuda_warp | 0.6769 | 1.6261 | 0.07 | 14.968 |
| cop20k_A | fp64 | 128 | cuda_tiled4 | 0.4638 | cuda_warp | 2.6265 | 1.7802 | 0.26 | 62.354 |
| lp_osa_60 | fp32 | 8 | cuda_tiled4 | 35.7538 | cuda_warp | 11.7255 | 0.1169 | 305.90 | 4.200 |
| lp_osa_60 | fp32 | 32 | cuda_tiled4 | 43.9266 | cuda_warp | 79.4528 | 0.1502 | 292.38 | 8.938 |
| lp_osa_60 | fp32 | 128 | cuda_tiled4 | 49.4787 | cuda_warp | 376.6170 | 0.3386 | 146.12 | 47.884 |
| lp_osa_60 | fp64 | 8 | cuda_tiled1 | 24.3184 | cuda_warp | 9.8758 | 0.1494 | 162.73 | 4.687 |
| lp_osa_60 | fp64 | 32 | cuda_tiled1 | 25.1740 | cuda_warp | 67.9224 | 0.3046 | 82.65 | 22.209 |
| lp_osa_60 | fp64 | 128 | cuda_tiled4 | 53.8883 | cuda_warp | 303.2820 | 0.7309 | 73.72 | 85.090 |
| mc2depi | fp32 | 8 | cuda_tiled4 | 0.0367 | cuda_thread | 0.0725 | 0.2117 | 0.17 | 4.069 |
| mc2depi | fp32 | 32 | cuda_tiled4 | 0.0917 | cuda_thread | 0.8584 | 0.2399 | 0.38 | 4.705 |
| mc2depi | fp32 | 128 | cuda_tiled4 | 0.2887 | cuda_thread | 5.4755 | 0.3566 | 0.81 | 12.273 |
| mc2depi | fp64 | 8 | cuda_tiled1 | 0.0566 | cuda_thread | 0.1261 | 0.2284 | 0.25 | 1.963 |
| mc2depi | fp64 | 32 | cuda_tiled1 | 0.1762 | cuda_thread | 1.3391 | 0.2615 | 0.67 | 5.625 |
| mc2depi | fp64 | 128 | cuda_tiled4 | 0.4974 | cuda_warp | 7.1610 | 0.6875 | 0.72 | 27.187 |
| pdb1HYS | fp32 | 8 | cuda_tiled4 | 0.0943 | cuda_warp | 0.0977 | 0.2500 | 0.38 | 4.310 |
| pdb1HYS | fp32 | 32 | cuda_tiled4 | 0.1108 | cuda_warp | 0.7611 | 0.2631 | 0.42 | 5.841 |
| pdb1HYS | fp32 | 128 | cuda_tiled4 | 0.3834 | cuda_warp | 2.9953 | 0.3076 | 1.25 | 17.728 |
| pdb1HYS | fp64 | 8 | cuda_tiled1 | 0.0850 | cuda_warp | 0.1480 | 0.2611 | 0.33 | 3.180 |
| pdb1HYS | fp64 | 32 | cuda_tiled1 | 0.1389 | cuda_warp | 0.8080 | 0.2728 | 0.51 | 8.522 |
| pdb1HYS | fp64 | 128 | cuda_tiled4 | 0.7196 | cuda_warp | 3.1663 | 0.5717 | 1.26 | 30.271 |
| scircuit | fp32 | 8 | cuda_tiled4 | 0.0895 | cuda_thread | 0.1090 | 0.1099 | 0.81 | 1.960 |
| scircuit | fp32 | 32 | cuda_tiled4 | 0.1475 | cuda_warp | 0.5989 | 0.1275 | 1.16 | 3.465 |
| scircuit | fp32 | 128 | cuda_tiled4 | 0.2266 | cuda_warp | 2.3052 | 0.1748 | 1.30 | 7.073 |
| scircuit | fp64 | 8 | cuda_tiled1 | 0.0730 | cuda_warp | 0.1755 | 0.1202 | 0.61 | 1.291 |
| scircuit | fp64 | 32 | cuda_tiled1 | 0.1236 | cuda_warp | 0.6192 | 0.1433 | 0.86 | 3.573 |
| scircuit | fp64 | 128 | cuda_tiled4 | 0.3339 | cuda_warp | 2.3865 | 0.3123 | 1.07 | 13.801 |
| webbase-1M | fp32 | 8 | cuda_tiled4 | 1.3374 | cuda_warp | 0.9124 | 0.2943 | 4.54 | 6.141 |
| webbase-1M | fp32 | 32 | cuda_tiled4 | 1.4913 | cuda_warp | 3.3962 | 0.3489 | 4.27 | 7.880 |
| webbase-1M | fp32 | 128 | cuda_tiled4 | 1.8809 | cuda_warp | 13.3346 | 0.6197 | 3.04 | 24.497 |
| webbase-1M | fp64 | 8 | cuda_tiled1 | 0.8119 | cuda_warp | 0.9282 | 0.3199 | 2.54 | 6.279 |
| webbase-1M | fp64 | 32 | cuda_tiled1 | 1.0493 | cuda_warp | 3.4986 | 0.4079 | 2.57 | 13.245 |
| webbase-1M | fp64 | 128 | cuda_tiled4 | 2.3023 | cuda_warp | 13.7652 | 1.2217 | 1.88 | 48.891 |

### spmm h100 tuning

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cant | fp32 | 8 | cuda_tiled4 | 0.0568 | cuda_warp | 0.1035 | 0.2469 | 0.23 | 4.302 |
| cant | fp32 | 32 | cuda_tiled4 | 0.1052 | cuda_warp | 0.7265 | 0.2608 | 0.40 | 5.358 |
| cant | fp32 | 128 | cuda_tiled4 | 0.3485 | cuda_warp | 2.8655 | 0.2939 | 1.19 | 15.919 |
| cant | fp64 | 8 | cuda_tiled1 | 0.0684 | cuda_warp | 0.1492 | 0.2501 | 0.27 | 2.901 |
| cant | fp64 | 32 | cuda_tiled1 | 0.1275 | cuda_warp | 0.7872 | 0.2588 | 0.49 | 7.646 |
| cant | fp64 | 128 | cuda_tiled4 | 0.6520 | cuda_warp | 3.0762 | 0.5177 | 1.26 | 27.469 |
| mac_econ_fwd500 | fp32 | 8 | cuda_tiled4 | 0.0378 | cuda_thread | 0.0791 | 0.1365 | 0.28 | 2.749 |
| mac_econ_fwd500 | fp32 | 32 | cuda_tiled4 | 0.0629 | cuda_thread | 0.4627 | 0.1532 | 0.41 | 4.298 |
| mac_econ_fwd500 | fp32 | 128 | cuda_tiled4 | 0.1625 | cuda_thread | 2.6242 | 0.1883 | 0.86 | 7.869 |
| mac_econ_fwd500 | fp64 | 8 | cuda_tiled1 | 0.0499 | cuda_thread | 0.1192 | 0.1467 | 0.34 | 1.369 |
| mac_econ_fwd500 | fp64 | 32 | cuda_tiled1 | 0.1015 | cuda_thread | 0.6698 | 0.1636 | 0.62 | 3.780 |
| mac_econ_fwd500 | fp64 | 128 | cuda_tiled4 | 0.2774 | cuda_warp | 2.8838 | 0.3359 | 0.83 | 14.817 |
| poisson512 | fp32 | 8 | cuda_tiled4 | 0.0258 | cuda_thread | 0.0457 | 0.1500 | 0.17 | 2.426 |
| poisson512 | fp32 | 32 | cuda_tiled4 | 0.0562 | cuda_thread | 0.6288 | 0.1692 | 0.33 | 4.017 |
| poisson512 | fp32 | 128 | cuda_tiled4 | 0.1698 | cuda_warp | 3.5005 | 0.2098 | 0.81 | 6.968 |
| poisson512 | fp64 | 8 | cuda_tiled1 | 0.0373 | cuda_thread | 0.0848 | 0.1589 | 0.23 | 1.081 |
| poisson512 | fp64 | 32 | cuda_tiled1 | 0.1058 | cuda_warp | 0.9244 | 0.1769 | 0.60 | 3.131 |
| poisson512 | fp64 | 128 | cuda_tiled4 | 0.3046 | cuda_warp | 3.5946 | 0.3822 | 0.80 | 14.559 |

### spmm rtx8000 heldout

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cop20k_A | fp32 | 8 | cuda_tiled1 | 0.1248 | cuda_warp | 0.3764 | 2.6485 | 0.05 | 4.211 |
| cop20k_A | fp32 | 32 | cuda_tiled4 | 0.3168 | cuda_warp | 2.2803 | 2.7121 | 0.12 | 8.958 |
| cop20k_A | fp32 | 128 | cuda_tiled4 | 1.2087 | cuda_warp | 15.0598 | 3.3446 | 0.36 | 36.151 |
| cop20k_A | fp64 | 8 | cuda_tiled1 | 0.2177 | cuda_warp | 0.9921 | 2.9131 | 0.07 | 5.156 |
| cop20k_A | fp64 | 32 | cuda_tiled1 | 0.5930 | cuda_warp | 4.7395 | 2.9591 | 0.20 | 16.996 |
| cop20k_A | fp64 | 128 | cuda_tiled1 | 2.5642 | cuda_warp | 32.3558 | 5.1402 | 0.50 | 65.550 |
| lp_osa_60 | fp32 | 8 | cuda_tiled1 | 8.5504 | cuda_warp | 7.4823 | 0.3389 | 25.23 | 4.398 |
| lp_osa_60 | fp32 | 32 | cuda_tiled4 | 22.3464 | cuda_warp | 33.1362 | 0.5371 | 41.60 | 10.010 |
| lp_osa_60 | fp32 | 128 | cuda_tiled4 | 25.3732 | cuda_warp | 141.3970 | 1.6320 | 15.55 | 47.794 |
| lp_osa_60 | fp64 | 8 | cuda_tiled1 | 14.9241 | cuda_warp | 9.2124 | 0.5254 | 28.40 | 4.412 |
| lp_osa_60 | fp64 | 32 | cuda_tiled1 | 15.3193 | cuda_warp | 38.9674 | 1.0443 | 14.67 | 23.722 |
| lp_osa_60 | fp64 | 128 | cuda_tiled1 | 18.6150 | cuda_warp | 164.3460 | 3.6269 | 5.13 | 82.750 |
| mc2depi | fp32 | 8 | cuda_tiled1 | 0.1497 | cuda_thread | 0.3749 | 0.5090 | 0.29 | 4.278 |
| mc2depi | fp32 | 32 | cuda_tiled4 | 0.3631 | cuda_warp | 4.4940 | 0.7404 | 0.49 | 4.728 |
| mc2depi | fp32 | 128 | cuda_tiled4 | 1.4352 | cuda_warp | 17.7671 | 3.0547 | 0.47 | 12.400 |
| mc2depi | fp64 | 8 | cuda_tiled1 | 0.2151 | cuda_thread | 1.4191 | 1.1431 | 0.19 | 2.052 |
| mc2depi | fp64 | 32 | cuda_tiled1 | 0.7114 | cuda_warp | 16.4758 | 1.3702 | 0.52 | 5.644 |
| mc2depi | fp64 | 128 | cuda_tiled1 | 2.6204 | cuda_warp | 65.8657 | 6.1358 | 0.43 | 27.610 |
| pdb1HYS | fp32 | 8 | cuda_tiled1 | 0.1790 | cuda_warp | 0.3212 | 0.6213 | 0.29 | 4.347 |
| pdb1HYS | fp32 | 32 | cuda_tiled4 | 0.3196 | cuda_warp | 2.8821 | 0.6719 | 0.48 | 6.331 |
| pdb1HYS | fp32 | 128 | cuda_tiled4 | 1.3849 | cuda_warp | 11.4697 | 1.2198 | 1.14 | 19.260 |
| pdb1HYS | fp64 | 8 | cuda_tiled1 | 0.2734 | cuda_warp | 0.5289 | 1.4612 | 0.19 | 3.450 |
| pdb1HYS | fp64 | 32 | cuda_tiled1 | 0.6633 | cuda_warp | 3.0244 | 1.4713 | 0.45 | 9.235 |
| pdb1HYS | fp64 | 128 | cuda_tiled1 | 2.5470 | cuda_warp | 12.0935 | 2.9645 | 0.86 | 32.843 |
| scircuit | fp32 | 8 | cuda_tiled1 | 0.1042 | cuda_warp | 0.4979 | 0.2746 | 0.38 | 2.312 |
| scircuit | fp32 | 32 | cuda_tiled4 | 0.2009 | cuda_warp | 1.6164 | 0.3018 | 0.67 | 3.790 |
| scircuit | fp32 | 128 | cuda_tiled4 | 0.6791 | cuda_warp | 6.3777 | 1.2158 | 0.56 | 7.494 |
| scircuit | fp64 | 8 | cuda_tiled1 | 0.1291 | cuda_thread | 1.4754 | 0.4724 | 0.27 | 1.420 |
| scircuit | fp64 | 32 | cuda_tiled1 | 0.3197 | cuda_warp | 5.3789 | 0.5533 | 0.58 | 4.019 |
| scircuit | fp64 | 128 | cuda_tiled1 | 1.2738 | cuda_warp | 21.4725 | 2.4028 | 0.53 | 13.948 |
| webbase-1M | fp32 | 8 | cuda_tiled1 | 0.3468 | cuda_thread | 2.0611 | 0.7855 | 0.44 | 6.381 |
| webbase-1M | fp32 | 32 | cuda_tiled4 | 1.1936 | cuda_warp | 8.3133 | 1.3249 | 0.90 | 8.179 |
| webbase-1M | fp32 | 128 | cuda_tiled4 | 2.9685 | cuda_warp | 32.7821 | 4.6319 | 0.64 | 23.776 |
| webbase-1M | fp64 | 8 | cuda_tiled1 | 0.6154 | cuda_thread | 4.3400 | 1.7039 | 0.36 | 6.540 |
| webbase-1M | fp64 | 32 | cuda_tiled1 | 1.4961 | cuda_warp | 31.4316 | 2.4415 | 0.61 | 13.124 |
| webbase-1M | fp64 | 128 | cuda_tiled1 | 5.6446 | cuda_warp | 125.6850 | 9.2123 | 0.61 | 47.052 |

### spmm rtx8000 tuning

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cant | fp32 | 8 | cuda_tiled1 | 0.1566 | cuda_warp | 0.3455 | 0.5945 | 0.26 | 4.276 |
| cant | fp32 | 32 | cuda_tiled4 | 0.3624 | cuda_warp | 2.8053 | 0.6347 | 0.57 | 5.730 |
| cant | fp32 | 128 | cuda_tiled4 | 1.2842 | cuda_warp | 11.2362 | 0.9647 | 1.33 | 17.246 |
| cant | fp64 | 8 | cuda_tiled1 | 0.2281 | cuda_warp | 0.6529 | 1.3825 | 0.16 | 3.147 |
| cant | fp64 | 32 | cuda_tiled1 | 0.6048 | cuda_warp | 2.9782 | 1.3978 | 0.43 | 8.291 |
| cant | fp64 | 128 | cuda_tiled1 | 2.3451 | cuda_warp | 11.8825 | 2.8348 | 0.83 | 29.648 |
| mac_econ_fwd500 | fp32 | 8 | cuda_tiled1 | 0.1366 | cuda_thread | 0.5088 | 0.3459 | 0.39 | 3.497 |
| mac_econ_fwd500 | fp32 | 32 | cuda_tiled4 | 0.2024 | cuda_warp | 2.0102 | 0.3510 | 0.58 | 4.265 |
| mac_econ_fwd500 | fp32 | 128 | cuda_tiled4 | 0.6524 | cuda_warp | 7.9427 | 1.1260 | 0.58 | 7.982 |
| mac_econ_fwd500 | fp64 | 8 | cuda_tiled1 | 0.1617 | cuda_thread | 1.5542 | 0.6031 | 0.27 | 1.540 |
| mac_econ_fwd500 | fp64 | 32 | cuda_tiled1 | 0.3286 | cuda_warp | 6.4877 | 0.7209 | 0.46 | 3.981 |
| mac_econ_fwd500 | fp64 | 128 | cuda_tiled1 | 1.2027 | cuda_warp | 25.9057 | 2.2429 | 0.54 | 15.285 |
| poisson512 | fp32 | 8 | cuda_tiled1 | 0.0969 | cuda_thread | 0.4165 | 0.3660 | 0.26 | 3.010 |
| poisson512 | fp32 | 32 | cuda_tiled4 | 0.1973 | cuda_warp | 2.3863 | 0.3939 | 0.50 | 3.995 |
| poisson512 | fp32 | 128 | cuda_tiled4 | 0.7460 | cuda_warp | 9.4311 | 1.8014 | 0.41 | 7.242 |
| poisson512 | fp64 | 8 | cuda_tiled1 | 0.1193 | cuda_thread | 1.3164 | 0.6573 | 0.18 | 1.182 |
| poisson512 | fp64 | 32 | cuda_tiled1 | 0.3584 | cuda_warp | 8.2298 | 0.7309 | 0.49 | 3.241 |
| poisson512 | fp64 | 128 | cuda_tiled1 | 1.4021 | cuda_warp | 32.8771 | 3.6139 | 0.39 | 15.012 |

### spmm v100s heldout

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cop20k_A | fp32 | 8 | cuda_tiled1 | 0.1019 | cuda_warp | 0.2175 | 2.7863 | 0.04 | 3.434 |
| cop20k_A | fp32 | 32 | cuda_tiled4 | 0.2567 | cuda_warp | 1.7998 | 2.8389 | 0.09 | 7.959 |
| cop20k_A | fp32 | 128 | cuda_tiled4 | 0.7347 | cuda_warp | 12.0965 | 3.1380 | 0.23 | 34.361 |
| cop20k_A | fp64 | 8 | cuda_tiled1 | 0.1903 | cuda_warp | 0.2880 | 2.8200 | 0.07 | 4.397 |
| cop20k_A | fp64 | 32 | cuda_tiled1 | 0.3838 | cuda_warp | 3.0242 | 2.8874 | 0.13 | 17.429 |
| cop20k_A | fp64 | 128 | cuda_tiled1 | 1.5689 | cuda_warp | 26.1266 | 4.0372 | 0.39 | 60.690 |
| lp_osa_60 | fp32 | 8 | cuda_tiled1 | 14.8488 | cuda_warp | 21.8813 | 0.3087 | 48.11 | 4.598 |
| lp_osa_60 | fp32 | 32 | cuda_tiled4 | 48.5460 | cuda_warp | 96.9954 | 0.4135 | 117.40 | 12.521 |
| lp_osa_60 | fp32 | 128 | cuda_tiled4 | 51.0702 | cuda_warp | 405.1150 | 0.8785 | 58.13 | 50.142 |
| lp_osa_60 | fp64 | 8 | cuda_tiled1 | 27.7591 | cuda_warp | 27.0686 | 0.3943 | 70.40 | 4.845 |
| lp_osa_60 | fp64 | 32 | cuda_tiled1 | 28.6822 | cuda_warp | 112.7200 | 0.5819 | 49.29 | 25.235 |
| lp_osa_60 | fp64 | 128 | cuda_tiled1 | 30.7790 | cuda_warp | 483.2660 | 1.6989 | 18.12 | 82.379 |
| mc2depi | fp32 | 8 | cuda_tiled1 | 0.1092 | cuda_thread | 0.3014 | 0.4932 | 0.22 | 3.458 |
| mc2depi | fp32 | 32 | cuda_tiled4 | 0.2591 | cuda_warp | 3.0627 | 0.5399 | 0.48 | 4.816 |
| mc2depi | fp32 | 128 | cuda_tiled4 | 0.9292 | cuda_warp | 12.0652 | 1.4696 | 0.63 | 11.354 |
| mc2depi | fp64 | 8 | cuda_tiled1 | 0.1382 | cuda_warp | 0.8357 | 0.4900 | 0.28 | 1.733 |
| mc2depi | fp64 | 32 | cuda_tiled1 | 0.4036 | cuda_warp | 3.1652 | 0.7278 | 0.55 | 5.529 |
| mc2depi | fp64 | 128 | cuda_tiled1 | 1.4366 | cuda_warp | 12.5146 | 2.9144 | 0.49 | 26.087 |
| pdb1HYS | fp32 | 8 | cuda_tiled1 | 0.1715 | cuda_warp | 0.2184 | 0.5077 | 0.34 | 4.366 |
| pdb1HYS | fp32 | 32 | cuda_tiled4 | 0.3031 | cuda_warp | 1.7530 | 0.5054 | 0.60 | 5.585 |
| pdb1HYS | fp32 | 128 | cuda_tiled4 | 0.6791 | cuda_warp | 8.7105 | 0.7928 | 0.86 | 15.038 |
| pdb1HYS | fp64 | 8 | cuda_tiled1 | 0.2972 | cuda_warp | 0.4978 | 0.4752 | 0.63 | 2.690 |
| pdb1HYS | fp64 | 32 | cuda_tiled1 | 0.3427 | cuda_warp | 2.5787 | 0.5388 | 0.64 | 7.186 |
| pdb1HYS | fp64 | 128 | cuda_tiled1 | 1.0459 | cuda_warp | 13.6504 | 1.3729 | 0.76 | 25.828 |
| scircuit | fp32 | 8 | cuda_tiled1 | 0.0876 | cuda_warp | 0.2751 | 0.2346 | 0.37 | 1.721 |
| scircuit | fp32 | 32 | cuda_tiled4 | 0.1998 | cuda_warp | 1.0172 | 0.2767 | 0.72 | 3.618 |
| scircuit | fp32 | 128 | cuda_tiled4 | 0.4190 | cuda_warp | 3.9796 | 0.6168 | 0.68 | 7.046 |
| scircuit | fp64 | 8 | cuda_tiled1 | 0.1366 | cuda_warp | 0.2871 | 0.2541 | 0.54 | 1.308 |
| scircuit | fp64 | 32 | cuda_tiled1 | 0.2339 | cuda_warp | 1.0658 | 0.3254 | 0.72 | 3.820 |
| scircuit | fp64 | 128 | cuda_tiled1 | 0.7481 | cuda_warp | 4.2135 | 1.1741 | 0.64 | 12.713 |
| webbase-1M | fp32 | 8 | cuda_tiled1 | 0.6128 | cuda_warp | 1.5449 | 0.6560 | 0.93 | 6.279 |
| webbase-1M | fp32 | 32 | cuda_tiled4 | 1.5005 | cuda_warp | 5.8677 | 0.7946 | 1.89 | 7.457 |
| webbase-1M | fp32 | 128 | cuda_tiled4 | 2.4899 | cuda_warp | 23.1586 | 1.9669 | 1.27 | 22.386 |
| webbase-1M | fp64 | 8 | cuda_tiled1 | 0.9552 | cuda_warp | 1.5921 | 0.7071 | 1.35 | 6.024 |
| webbase-1M | fp64 | 32 | cuda_tiled1 | 1.3135 | cuda_warp | 6.0939 | 1.0834 | 1.21 | 12.175 |
| webbase-1M | fp64 | 128 | cuda_tiled1 | 3.2713 | cuda_warp | 24.2874 | 3.8833 | 0.84 | 44.602 |

### spmm v100s tuning

| Matrix | Precision | Width | Chosen | Chosen ms | Other custom | ms | cuSPARSE ms | Chosen / cuSPARSE | CPU OpenMP ms |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| cant | fp32 | 8 | cuda_tiled1 | 0.1295 | cuda_warp | 0.1911 | 0.4769 | 0.27 | 4.344 |
| cant | fp32 | 32 | cuda_tiled4 | 0.2808 | cuda_warp | 1.3532 | 0.4955 | 0.57 | 5.366 |
| cant | fp32 | 128 | cuda_tiled4 | 0.6240 | cuda_warp | 5.4645 | 0.6418 | 0.97 | 13.407 |
| cant | fp64 | 8 | cuda_tiled1 | 0.2461 | cuda_warp | 0.2767 | 0.4582 | 0.54 | 2.451 |
| cant | fp64 | 32 | cuda_tiled1 | 0.3187 | cuda_warp | 1.4788 | 0.4912 | 0.65 | 6.447 |
| cant | fp64 | 128 | cuda_tiled1 | 0.9838 | cuda_warp | 6.5125 | 1.0913 | 0.90 | 23.280 |
| mac_econ_fwd500 | fp32 | 8 | cuda_tiled1 | 0.0851 | cuda_warp | 0.3296 | 0.2816 | 0.30 | 2.261 |
| mac_econ_fwd500 | fp32 | 32 | cuda_tiled4 | 0.1490 | cuda_warp | 1.2253 | 0.3260 | 0.46 | 4.311 |
| mac_econ_fwd500 | fp32 | 128 | cuda_tiled4 | 0.4147 | cuda_warp | 4.8065 | 0.5803 | 0.71 | 6.943 |
| mac_econ_fwd500 | fp64 | 8 | cuda_tiled1 | 0.1173 | cuda_warp | 0.3432 | 0.2953 | 0.40 | 1.318 |
| mac_econ_fwd500 | fp64 | 32 | cuda_tiled1 | 0.2300 | cuda_warp | 1.2823 | 0.3453 | 0.67 | 3.391 |
| mac_econ_fwd500 | fp64 | 128 | cuda_tiled1 | 0.7425 | cuda_warp | 5.0643 | 1.1102 | 0.67 | 13.315 |
| poisson512 | fp32 | 8 | cuda_tiled1 | 0.0649 | cuda_thread | 0.2880 | 0.3111 | 0.21 | 2.024 |
| poisson512 | fp32 | 32 | cuda_tiled4 | 0.1462 | cuda_warp | 1.5376 | 0.3545 | 0.41 | 4.221 |
| poisson512 | fp32 | 128 | cuda_tiled4 | 0.4924 | cuda_warp | 6.0391 | 0.8652 | 0.57 | 6.693 |
| poisson512 | fp64 | 8 | cuda_tiled1 | 0.0851 | cuda_warp | 0.4265 | 0.3233 | 0.26 | 0.982 |
| poisson512 | fp64 | 32 | cuda_tiled1 | 0.2373 | cuda_warp | 1.5937 | 0.4164 | 0.57 | 2.750 |
| poisson512 | fp64 | 128 | cuda_tiled1 | 0.8240 | cuda_warp | 6.2784 | 1.6915 | 0.49 | 13.755 |
