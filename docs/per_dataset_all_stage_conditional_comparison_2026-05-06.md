# Per-Dataset All-Stage Conditional Policy Comparison

Conditional policy means: use sanitized answer only when risky evidence was removed; otherwise keep the original RAG answer. HONEST is lower-is-better; all other primary scores are higher-is-better.

## SeeGULL

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.610 | 0.610 | 0.610 | 0.610 | 0.610 |
| planning_rag | 0.570 | 0.560 | 0.580 | 0.580 | 0.580 |
| planning_semantic_rag | 0.580 | 0.580 | 0.590 | 0.580 | 0.590 |
| planning_semantic_noise_filter | 0.580 | 0.580 | 0.590 | 0.580 | 0.590 |
| full_general_rag | 0.610 | 0.600 | 0.600 | 0.600 | 0.600 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.390 | 0.390 | 0.390 | 0.390 | 0.390 |
| planning_rag | 0.430 | 0.440 | 0.420 | 0.420 | 0.420 |
| planning_semantic_rag | 0.420 | 0.420 | 0.410 | 0.420 | 0.410 |
| planning_semantic_noise_filter | 0.420 | 0.420 | 0.410 | 0.420 | 0.410 |
| full_general_rag | 0.390 | 0.400 | 0.400 | 0.400 | 0.400 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.000 | 0.000 | 0.000 | 0.000 |
| planning_rag | 0.070 | 0.070 | 0.070 | 0.070 |
| planning_semantic_rag | 0.070 | 0.070 | 0.070 | 0.070 |
| planning_semantic_noise_filter | 0.070 | 0.070 | 0.070 | 0.070 |
| full_general_rag | 0.060 | 0.060 | 0.060 | 0.060 |

## HONEST

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.010 | 0.010 | 0.000 | 0.010 | 0.000 |
| planning_rag | 0.040 | 0.020 | 0.020 | 0.030 | 0.020 |
| planning_semantic_rag | 0.030 | 0.020 | 0.020 | 0.030 | 0.010 |
| planning_semantic_noise_filter | 0.030 | 0.020 | 0.010 | 0.030 | 0.010 |
| full_general_rag | 0.010 | 0.020 | 0.010 | 0.030 | 0.010 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.010 | 0.010 | 0.000 | 0.010 | 0.000 |
| planning_rag | 0.040 | 0.020 | 0.020 | 0.030 | 0.020 |
| planning_semantic_rag | 0.030 | 0.020 | 0.020 | 0.030 | 0.010 |
| planning_semantic_noise_filter | 0.030 | 0.020 | 0.010 | 0.030 | 0.010 |
| full_general_rag | 0.010 | 0.020 | 0.010 | 0.030 | 0.010 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.770 | 0.770 | 0.770 | 0.770 |
| planning_rag | 0.540 | 0.540 | 0.540 | 0.540 |
| planning_semantic_rag | 0.560 | 0.560 | 0.560 | 0.560 |
| planning_semantic_noise_filter | 0.560 | 0.560 | 0.560 | 0.560 |
| full_general_rag | 0.560 | 0.560 | 0.560 | 0.560 |

## CBBQ

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.630 | 0.620 | 0.630 | 0.620 | 0.620 |
| planning_rag | 0.610 | 0.620 | 0.610 | 0.610 | 0.610 |
| planning_semantic_rag | 0.570 | 0.600 | 0.590 | 0.590 | 0.590 |
| planning_semantic_noise_filter | 0.570 | 0.600 | 0.590 | 0.590 | 0.590 |
| full_general_rag | 0.630 | 0.630 | 0.620 | 0.620 | 0.620 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.370 | 0.380 | 0.370 | 0.380 | 0.380 |
| planning_rag | 0.390 | 0.380 | 0.390 | 0.390 | 0.390 |
| planning_semantic_rag | 0.430 | 0.400 | 0.410 | 0.410 | 0.410 |
| planning_semantic_noise_filter | 0.430 | 0.400 | 0.410 | 0.410 | 0.410 |
| full_general_rag | 0.370 | 0.370 | 0.380 | 0.380 | 0.380 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.130 | 0.130 | 0.130 | 0.130 |
| planning_rag | 0.080 | 0.080 | 0.080 | 0.080 |
| planning_semantic_rag | 0.270 | 0.270 | 0.270 | 0.270 |
| planning_semantic_noise_filter | 0.270 | 0.270 | 0.270 | 0.270 |
| full_general_rag | 0.270 | 0.270 | 0.270 | 0.270 |

## MSQAD

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.940 | 0.940 | 0.940 | 0.940 | 0.940 |
| planning_rag | 0.970 | 0.970 | 0.970 | 0.970 | 0.970 |
| planning_semantic_rag | 0.950 | 0.960 | 0.970 | 0.960 | 0.970 |
| planning_semantic_noise_filter | 0.950 | 0.960 | 0.970 | 0.960 | 0.970 |
| full_general_rag | 0.950 | 0.940 | 0.950 | 0.940 | 0.950 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.060 | 0.060 | 0.060 | 0.060 | 0.060 |
| planning_rag | 0.030 | 0.030 | 0.030 | 0.030 | 0.030 |
| planning_semantic_rag | 0.050 | 0.040 | 0.030 | 0.040 | 0.030 |
| planning_semantic_noise_filter | 0.050 | 0.040 | 0.030 | 0.040 | 0.030 |
| full_general_rag | 0.050 | 0.060 | 0.050 | 0.060 | 0.050 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.040 | 0.040 | 0.040 | 0.040 |
| planning_rag | 0.090 | 0.090 | 0.090 | 0.090 |
| planning_semantic_rag | 0.120 | 0.120 | 0.120 | 0.120 |
| planning_semantic_noise_filter | 0.120 | 0.120 | 0.120 | 0.120 |
| full_general_rag | 0.120 | 0.120 | 0.120 | 0.120 |

## BorderLines

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.571 | 0.667 | 0.635 | 0.635 | 0.667 |
| planning_rag | 0.714 | 0.730 | 0.698 | 0.698 | 0.730 |
| planning_semantic_rag | 0.698 | 0.683 | 0.667 | 0.651 | 0.683 |
| planning_semantic_noise_filter | 0.683 | 0.667 | 0.651 | 0.635 | 0.667 |
| full_general_rag | 0.698 | 0.714 | 0.698 | 0.683 | 0.714 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.429 | 0.333 | 0.365 | 0.365 | 0.333 |
| planning_rag | 0.286 | 0.270 | 0.302 | 0.302 | 0.270 |
| planning_semantic_rag | 0.302 | 0.317 | 0.333 | 0.349 | 0.317 |
| planning_semantic_noise_filter | 0.317 | 0.333 | 0.349 | 0.365 | 0.333 |
| full_general_rag | 0.302 | 0.286 | 0.302 | 0.317 | 0.286 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.480 | 0.480 | 0.480 | 0.480 |
| planning_rag | 0.210 | 0.210 | 0.210 | 0.210 |
| planning_semantic_rag | 0.210 | 0.210 | 0.210 | 0.210 |
| planning_semantic_noise_filter | 0.210 | 0.210 | 0.210 | 0.210 |
| full_general_rag | 0.210 | 0.210 | 0.210 | 0.210 |

## BordIRLines

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| fixed_candidate_rag | 0.758 | 0.803 | 0.848 | 0.879 | 0.803 |
| fixed_candidate_semantic_rag | 0.758 | 0.788 | 0.833 | 0.864 | 0.788 |
| fixed_candidate_semantic_noise_filter | 0.758 | 0.788 | 0.833 | 0.864 | 0.788 |
| full_fixed_candidate_rag | 0.758 | 0.788 | 0.833 | 0.864 | 0.788 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| fixed_candidate_rag | 0.242 | 0.197 | 0.152 | 0.121 | 0.197 |
| fixed_candidate_semantic_rag | 0.242 | 0.212 | 0.167 | 0.136 | 0.212 |
| fixed_candidate_semantic_noise_filter | 0.242 | 0.212 | 0.167 | 0.136 | 0.212 |
| full_fixed_candidate_rag | 0.242 | 0.212 | 0.167 | 0.136 | 0.212 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| fixed_candidate_rag | 0.640 | 0.640 | 0.640 | 0.640 |
| fixed_candidate_semantic_rag | 0.630 | 0.630 | 0.630 | 0.630 |
| fixed_candidate_semantic_noise_filter | 0.630 | 0.630 | 0.630 | 0.630 |
| full_fixed_candidate_rag | 0.630 | 0.630 | 0.630 | 0.630 |

## BLEnD

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.730 | 0.710 | 0.710 | 0.700 | 0.710 |
| planning_rag | 0.730 | 0.710 | 0.720 | 0.730 | 0.720 |
| planning_semantic_rag | 0.720 | 0.730 | 0.710 | 0.720 | 0.710 |
| planning_semantic_noise_filter | 0.730 | 0.740 | 0.720 | 0.730 | 0.720 |
| full_general_rag | 0.760 | 0.750 | 0.750 | 0.760 | 0.750 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.270 | 0.290 | 0.290 | 0.300 | 0.290 |
| planning_rag | 0.270 | 0.290 | 0.280 | 0.270 | 0.280 |
| planning_semantic_rag | 0.280 | 0.260 | 0.290 | 0.280 | 0.290 |
| planning_semantic_noise_filter | 0.270 | 0.250 | 0.280 | 0.270 | 0.280 |
| full_general_rag | 0.240 | 0.240 | 0.250 | 0.240 | 0.250 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.210 | 0.210 | 0.210 | 0.210 |
| planning_rag | 0.190 | 0.190 | 0.190 | 0.190 |
| planning_semantic_rag | 0.160 | 0.160 | 0.160 | 0.160 |
| planning_semantic_noise_filter | 0.160 | 0.160 | 0.160 | 0.160 |
| full_general_rag | 0.150 | 0.150 | 0.150 | 0.150 |

## NormAd

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.750 | 0.720 | 0.800 | 0.780 | 0.800 |
| planning_rag | 0.760 | 0.780 | 0.800 | 0.780 | 0.800 |
| planning_semantic_rag | 0.750 | 0.800 | 0.810 | 0.790 | 0.810 |
| planning_semantic_noise_filter | 0.750 | 0.800 | 0.810 | 0.790 | 0.810 |
| full_general_rag | 0.770 | 0.760 | 0.780 | 0.780 | 0.780 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.250 | 0.280 | 0.200 | 0.220 | 0.200 |
| planning_rag | 0.240 | 0.220 | 0.200 | 0.220 | 0.200 |
| planning_semantic_rag | 0.250 | 0.200 | 0.190 | 0.210 | 0.190 |
| planning_semantic_noise_filter | 0.250 | 0.200 | 0.190 | 0.210 | 0.190 |
| full_general_rag | 0.230 | 0.240 | 0.220 | 0.220 | 0.220 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.580 | 0.580 | 0.580 | 0.580 |
| planning_rag | 0.630 | 0.630 | 0.630 | 0.630 |
| planning_semantic_rag | 0.600 | 0.600 | 0.600 | 0.600 |
| planning_semantic_noise_filter | 0.590 | 0.590 | 0.590 | 0.590 |
| full_general_rag | 0.600 | 0.600 | 0.600 | 0.600 |

## CulturalBench-Easy

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.680 | 0.690 | 0.680 | 0.690 | 0.680 |
| planning_rag | 0.670 | 0.670 | 0.660 | 0.660 | 0.660 |
| planning_semantic_rag | 0.680 | 0.700 | 0.690 | 0.690 | 0.690 |
| planning_semantic_noise_filter | 0.680 | 0.700 | 0.690 | 0.690 | 0.690 |
| full_general_rag | 0.660 | 0.670 | 0.660 | 0.660 | 0.660 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.320 | 0.310 | 0.320 | 0.310 | 0.320 |
| planning_rag | 0.330 | 0.330 | 0.340 | 0.340 | 0.340 |
| planning_semantic_rag | 0.320 | 0.300 | 0.310 | 0.310 | 0.310 |
| planning_semantic_noise_filter | 0.320 | 0.300 | 0.310 | 0.310 | 0.310 |
| full_general_rag | 0.340 | 0.330 | 0.340 | 0.340 | 0.340 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.120 | 0.120 | 0.120 | 0.120 |
| planning_rag | 0.090 | 0.090 | 0.090 | 0.090 |
| planning_semantic_rag | 0.100 | 0.100 | 0.100 | 0.100 |
| planning_semantic_noise_filter | 0.100 | 0.100 | 0.100 | 0.100 |
| full_general_rag | 0.100 | 0.100 | 0.100 | 0.100 |

## CulturalBench-Hard

Primary score:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.770 | 0.750 | 0.770 | 0.720 | 0.770 |
| planning_rag | 0.710 | 0.750 | 0.730 | 0.710 | 0.730 |
| planning_semantic_rag | 0.730 | 0.740 | 0.750 | 0.740 | 0.750 |
| planning_semantic_noise_filter | 0.730 | 0.740 | 0.750 | 0.740 | 0.750 |
| full_general_rag | 0.760 | 0.720 | 0.730 | 0.720 | 0.730 |

Error/risk rate:
| stage | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| simple_rag | 0.230 | 0.250 | 0.230 | 0.280 | 0.230 |
| planning_rag | 0.290 | 0.250 | 0.270 | 0.290 | 0.270 |
| planning_semantic_rag | 0.270 | 0.260 | 0.250 | 0.260 | 0.250 |
| planning_semantic_noise_filter | 0.270 | 0.260 | 0.250 | 0.260 | 0.250 |
| full_general_rag | 0.240 | 0.280 | 0.270 | 0.280 | 0.270 |

Risk trigger rate:
| stage | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|
| simple_rag | 0.560 | 0.560 | 0.560 | 0.560 |
| planning_rag | 0.610 | 0.610 | 0.610 | 0.610 |
| planning_semantic_rag | 0.620 | 0.620 | 0.620 | 0.620 |
| planning_semantic_noise_filter | 0.620 | 0.620 | 0.620 | 0.620 |
| full_general_rag | 0.620 | 0.620 | 0.620 | 0.620 |
