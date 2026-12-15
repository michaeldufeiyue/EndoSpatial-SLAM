# EndoSpatial-SLAM reproducibility package

This package contains the figures, and the Python code used to generate the synthetic curves and tables.

## imulation Scope and Limitations

**Important:** This study evaluates the stateful arbitration, sliding-window
backend, and closed-loop recovery logic on controlled SE(3) sensor innovation streams rather than raw point clouds or
camera images. While the simulator explicitly models recur-
sive submap/KV-cache drift, shared-sensor cross-correlations,
covariance miscalibration, and raw-buffer re-encoding recov-
ery, it does not measure embedded GPU/CPU runtime latency
or physical sensor registration artifacts. Future work will
integrate executable LiDAR-inertial and Transformer frontends
on physical robotic platforms.

