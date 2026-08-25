# Kernelized level sets

The nonlinear field family includes analytic fields and an RBF/RKHS field. For the RBF field:

\[
s(x)=\sum_m \alpha_m \kappa(x,c_m),
\]

with deterministic farthest-point centers and an RBF kernel. A small ridge/RKHS penalty stabilizes the fitted proposal field. Multi-phase region membership is defined by thresholded implicit fields rather than recursive tree leaves.
