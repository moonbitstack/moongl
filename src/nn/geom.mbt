// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Gaussian radial basis expansion used by `SchNet` continuous-filter convolutions.
pub fn schnet_rbf(
  dist : Double,
  centers : ArrayView[Double],
  gamma~ : Double = 10.0,
) -> Array[Double] {
  Array::makei(centers.length(), k => {
    let df = dist - centers[k]
    @math.exp(-gamma * df * df)
  })
}

///|
/// Compute bond angle cosine `(v1 . v2) / (||v1|| * ||v2||)` for `DimeNet` directional message passing.
pub fn dimenet_angle_cos(
  v1 : ArrayView[Double],
  v2 : ArrayView[Double],
) -> Double {
  let mut dot = 0.0
  let mut n1 = 0.0
  let mut n2 = 0.0
  for i = 0; i < v1.length() && i < v2.length(); i = i + 1 {
    dot += v1[i] * v2[i]
    n1 += v1[i] * v1[i]
    n2 += v2[i] * v2[i]
  }
  let denom = (n1 * n2).sqrt()
  if denom <= 1.0e-12 {
    0.0
  } else {
    let c = dot / denom
    if c > 1.0 {
      1.0
    } else if c < -1.0 {
      -1.0
    } else {
      c
    }
  }
}

///|
/// `DimeNet` spherical-Bessel + Legendre angular message signature distinguishing bond angles.
pub fn dimenet_angular_basis(
  dist : Double,
  angle_cos : Double,
  cutoff~ : Double = 5.0,
) -> Array[Double] {
  let env = if dist >= cutoff {
    0.0
  } else {
    let r = dist / cutoff
    1.0 - 6.0 * r * r * r * r * r + 15.0 * r * r * r * r - 10.0 * r * r * r
  }
  let p0 = 1.0
  let p1 = angle_cos
  let p2 = 0.5 * (3.0 * angle_cos * angle_cos - 1.0)
  let rbf0 = @math.sin(@math.PI * dist / cutoff) / dist.max(1.0e-6)
  [env * rbf0 * p0, env * rbf0 * p1, env * rbf0 * p2]
}
