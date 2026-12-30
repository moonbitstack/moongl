///|
/// Knowledge-graph embedding scorers: `TransE`, `DistMult`, `ComplEx`, `RotatE`.
pub fn transe_score(
  h : ArrayView[Double],
  r : ArrayView[Double],
  t : ArrayView[Double],
) -> Double {
  let mut ss = 0.0
  for i = 0; i < h.length(); i = i + 1 {
    let d = h[i] + r[i] - t[i]
    ss = ss + d * d
  }
  -ss.sqrt()
}

///|
pub fn distmult_score(
  h : ArrayView[Double],
  r : ArrayView[Double],
  t : ArrayView[Double],
) -> Double {
  let mut acc = 0.0
  for i = 0; i < h.length(); i = i + 1 {
    acc = acc + h[i] * r[i] * t[i]
  }
  acc
}

///|
pub fn complex_score(
  h_re : ArrayView[Double],
  h_im : ArrayView[Double],
  r_re : ArrayView[Double],
  r_im : ArrayView[Double],
  t_re : ArrayView[Double],
  t_im : ArrayView[Double],
) -> Double {
  let mut acc = 0.0
  for i = 0; i < h_re.length(); i = i + 1 {
    acc = acc +
      r_re[i] * h_re[i] * t_re[i] +
      r_re[i] * h_im[i] * t_im[i] +
      r_im[i] * h_re[i] * t_im[i] -
      r_im[i] * h_im[i] * t_re[i]
  }
  acc
}

///|
pub fn rotate_score(
  h_re : ArrayView[Double],
  h_im : ArrayView[Double],
  r_phase : ArrayView[Double],
  t_re : ArrayView[Double],
  t_im : ArrayView[Double],
) -> Double {
  let mut ss = 0.0
  for i = 0; i < h_re.length(); i = i + 1 {
    let cr = @math.cos(r_phase[i])
    let sr = @math.sin(r_phase[i])
    let dre = h_re[i] * cr - h_im[i] * sr - t_re[i]
    let dim = h_re[i] * sr + h_im[i] * cr - t_im[i]
    ss = ss + dre * dre + dim * dim
  }
  -ss.sqrt()
}

///|
pub(all) enum KgeKind {
  TransE
  DistMult
  ComplEx
  RotatE
}

///|
/// Trainable knowledge-graph embedding model holding entity & relation tables.
pub struct KgeModel {
  kind : KgeKind
  num_entities : Int32
  num_relations : Int32
  dim : Int32
  entities : Array[Double]
  relations : Array[Double]
}

///|
pub fn KgeModel::new(
  kind : KgeKind,
  num_entities : Int32,
  num_relations : Int32,
  dim : Int32,
  seed~ : UInt64 = 42UL,
) -> KgeModel {
  let mut s = seed ^ 0x9E3779B97F4A7C15UL
  fn rand_small() -> Double {
    s = (s ^ (s >> 12)) * 0xBF58476D1CE4E5B9UL
    s = (s ^ (s >> 25)) * 0x94D049BB133111EBUL
    s = s ^ (s >> 27)
    ((s & 0xFFFFUL).to_double() / 65536.0 - 0.5) * 0.2
  }
  let e_width = match kind {
    ComplEx | RotatE => 2 * dim
    _ => dim
  }
  let r_width = match kind {
    ComplEx => 2 * dim
    _ => dim
  }
  let entities = Array::makei((num_entities * e_width).to_int(), _ => {
    rand_small()
  })
  let relations = Array::makei((num_relations * r_width).to_int(), _ => {
    rand_small()
  })
  { kind, num_entities, num_relations, dim, entities, relations, }
}

///|
pub fn KgeModel::score(
  self : KgeModel,
  head : Int32,
  rel : Int32,
  tail : Int32,
) -> Double {
  let d = self.dim.to_int()
  let h0 = head.to_int()
  let r0 = rel.to_int()
  let t0 = tail.to_int()
  match self.kind {
    TransE => {
      let h = self.entities[h0 * d:(h0 + 1) * d]
      let r = self.relations[r0 * d:(r0 + 1) * d]
      let t = self.entities[t0 * d:(t0 + 1) * d]
      transe_score(h, r, t)
    }
    DistMult => {
      let h = self.entities[h0 * d:(h0 + 1) * d]
      let r = self.relations[r0 * d:(r0 + 1) * d]
      let t = self.entities[t0 * d:(t0 + 1) * d]
      distmult_score(h, r, t)
    }
    ComplEx => {
      let s2 = 2 * d
      complex_score(
        self.entities[h0 * s2:h0 * s2 + d],
        self.entities[h0 * s2 + d:h0 * s2 + s2],
        self.relations[r0 * s2:r0 * s2 + d],
        self.relations[r0 * s2 + d:r0 * s2 + s2],
        self.entities[t0 * s2:t0 * s2 + d],
        self.entities[t0 * s2 + d:t0 * s2 + s2],
      )
    }
    RotatE => {
      let s2 = 2 * d
      rotate_score(
        self.entities[h0 * s2:h0 * s2 + d],
        self.entities[h0 * s2 + d:h0 * s2 + s2],
        self.relations[r0 * d:(r0 + 1) * d],
        self.entities[t0 * s2:t0 * s2 + d],
        self.entities[t0 * s2 + d:t0 * s2 + s2],
      )
    }
  }
}

///|
/// Compute 1-based tail ranks across all candidate entities for given `(h, r, t)` triples.
pub fn KgeModel::evaluate_ranks(
  self : KgeModel,
  triples : ArrayView[(Int32, Int32, Int32)],
) -> Array[Int32] {
  Array::makei(triples.length(), i => {
    let (h, r, t) = triples[i]
    let pos_s = self.score(h, r, t)
    let mut rank = 1
    for cand = 0; cand < self.num_entities; cand = cand + 1 {
      if cand != t && self.score(h, r, cand) > pos_s {
        rank = rank + 1
      }
    }
    rank
  })
}
