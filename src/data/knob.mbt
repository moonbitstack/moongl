///|
/// Unified graph learning configuration merged via `@moonknob` (`Preset < GlConfig < Flat`).
pub(all) struct GlConfig {
  fanouts : Array[Int32]
  max_padded_nodes : Int32
  max_padded_edges : Int32
  pe_steps : Int32
  neg_ratio : Int32
  seed : UInt64
}

///|
pub fn GlConfig::default() -> GlConfig {
  {
    fanouts: [10, 5],
    max_padded_nodes: 256,
    max_padded_edges: 1024,
    pe_steps: 4,
    neg_ratio: 1,
    seed: 42UL,
  }
}

///|
/// Introspection schema describing every `GlConfig` knob for docs and CLI generation.
pub fn gl_config_schema() -> @moonknob.KnobSchema {
  @moonknob.KnobSchema::new([
    @moonknob.KnobMeta::new(
      "fanouts",
      type_name="Array[Int32]",
      default_repr="[10, 5]",
      doc="Per-hop neighbor sampling fanouts",
    ),
    @moonknob.KnobMeta::new(
      "max_padded_nodes",
      type_name="Int32",
      default_repr="256",
      doc="Hard upper bound for static padded batch node quota",
    ),
    @moonknob.KnobMeta::new(
      "max_padded_edges",
      type_name="Int32",
      default_repr="1024",
      doc="Hard upper bound for static padded batch edge quota",
    ),
    @moonknob.KnobMeta::new(
      "pe_steps",
      type_name="Int32",
      default_repr="4",
      doc="Random-walk / Laplacian positional encoding step count",
    ),
    @moonknob.KnobMeta::new(
      "neg_ratio",
      type_name="Int32",
      default_repr="1",
      doc="Negative edges sampled per positive edge",
    ),
    @moonknob.KnobMeta::new(
      "seed",
      type_name="UInt64",
      default_repr="42",
      doc="Deterministic RNG seed",
    ),
  ])
}

///|
/// Three-tier `@moonknob` precedence merge: `Preset < config < flat overrides`.
pub fn gl_config_resolve(
  config? : GlConfig,
  fanouts? : Array[Int32],
  max_padded_nodes? : Int32,
  max_padded_edges? : Int32,
  pe_steps? : Int32,
  neg_ratio? : Int32,
  seed? : UInt64,
) -> (GlConfig, @moonknob.Provenance) raise @jax_spec.Refused {
  let preset = GlConfig::default()
  let chain = @moonknob.Chain::of(preset, origin=@moonknob.Origin::Preset)
  let with_cfg = match config {
    Some(c) =>
      chain.layer(@moonknob.Origin::Record("GlConfig"), (base, m, prov) => {
        let _ = base
        {
          fanouts: m.pick_list("fanouts", preset.fanouts, Some(c.fanouts)),
          max_padded_nodes: m.pick_traced(
            prov,
            "max_padded_nodes",
            preset.max_padded_nodes,
            @moonknob.Origin::Preset,
            Some(c.max_padded_nodes),
            @moonknob.Origin::Record("GlConfig"),
          ),
          max_padded_edges: m.pick_traced(
            prov,
            "max_padded_edges",
            preset.max_padded_edges,
            @moonknob.Origin::Preset,
            Some(c.max_padded_edges),
            @moonknob.Origin::Record("GlConfig"),
          ),
          pe_steps: m.pick_traced(
            prov,
            "pe_steps",
            preset.pe_steps,
            @moonknob.Origin::Preset,
            Some(c.pe_steps),
            @moonknob.Origin::Record("GlConfig"),
          ),
          neg_ratio: m.pick_traced(
            prov,
            "neg_ratio",
            preset.neg_ratio,
            @moonknob.Origin::Preset,
            Some(c.neg_ratio),
            @moonknob.Origin::Record("GlConfig"),
          ),
          seed: m.pick_traced(
            prov,
            "seed",
            preset.seed,
            @moonknob.Origin::Preset,
            Some(c.seed),
            @moonknob.Origin::Record("GlConfig"),
          ),
        }
      })
    None => chain
  }
  let (resolved, prov) = with_cfg
    .layer(@moonknob.Origin::here_flat("overrides"), (base, m, p) => {
      fanouts: m.pick_list("fanouts", base.fanouts, fanouts),
      max_padded_nodes: m.pick_traced(
        p,
        "max_padded_nodes",
        base.max_padded_nodes,
        @moonknob.Origin::Preset,
        max_padded_nodes,
        @moonknob.Origin::here_flat("max_padded_nodes"),
      ),
      max_padded_edges: m.pick_traced(
        p,
        "max_padded_edges",
        base.max_padded_edges,
        @moonknob.Origin::Preset,
        max_padded_edges,
        @moonknob.Origin::here_flat("max_padded_edges"),
      ),
      pe_steps: m.pick_traced(
        p,
        "pe_steps",
        base.pe_steps,
        @moonknob.Origin::Preset,
        pe_steps,
        @moonknob.Origin::here_flat("pe_steps"),
      ),
      neg_ratio: m.pick_traced(
        p,
        "neg_ratio",
        base.neg_ratio,
        @moonknob.Origin::Preset,
        neg_ratio,
        @moonknob.Origin::here_flat("neg_ratio"),
      ),
      seed: m.pick_traced(
        p,
        "seed",
        base.seed,
        @moonknob.Origin::Preset,
        seed,
        @moonknob.Origin::here_flat("seed"),
      ),
    })
    .settle(wins=@moonknob.Wins::Extra)
  if resolved.max_padded_nodes <= 0 || resolved.max_padded_edges < 0 {
    raise @jax_spec.InvalidArgument(
      "GlConfig: max_padded_nodes must be > 0 and max_padded_edges >= 0",
    )
  }
  (resolved, prov)
}
