///|
test "from_pgq extracts GraphData features and edges from moonpgq Store" {
  let g = @pgqmem.Store::new()
  let v0 = @moonpgq.Value::of_text("n0")
  let v1 = @moonpgq.Value::of_text("n1")
  let v2 = @moonpgq.Value::of_text("n2")
  ignore(
    g.add(v0, "Node", [
      ("f0", @moonpgq.Value::Double(1.0)),
      ("f1", @moonpgq.Value::Double(2.0)),
    ]),
  )
  ignore(
    g.add(v1, "Node", [
      ("f0", @moonpgq.Value::Double(3.0)),
      ("f1", @moonpgq.Value::Double(4.0)),
    ]),
  )
  ignore(
    g.add(v2, "Node", [
      ("f0", @moonpgq.Value::Double(5.0)),
      ("f1", @moonpgq.Value::Double(6.0)),
    ]),
  )
  ignore(g.connect(@moonpgq.Value::of_text("e0"), "LINK", v0, v1, []))
  ignore(g.connect(@moonpgq.Value::of_text("e1"), "LINK", v1, v2, []))
  let (gd, ids) = @data.from_pgq(g, ["f0", "f1"], label=Some("Node"))
  assert_eq(gd.num_nodes, 3)
  assert_eq(ids.length(), 3)
  assert_eq(gd.edge_src.length(), 2)
  assert_eq(gd.x.shape(), [3, 2])
  let xv = gd.x.to_doubles()
  assert_true((xv[0] - 1.0).abs() < 1.0e-12)
  assert_true((xv[3] - 4.0).abs() < 1.0e-12)
  let adj = gd.symmetric_norm_adj()
  assert_eq(adj.shape(), [3, 3])
}
