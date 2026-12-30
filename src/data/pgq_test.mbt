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
  let (gd, ids) = @data.from_pgq(g, ["f0", "f1"], label="Node")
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

///|
test "from_pgq_hetero exports multiple node labels and edge relations" {
  let g = @pgqmem.Store::new()
  let u0 = @moonpgq.Value::of_text("u0")
  let u1 = @moonpgq.Value::of_text("u1")
  let i0 = @moonpgq.Value::of_text("i0")
  ignore(g.add(u0, "User", [("age", @moonpgq.Value::Double(20.0))]))
  ignore(g.add(u1, "User", [("age", @moonpgq.Value::Double(30.0))]))
  ignore(g.add(i0, "Item", [("price", @moonpgq.Value::Double(9.5))]))
  ignore(g.connect(@moonpgq.Value::of_text("e0"), "FOLLOWS", u0, u1, []))
  ignore(g.connect(@moonpgq.Value::of_text("e1"), "BOUGHT", u0, i0, []))
  let feats : Map[String, Array[String]] = Map([
    ("User", ["age"]),
    ("Item", ["price"]),
  ])
  let (hg, ids) = @data.from_pgq_hetero(g, feats)
  assert_eq(hg.node_types(), ["Item", "User"])
  assert_eq(hg.edge_type_names(), ["User:BOUGHT:Item", "User:FOLLOWS:User"])
  assert_eq(ids["User"].length(), 2)
  assert_eq(ids["Item"].length(), 1)
  assert_eq(hg.node_feats["User"].shape(), [2, 1])
  assert_eq(hg.node_feats["Item"].shape(), [1, 1])
  let (src_b, dst_b) = hg.edge_types["User:BOUGHT:Item"]
  assert_eq(src_b.length(), 1)
  assert_eq(dst_b.length(), 1)
  // Filtered edge labels
  let (hg2, _) = @data.from_pgq_hetero(g, feats, edge_labels=["BOUGHT"])
  assert_eq(hg2.edge_type_names(), ["User:BOUGHT:Item"])
}
