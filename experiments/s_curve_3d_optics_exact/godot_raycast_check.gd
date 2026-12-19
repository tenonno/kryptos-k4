extends SceneTree

# Headless Godot 4.7 3D Triangle-Mesh Physics Raycast Cross-Check for H283.
# Builds a high-resolution 3D S-curve trimesh (ConcavePolygonShape3D with backface_collision=true)
# inside Godot 4.7's 3D PhysicsServer3D and casts actual 3D physics rays across sample configurations
# so our Python/Rust analytical 3D ray-tracer is verified against Godot's native 3D engine.

const CHORD_WIDTH: float = 5.40
const SCREEN_HEIGHT: float = 3.40
const SEGS: int = 720

var frame_count: int = 0
var root_node: Node3D
var static_body: StaticBody3D
var col_shape: CollisionShape3D


func _s_pos(curve_kind: String, param_a: float, u: float, y: float) -> Vector3:
	if curve_kind == "sine":
		return Vector3(CHORD_WIDTH * (u - 0.5), y, param_a * sin(TAU * (0.5 - u)))
	elif curve_kind == "two_arc_90":
		# Symmetric isometric two-arc circular S-curve with Theta_L = Theta_R = 90 deg (PI/2)
		# Half-sheet arc length S = 0.5 * 6.10 = 3.05 m -> R = S / (PI/2)
		var half_arc := 3.05
		var theta := PI * 0.5
		var r := half_arc / theta
		# Seam at (0, 0) with tangent angle -theta/2 relative to chord
		if u <= 0.5:
			# u in [0, 0.5]: alpha goes from -theta/2 (u=0) to +theta/2 (u=0.5)
			var t_frac := u / 0.5
			var alpha := -0.5 * theta + t_frac * theta
			# Rotate so endpoints u=0, u=0.5, u=1 lie on z=0 chord!
			var x_raw := r * (sin(alpha) - sin(0.5 * theta))
			var z_raw := r * (cos(alpha) - cos(0.5 * theta))
			return Vector3(x_raw, y, z_raw)
		else:
			var t_frac := (u - 0.5) / 0.5
			var alpha := 0.5 * theta - t_frac * theta
			var x_raw := r * (sin(0.5 * theta) - sin(alpha))
			var z_raw := -r * (cos(alpha) - cos(0.5 * theta))
			return Vector3(x_raw, y, z_raw)
	return Vector3.ZERO


func _cell_uv_y(is_left: bool, row1: int, col1: int, row_len: int) -> Vector2:
	var fc := float(col1 - 1) / float(maxi(row_len - 1, 1))
	var u := (0.02 + 0.465 * fc) if is_left else (0.515 + 0.465 * (1.0 - fc))
	var y := SCREEN_HEIGHT * (1.0 - (float(row1) - 0.5) / 28.0)
	if is_left and row1 == 15 and (col1 == 4 or col1 == 5 or col1 == 7):
		y += (SCREEN_HEIGHT / 28.0) * 0.26
	return Vector2(u, y)


func _build_trimesh(curve_kind: String, param_a: float) -> ConcavePolygonShape3D:
	var faces := PackedVector3Array()
	for i in range(SEGS):
		var u0 := float(i) / float(SEGS)
		var u1 := float(i + 1) / float(SEGS)
		var p00 := _s_pos(curve_kind, param_a, u0, 0.0)
		var p10 := _s_pos(curve_kind, param_a, u1, 0.0)
		var p01 := _s_pos(curve_kind, param_a, u0, SCREEN_HEIGHT)
		var p11 := _s_pos(curve_kind, param_a, u1, SCREEN_HEIGHT)
		faces.append(p01)
		faces.append(p11)
		faces.append(p00)
		faces.append(p11)
		faces.append(p10)
		faces.append(p00)
	var shape := ConcavePolygonShape3D.new()
	shape.backface_collision = true
	shape.set_faces(faces)
	return shape


func _init() -> void:
	root_node = Node3D.new()
	root.add_child(root_node)
	static_body = StaticBody3D.new()
	root_node.add_child(static_body)
	col_shape = CollisionShape3D.new()
	col_shape.shape = _build_trimesh("sine", 0.85)
	static_body.add_child(col_shape)


func _physics_process(_delta: float) -> bool:
	frame_count += 1
	if frame_count < 3:
		return false

	var space_state := root_node.get_world_3d().direct_space_state
	var out_cases: Array[Dictionary] = []

	# Test 1: Y/A/R (15, 4/5/7) -> Extra L (15, 32) -> 3rd hit on Right Tableau on sine S-curve (amp=0.85)
	var uv_exl := _cell_uv_y(false, 15, 32, SculptureData.TABLEAU_ROWS[14].length())
	var p_exl := _s_pos("sine", 0.85, uv_exl.x, uv_exl.y)
	for col_yar in [4, 5, 7]:
		var uv_y := _cell_uv_y(true, 15, col_yar, SculptureData.CIPHER_PANEL_ROWS[14].length())
		var p_y := _s_pos("sine", 0.85, uv_y.x, uv_y.y)
		var dir := (p_exl - p_y).normalized()
		# First hit starting 2cm past YAR should be Extra L (u ~ 0.515)!
		var q1 := PhysicsRayQueryParameters3D.create(p_y + dir * 0.03, p_y + dir * 12.0)
		q1.hit_back_faces = true
		var h1 := space_state.intersect_ray(q1)
		var hit1_pos: Vector3 = h1["position"] if not h1.is_empty() else Vector3.ZERO
		# Second hit starting 3cm past Extra L should be the 3rd intersection inside concave Right Tableau!
		var q2 := PhysicsRayQueryParameters3D.create(hit1_pos + dir * 0.03, hit1_pos + dir * 12.0)
		q2.hit_back_faces = true
		var h2 := space_state.intersect_ray(q2)
		var hit2_pos: Vector3 = h2["position"] if not h2.is_empty() else Vector3.ZERO
		out_cases.append({
			"kind": "gunsight_yar_extral",
			"yar_col": col_yar,
			"hit1_x": hit1_pos.x,
			"hit1_y": hit1_pos.y,
			"hit1_z": hit1_pos.z,
			"hit2_x": hit2_pos.x,
			"hit2_y": hit2_pos.y,
			"hit2_z": hit2_pos.z,
		})

	# Test 2: Trace all 97 K4 cutouts along 3 distinct 3D ray directions on sine(0.85)
	var ray_dirs: Array[Vector3] = [
		Vector3(1.0, -0.05, -0.22).normalized(),
		Vector3(1.0, 0.08, -0.35).normalized(),
		Vector3(-0.65, -0.10, 0.75).normalized(),
	]
	for r_i in range(ray_dirs.size()):
		var d := ray_dirs[r_i]
		var k4_hits: Array[Dictionary] = []
		var k4_idx := 0
		for r1 in range(25, 29):
			var row_s: String = SculptureData.CIPHER_PANEL_ROWS[r1 - 1]
			var c_start := 28 if r1 == 25 else 1
			for c1 in range(c_start, row_s.length() + 1):
				var uvy := _cell_uv_y(true, r1, c1, row_s.length())
				var p0 := _s_pos("sine", 0.85, uvy.x, uvy.y)
				var q := PhysicsRayQueryParameters3D.create(p0 + d * 0.025, p0 + d * 15.0)
				q.hit_back_faces = true
				var h := space_state.intersect_ray(q)
				if h.is_empty():
					k4_hits.append({"k4_idx": k4_idx, "hit": false})
				else:
					var hp: Vector3 = h["position"]
					k4_hits.append({"k4_idx": k4_idx, "hit": true, "x": hp.x, "y": hp.y, "z": hp.z})
				k4_idx += 1
		out_cases.append({
			"kind": "k4_batch_sine_085",
			"ray_id": r_i,
			"dx": d.x,
			"dy": d.y,
			"dz": d.z,
			"hits": k4_hits,
		})

	var out_path := ""
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_path = arg.substr(6)
	if out_path != "":
		var f := FileAccess.open(out_path, FileAccess.WRITE)
		f.store_string(JSON.stringify({"segs": SEGS, "cases": out_cases}, "  "))
		f.close()
		print("WROTE_GODOT_RAYCAST_JSON: ", out_path)

	quit(0)
	return true
