extends Node3D

# Physical dimensions of Kryptos S-screen (~11.2 ft tall, ~20 ft arc length, ~17.7 ft chord)
const CHORD_WIDTH: float = 5.40
const SCREEN_HEIGHT: float = 3.40
const LANGLEY_LAT_DEG: float = 38.95225

var s_amp: float = 0.85
var screen_yaw_deg: float = -22.0 # Courtyard axis rotation relative to E-W
var sun_az_deg: float = 67.5      # Compass bearing FROM which sun shines (0=N, 90=E, 180=S, 270=W)
var sun_el_deg: float = 18.0
var nhb_reflect_on: bool = false
var show_rays_on: bool = true
var annotated_tex_on: bool = true

var copper_mesh_inst: MeshInstance3D
var copper_mat: StandardMaterial3D
var tex_plain: Texture2D
var tex_annot: Texture2D

var sun_light: DirectionalLight3D
var nhb_light: DirectionalLight3D
var rays_mesh_inst: MeshInstance3D
var white_stone: MeshInstance3D
var cam_pivot: Node3D
var cam: Camera3D

var cam_yaw: float = 0.35
var cam_pitch: float = -0.38
var cam_dist: float = 7.4
var dragging_orbit: bool = false
var dragging_pan: bool = false

var lbl_readout: RichTextLabel
var sld_az: HSlider
var sld_el: HSlider
var sld_amp: HSlider
var sld_yaw: HSlider
var sld_hour: HSlider
var sld_doy: HSlider
var updating_ui: bool = false


func _ready() -> void:
	tex_plain = load("res://copper_cutout.png")
	tex_annot = load("res://copper_annotated.png")
	_setup_environment_and_courtyard()
	_setup_copper_screen()
	_setup_lights_and_camera()
	_setup_ui()
	_rebuild_all()


func _setup_environment_and_courtyard() -> void:
	var env := Environment.new()
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.18, 0.28, 0.45)
	sky_mat.sky_horizon_color = Color(0.55, 0.63, 0.74)
	sky_mat.ground_bottom_color = Color(0.14, 0.13, 0.12)
	sky_mat.ground_horizon_color = Color(0.32, 0.30, 0.28)
	sky.sky_material = sky_mat
	env.sky = sky
	env.background_mode = Environment.BG_SKY
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.32
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	# Courtyard paving ground
	var ground := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(26.0, 26.0)
	ground.mesh = pm
	var gmat := StandardMaterial3D.new()
	gmat.albedo_color = Color(0.76, 0.74, 0.70)
	gmat.roughness = 0.92
	ground.material_override = gmat
	add_child(ground)

	# Compass rose North marker (+Z = South, -Z = North, +X = East, -X = West)
	var north_arrow := MeshInstance3D.new()
	var nm := BoxMesh.new()
	nm.size = Vector3(0.12, 0.02, 2.2)
	north_arrow.mesh = nm
	north_arrow.position = Vector3(-4.2, 0.015, -3.2)
	var nmat := StandardMaterial3D.new()
	nmat.albedo_color = Color(0.85, 0.25, 0.22)
	north_arrow.material_override = nmat
	add_child(north_arrow)

	# Bubbling water pool near left (petrified wood) end
	var pool := MeshInstance3D.new()
	var cyl_p := CylinderMesh.new()
	cyl_p.top_radius = 1.15
	cyl_p.bottom_radius = 1.15
	cyl_p.height = 0.05
	pool.mesh = cyl_p
	pool.position = Vector3(-2.75, 0.025, 0.45)
	var pmat := StandardMaterial3D.new()
	pmat.albedo_color = Color(0.16, 0.36, 0.44)
	pmat.roughness = 0.15
	pmat.metallic = 0.25
	pool.material_override = pmat
	add_child(pool)

	# Petrified wood trunk supporting left end of copper scroll
	var wood := MeshInstance3D.new()
	var wm := CylinderMesh.new()
	wm.top_radius = 0.34
	wm.bottom_radius = 0.40
	wm.height = 3.85
	wood.mesh = wm
	wood.position = Vector3(-2.78, 1.85, 0.05)
	wood.rotation_degrees = Vector3(4.0, 0.0, -5.0)
	var wmat := StandardMaterial3D.new()
	wmat.albedo_color = Color(0.46, 0.26, 0.19)
	wmat.roughness = 0.88
	wood.material_override = wmat
	add_child(wood)

	# White quartz boulder near lower-left (K3/K4) base where Dunin & Wilson observed projected letters ("QS")
	white_stone = MeshInstance3D.new()
	var sm := BoxMesh.new()
	sm.size = Vector3(1.35, 0.58, 0.92)
	white_stone.mesh = sm
	white_stone.position = Vector3(-1.15, 0.29, 1.18)
	white_stone.rotation_degrees = Vector3(6.0, 14.0, -4.0)
	var smat := StandardMaterial3D.new()
	smat.albedo_color = Color(0.93, 0.92, 0.89)
	smat.roughness = 0.78
	white_stone.material_override = smat
	add_child(white_stone)

	# Layered red granite slab adjacent
	var red_stone := MeshInstance3D.new()
	var rsm := BoxMesh.new()
	rsm.size = Vector3(1.50, 0.36, 1.10)
	red_stone.mesh = rsm
	red_stone.position = Vector3(-2.10, 0.18, 1.45)
	red_stone.rotation_degrees = Vector3(0.0, -18.0, 2.0)
	var rmat := StandardMaterial3D.new()
	rmat.albedo_color = Color(0.60, 0.36, 0.30)
	rmat.roughness = 0.85
	red_stone.material_override = rmat
	add_child(red_stone)


func _setup_copper_screen() -> void:
	copper_mesh_inst = MeshInstance3D.new()
	copper_mat = StandardMaterial3D.new()
	copper_mat.albedo_texture = tex_annot
	copper_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	copper_mat.alpha_scissor_threshold = 0.45
	copper_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	copper_mat.metallic = 0.48
	copper_mat.roughness = 0.46
	copper_mesh_inst.material_override = copper_mat
	copper_mesh_inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_DOUBLE_SIDED
	add_child(copper_mesh_inst)

	rays_mesh_inst = MeshInstance3D.new()
	var rmat := StandardMaterial3D.new()
	rmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	rmat.vertex_color_use_as_albedo = true
	rays_mesh_inst.material_override = rmat
	rays_mesh_inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(rays_mesh_inst)


func _setup_lights_and_camera() -> void:
	sun_light = DirectionalLight3D.new()
	sun_light.shadow_enabled = true
	sun_light.light_energy = 2.1
	sun_light.light_color = Color(1.0, 0.96, 0.88)
	sun_light.directional_shadow_max_distance = 22.0
	sun_light.shadow_bias = 0.015
	sun_light.shadow_normal_bias = 0.8
	add_child(sun_light)

	nhb_light = DirectionalLight3D.new()
	nhb_light.shadow_enabled = true
	nhb_light.light_energy = 1.45
	nhb_light.light_color = Color(0.82, 0.92, 1.0)
	nhb_light.directional_shadow_max_distance = 22.0
	nhb_light.shadow_bias = 0.015
	nhb_light.visible = false
	add_child(nhb_light)

	cam_pivot = Node3D.new()
	cam_pivot.position = Vector3(0.0, 1.45, 0.2)
	add_child(cam_pivot)
	cam = Camera3D.new()
	cam.fov = 46.0
	cam_pivot.add_child(cam)
	_update_camera_transform()


func _local_s_pos(u: float, y: float) -> Vector3:
	var x := CHORD_WIDTH * (u - 0.5)
	# Physical chirality: left ciphertext lobe (u < 0.5) bulges toward +Z (front courtyard/pool/white stone),
	# right tableau lobe (u > 0.5) bulges toward -Z (convex from back).
	var z := s_amp * sin(TAU * (0.5 - u))
	return Vector3(x, y, z)


func _world_s_pos(u: float, y: float) -> Vector3:
	var p := _local_s_pos(u, y)
	return p.rotated(Vector3.UP, deg_to_rad(screen_yaw_deg))


func _cell_uv_y(is_left: bool, row1: int, col1: int, row_len: int) -> Vector2:
	var fc := float(col1 - 1) / float(maxi(row_len - 1, 1))
	# Right tableau is mirror-opposed across the central vertical seam (col L / Extra L at u=0.515, col 1 at u=0.980)
	var u := (0.02 + 0.465 * fc) if is_left else (0.515 + 0.465 * (1.0 - fc))
	var border_frac := 24.0 / 1408.0
	var usable := 1.0 - 2.0 * border_frac
	var v_norm := border_frac + (float(row1 - 1) + 0.5) / 28.0 * usable
	if is_left and row1 == 15 and (col1 == 4 or col1 == 5 or col1 == 7):
		v_norm -= (usable / 28.0) * 0.26
	var y := SCREEN_HEIGHT * (1.0 - v_norm)
	return Vector2(u, y)


func _build_s_curve_mesh() -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var segs := 180
	for i in range(segs):
		var u0 := float(i) / float(segs)
		var u1 := float(i + 1) / float(segs)
		var p00 := _local_s_pos(u0, 0.0)
		var p10 := _local_s_pos(u1, 0.0)
		var p01 := _local_s_pos(u0, SCREEN_HEIGHT)
		var p11 := _local_s_pos(u1, SCREEN_HEIGHT)

		var tang := (p10 - p00).normalized()
		var nrm := tang.cross(Vector3.UP).normalized()

		st.set_normal(nrm)
		st.set_uv(Vector2(u0, 0.0))
		st.add_vertex(p01)
		st.set_normal(nrm)
		st.set_uv(Vector2(u1, 0.0))
		st.add_vertex(p11)
		st.set_normal(nrm)
		st.set_uv(Vector2(u0, 1.0))
		st.add_vertex(p00)

		st.set_normal(nrm)
		st.set_uv(Vector2(u1, 0.0))
		st.add_vertex(p11)
		st.set_normal(nrm)
		st.set_uv(Vector2(u1, 1.0))
		st.add_vertex(p10)
		st.set_normal(nrm)
		st.set_uv(Vector2(u0, 1.0))
		st.add_vertex(p00)
	return st.commit()


func _sun_ray_dir_from_az_el(az_from_deg: float, el_deg: float) -> Vector3:
	# Compass azimuth `az_from_deg` (0=North=-Z, 90=East=+X, 180=South=+Z, 270=West=-X):
	# Vector pointing FROM sun TOWARD scene!
	var az := deg_to_rad(az_from_deg)
	var el := deg_to_rad(maxf(el_deg, 0.5))
	var from_sun := Vector3(sin(az) * cos(el), sin(el), -cos(az) * cos(el))
	return (-from_sun).normalized()


func _apply_langley_solar(day_of_year: float, solar_hour: float) -> void:
	# Standard astronomical solar position for Langley, VA (38.95225 N)
	var decl := deg_to_rad(23.44) * sin(TAU * (284.0 + day_of_year) / 365.0)
	var lat := deg_to_rad(LANGLEY_LAT_DEG)
	var hra := deg_to_rad(15.0 * (solar_hour - 12.0))
	var sin_el := sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(hra)
	var el := asin(clampf(sin_el, -1.0, 1.0))
	var cos_az: float = (sin(decl) - sin(lat) * sin(el)) / maxf(cos(lat) * cos(el), 1e-5)
	var az := acos(clampf(cos_az, -1.0, 1.0))
	if hra > 0.0:
		az = TAU - az
	sun_az_deg = rad_to_deg(az)
	sun_el_deg = maxf(rad_to_deg(el), 1.5)


func _rebuild_all() -> void:
	copper_mesh_inst.mesh = _build_s_curve_mesh()
	copper_mesh_inst.rotation_degrees = Vector3(0.0, screen_yaw_deg, 0.0)
	copper_mat.albedo_texture = tex_annot if annotated_tex_on else tex_plain

	var dir_primary := _sun_ray_dir_from_az_el(sun_az_deg, sun_el_deg)
	sun_light.look_at_from_position(-dir_primary * 10.0, Vector3.ZERO, Vector3.UP)

	# NHB glass facade stands east/northeast of courtyard (~normal facing WSW); specular reflection flips X/Z normal component
	nhb_light.visible = nhb_reflect_on
	var nhb_normal := Vector3(-0.88, 0.0, 0.47).normalized()
	var dir_refl := dir_primary.bounce(nhb_normal).normalized()
	if dir_refl.y > -0.04:
		dir_refl.y = -0.18
		dir_refl = dir_refl.normalized()
	nhb_light.look_at_from_position(-dir_refl * 10.0, Vector3.ZERO, Vector3.UP)

	_trace_and_update_rays(dir_refl if nhb_reflect_on else dir_primary)


func _trace_and_update_rays(active_ray_dir: Vector3) -> void:
	var im := ImmediateMesh.new()
	if show_rays_on:
		im.surface_begin(Mesh.PRIMITIVE_LINES)

	# 1. Always show the physical YAR(15,5) -> Extra L(15,32) registration sightline in crimson!
	var uv_yar := _cell_uv_y(true, 15, 5, SculptureData.CIPHER_PANEL_ROWS[14].length())
	var uv_exl := _cell_uv_y(false, 15, 32, SculptureData.TABLEAU_ROWS[14].length())
	var p_yar := _world_s_pos(uv_yar.x, uv_yar.y)
	var p_exl := _world_s_pos(uv_exl.x, uv_exl.y)
	if show_rays_on:
		im.surface_set_color(Color(1.0, 0.28, 0.42))
		im.surface_add_vertex(p_yar)
		im.surface_add_vertex(p_exl)

	# Also show IQLUSION K(2,25) -> UNDERGRUUND T(6,25) -> DESPARATLY(17,28) registration pins
	var uv_iq := _cell_uv_y(true, 2, 25, SculptureData.CIPHER_PANEL_ROWS[1].length())
	var uv_ug := _cell_uv_y(true, 6, 25, SculptureData.CIPHER_PANEL_ROWS[5].length())
	if show_rays_on:
		im.surface_set_color(Color(0.55, 1.0, 0.45))
		im.surface_add_vertex(_world_s_pos(uv_iq.x, uv_iq.y))
		im.surface_add_vertex(_world_s_pos(uv_ug.x, uv_ug.y))

	# 2. Trace active light ray through all 97 K4 cutouts!
	var inv_rot_dir := active_ray_dir.rotated(Vector3.UP, deg_to_rad(-screen_yaw_deg))
	var tab_hits: Array[String] = []
	var stone_hits: Array[String] = []
	var ground_order: Array[Dictionary] = []

	var k4_idx := 0
	for r1 in range(25, 29):
		var row_s: String = SculptureData.CIPHER_PANEL_ROWS[r1 - 1]
		var c_start := 28 if r1 == 25 else 1
		for c1 in range(c_start, row_s.length() + 1):
			var ch := row_s.substr(c1 - 1, 1)
			var uvy := _cell_uv_y(true, r1, c1, row_s.length())
			var p0_loc := _local_s_pos(uvy.x, uvy.y)
			var p0_w := _world_s_pos(uvy.x, uvy.y)

			var hit_end_w := p0_w + active_ray_dir * 8.0
			var hit_kind := "sky"

			# Check intersection with S-curve (self-occlusion or Tableau hit!) in local coords
			var best_t := 1e9
			var best_u := -1.0
			if abs(inv_rot_dir.x) > 1e-4 or abs(inv_rot_dir.z) > 1e-4:
				var prev_f := 0.0
				var has_prev := false
				var prev_u := 0.0
				for step in range(0, 241):
					var u_s := float(step) / 240.0
					if abs(u_s - uvy.x) < 0.012:
						has_prev = false
						continue
					var xs := CHORD_WIDTH * (u_s - 0.5)
					var zs := s_amp * sin(TAU * (0.5 - u_s))
					# Solve ray distance in XZ plane
					var f_val := (xs - p0_loc.x) * inv_rot_dir.z - (zs - p0_loc.z) * inv_rot_dir.x
					if has_prev and prev_f * f_val <= 0.0:
						var frac: float = absf(prev_f) / maxf(absf(prev_f - f_val), 1e-7)
						var u_hit: float = lerpf(prev_u, u_s, frac)
						var xh: float = CHORD_WIDTH * (u_hit - 0.5)
						var zh: float = s_amp * sin(TAU * (0.5 - u_hit))
						var t_cand: float = ((xh - p0_loc.x) * inv_rot_dir.x + (zh - p0_loc.z) * inv_rot_dir.z) / maxf(inv_rot_dir.x * inv_rot_dir.x + inv_rot_dir.z * inv_rot_dir.z, 1e-7)
						var yh: float = p0_loc.y + t_cand * inv_rot_dir.y
						if t_cand > 0.04 and t_cand < best_t and yh >= 0.0 and yh <= SCREEN_HEIGHT:
							best_t = t_cand
							best_u = u_hit
					prev_f = f_val
					prev_u = u_s
					has_prev = true

			if best_u >= 0.0:
				var ph_loc := p0_loc + inv_rot_dir * best_t
				hit_end_w = ph_loc.rotated(Vector3.UP, deg_to_rad(screen_yaw_deg))
				if best_u >= 0.515 and best_u <= 0.98:
					hit_kind = "tableau"
					var border_f := 24.0 / 1408.0
					var usable_f := 1.0 - 2.0 * border_f
					var v_hit := 1.0 - ph_loc.y / SCREEN_HEIGHT
					var tab_row := clampi(int(floor(((v_hit - border_f) / usable_f) * 28.0)) + 1, 1, 28)
					var tab_s: String = SculptureData.TABLEAU_ROWS[tab_row - 1]
					var fc_hit := 1.0 - ((best_u - 0.515) / 0.465)
					var tab_col := clampi(int(round(fc_hit * float(tab_s.length() - 1))) + 1, 1, tab_s.length())
					var tab_ch := tab_s.substr(tab_col - 1, 1)
					tab_hits.append("#%02d %s -> 表(%02d,%02d)='%s'" % [k4_idx + 1, ch, tab_row, tab_col, tab_ch])
				else:
					hit_kind = "self_left"
			else:
				# Check White Stone bounding box approximation & ground plane y = 0
				var ws_hit := false
				if active_ray_dir.y < -1e-4:
					var t_ws := (white_stone.position.y + 0.28 - p0_w.y) / active_ray_dir.y
					if t_ws > 0.05:
						var pw := p0_w + active_ray_dir * t_ws
						var d_ws := pw - white_stone.position
						if abs(d_ws.x) < 0.72 and abs(d_ws.z) < 0.52:
							ws_hit = true
							hit_kind = "white_stone"
							hit_end_w = pw
							stone_hits.append("#%02d:%s" % [k4_idx + 1, ch])
				if not ws_hit and active_ray_dir.y < -1e-4:
					var tg := -p0_w.y / active_ray_dir.y
					if tg > 0.0:
						hit_kind = "ground"
						hit_end_w = p0_w + active_ray_dir * tg
						ground_order.append({"idx": k4_idx + 1, "ch": ch, "x": hit_end_w.x, "z": hit_end_w.z})

			var is_ene := k4_idx >= 21 and k4_idx < 34
			var is_bc := k4_idx >= 63 and k4_idx < 74
			if show_rays_on and (is_ene or is_bc or hit_kind == "tableau" or hit_kind == "white_stone"):
				var rc := Color(0.25, 0.85, 1.0, 0.7) if is_ene else (Color(1.0, 0.82, 0.28, 0.7) if is_bc else Color(1.0, 0.92, 0.68, 0.45))
				if hit_kind == "tableau":
					rc = Color(1.0, 0.48, 0.92)
				im.surface_set_color(rc)
				im.surface_add_vertex(p0_w)
				im.surface_add_vertex(hit_end_w)

			k4_idx += 1

	if show_rays_on:
		im.surface_end()
	rays_mesh_inst.mesh = im

	ground_order.sort_custom(func(a, b): return a["x"] < b["x"])
	var g_str := ""
	for i in range(mini(ground_order.size(), 28)):
		g_str += ground_order[i]["ch"]

	var yar_dir := (p_exl - p_yar).normalized()
	var yar_az := fposmod(rad_to_deg(atan2(-yar_dir.x, yar_dir.z)), 360.0)
	var mode_lbl := "NHB窓ガラス反射光" if nhb_reflect_on else "直射太陽光"
	var preview_tab := ", ".join(tab_hits.slice(0, 10)) if tab_hits.size() > 0 else "なし"
	var preview_ws := " ".join(stone_hits) if stone_hits.size() > 0 else "なし"

	if lbl_readout != null:
		lbl_readout.text = (
			"[b]光源:[/b] %s (方位 %.1f°, 仰角 %.1f°)  |  [b]S字振幅:[/b] %.2fm  |  [b]設置角:[/b] %.1f°\n" % [mode_lbl, sun_az_deg, sun_el_deg, s_amp, screen_yaw_deg]
			+ "[color=#ff6b88][b]YAR(15,5)→余分なL(15,32) 貫通方位角:[/b] %.1f°[/color]  |  " % yar_az
			+ "[color=#f59e0b][b]白い石へのK4投影像 (%d字):[/b] %s[/color]\n" % [stone_hits.size(), preview_ws]
			+ "[color=#f472b6][b]K4切り抜き→右タブロー直接照射 (%d/97字):[/b] %s[/color]\n" % [tab_hits.size(), preview_tab]
			+ "[color=#93c5fd][b]地面到達K4光スポット (西→東順 先頭28字):[/b] %s[/color]" % (g_str if g_str != "" else "なし")
		)


func _update_camera_transform() -> void:
	var cp := cos(cam_pitch)
	var offset := Vector3(sin(cam_yaw) * cp, -sin(cam_pitch), cos(cam_yaw) * cp) * cam_dist
	cam.global_position = cam_pivot.global_position + offset
	cam.look_at(cam_pivot.global_position, Vector3.UP)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			dragging_orbit = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_RIGHT or mb.button_index == MOUSE_BUTTON_MIDDLE:
			dragging_pan = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			cam_dist = clampf(cam_dist * 0.90, 1.4, 20.0)
			_update_camera_transform()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			cam_dist = clampf(cam_dist * 1.11, 1.4, 20.0)
			_update_camera_transform()
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if dragging_orbit:
			cam_yaw -= mm.relative.x * 0.006
			cam_pitch = clampf(cam_pitch - mm.relative.y * 0.006, -1.48, 0.05)
			_update_camera_transform()
		elif dragging_pan:
			var right := cam.global_transform.basis.x
			var up := cam.global_transform.basis.y
			cam_pivot.global_position += (-right * mm.relative.x + up * mm.relative.y) * (cam_dist * 0.0015)
			_update_camera_transform()


func _setup_ui() -> void:
	var cl := CanvasLayer.new()
	add_child(cl)

	var panel := PanelContainer.new()
	panel.position = Vector2(14, 14)
	panel.custom_minimum_size = Vector2(410, 0)
	cl.add_child(panel)

	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 6)
	panel.add_child(vb)

	var title := Label.new()
	title.text = "Kryptos K4 — 3D S字銅板・光線＆影シミュレータ"
	vb.add_child(title)

	# Presets row 1
	var hb1 := HBoxContainer.new()
	vb.add_child(hb1)
	_add_btn(hb1, "ENE 67.5°低仰角", func():
		nhb_reflect_on = false
		_set_sliders(67.5, 16.0, s_amp, screen_yaw_deg)
	)
	_add_btn(hb1, "YAR→余分L貫通", func():
		var uv_yar := _cell_uv_y(true, 15, 5, SculptureData.CIPHER_PANEL_ROWS[14].length())
		var uv_exl := _cell_uv_y(false, 15, 32, SculptureData.TABLEAU_ROWS[14].length())
		var d := (_world_s_pos(uv_exl.x, uv_exl.y) - _world_s_pos(uv_yar.x, uv_yar.y)).normalized()
		var az_from := fposmod(rad_to_deg(atan2(-d.x, d.z)), 360.0)
		nhb_reflect_on = false
		_set_sliders(az_from, 6.0, s_amp, screen_yaw_deg)
	)
	_add_btn(hb1, "10/18午後+窓反射", func():
		nhb_reflect_on = true
		_apply_langley_solar(291.0, 16.25)
		_set_sliders(sun_az_deg, sun_el_deg, s_amp, screen_yaw_deg)
	)

	var hb2 := HBoxContainer.new()
	vb.add_child(hb2)
	_add_btn(hb2, "1990/11/3除幕式", func():
		nhb_reflect_on = false
		_apply_langley_solar(307.0, 10.5)
		_set_sliders(sun_az_deg, sun_el_deg, s_amp, screen_yaw_deg)
	)
	_add_btn(hb2, "K4→表 照射角", func():
		nhb_reflect_on = false
		var az_from := fposmod(270.0 - screen_yaw_deg - 16.0, 360.0)
		_set_sliders(az_from, 11.0, s_amp, screen_yaw_deg)
	)
	_add_btn(hb2, "白い石ズーム", func():
		cam_pivot.global_position = white_stone.global_position
		cam_dist = 2.6
		cam_yaw = 0.25
		cam_pitch = -0.55
		_update_camera_transform()
	)

	sld_az = _add_slider(vb, "太陽方位 Azimuth (0=北,90=東)", 0.0, 360.0, sun_az_deg, func(v):
		if not updating_ui:
			sun_az_deg = v
			_rebuild_all()
	)
	sld_el = _add_slider(vb, "太陽仰角 Elevation (°)", 1.0, 82.0, sun_el_deg, func(v):
		if not updating_ui:
			sun_el_deg = v
			_rebuild_all()
	)
	sld_doy = _add_slider(vb, "Langley暦日 (1..365)", 1.0, 365.0, 307.0, func(v):
		if not updating_ui:
			_apply_langley_solar(v, sld_hour.value)
			_set_sliders(sun_az_deg, sun_el_deg, s_amp, screen_yaw_deg)
	)
	sld_hour = _add_slider(vb, "太陽時 Solar Hour (6..18h)", 6.0, 18.5, 10.5, func(v):
		if not updating_ui:
			_apply_langley_solar(sld_doy.value, v)
			_set_sliders(sun_az_deg, sun_el_deg, s_amp, screen_yaw_deg)
	)
	sld_amp = _add_slider(vb, "S字曲面の奥行き振幅 (m)", 0.0, 1.35, s_amp, func(v):
		if not updating_ui:
			s_amp = v
			_rebuild_all()
	)
	sld_yaw = _add_slider(vb, "中庭での彫刻設置ヨー角 (°)", -90.0, 90.0, screen_yaw_deg, func(v):
		if not updating_ui:
			screen_yaw_deg = v
			_rebuild_all()
	)

	var hb3 := HBoxContainer.new()
	vb.add_child(hb3)
	var cb_nhb := CheckBox.new()
	cb_nhb.text = "NHB窓反射"
	cb_nhb.button_pressed = nhb_reflect_on
	cb_nhb.toggled.connect(func(on):
		nhb_reflect_on = on
		_rebuild_all()
	)
	hb3.add_child(cb_nhb)

	var cb_ray := CheckBox.new()
	cb_ray.text = "3D光線表示"
	cb_ray.button_pressed = show_rays_on
	cb_ray.toggled.connect(func(on):
		show_rays_on = on
		_rebuild_all()
	)
	hb3.add_child(cb_ray)

	var cb_ann := CheckBox.new()
	cb_ann.text = "目印・公開語枠"
	cb_ann.button_pressed = annotated_tex_on
	cb_ann.toggled.connect(func(on):
		annotated_tex_on = on
		_rebuild_all()
	)
	hb3.add_child(cb_ann)

	# Bottom telemetry bar
	var bot := PanelContainer.new()
	bot.position = Vector2(14, 790)
	bot.custom_minimum_size = Vector2(1500, 112)
	cl.add_child(bot)
	lbl_readout = RichTextLabel.new()
	lbl_readout.bbcode_enabled = true
	lbl_readout.fit_content = true
	bot.add_child(lbl_readout)


func _set_sliders(az: float, el: float, amp: float, yaw: float) -> void:
	updating_ui = true
	sun_az_deg = az
	sun_el_deg = el
	s_amp = amp
	screen_yaw_deg = yaw
	sld_az.value = az
	sld_el.value = el
	sld_amp.value = amp
	sld_yaw.value = yaw
	updating_ui = false
	_rebuild_all()


func _add_btn(parent: Container, txt: String, cb: Callable) -> void:
	var b := Button.new()
	b.text = txt
	b.pressed.connect(cb)
	parent.add_child(b)


func _add_slider(parent: Container, label_txt: String, mn: float, mx: float, val: float, cb: Callable) -> HSlider:
	var l := Label.new()
	l.text = label_txt
	parent.add_child(l)
	var s := HSlider.new()
	s.min_value = mn
	s.max_value = mx
	s.step = 0.1
	s.value = val
	s.value_changed.connect(cb)
	parent.add_child(s)
	return s
