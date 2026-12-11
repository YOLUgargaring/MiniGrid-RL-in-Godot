extends Control
## Draws the coordinate grid supplied by MiniGrid. Both arrays are indexed [x][y].

const UNSEEN := 0
const WALL := 2
const DOOR := 4
const KEY := 5
const GOAL := 8
const OPEN := 0
const LOCKED := 2

const FLOOR_COLOR := Color("#1c2d3f")
const WALL_COLOR := Color("#3c526b")
const UNKNOWN_COLOR := Color("#101b28")
const PATH_COLOR := Color("#539cae")
const ROBOT_COLOR := Color("#72ebd0")
const KEY_COLOR := Color("#ffd477")
const DOOR_COLOR := Color("#ce9760")
const GOAL_COLOR := Color("#80d89d")

@export var local_view := false

var _tiles: Array = []
var _path: Array = []
var _display_position := Vector2.ZERO
var _direction := 0
var _motion: Tween


func show_state(state: Dictionary, animate: bool) -> void:
	var agent: Dictionary = state["agent"]
	var target: Vector2
	if local_view:
		_tiles = state["observation"]["image"]
		target = Vector2(float(_tiles.size() / 2.0 - 0.5), float(_tiles[0].size() - 1))
		_direction = 3
	else:
		_tiles = state["grid"]
		_path = state["path"]
		target = _point(agent["position"])
		_direction = int(agent["direction"])

	if _motion:
		_motion.kill()
	if animate and not local_view and target != _display_position:
		_motion = create_tween().set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_OUT)
		_motion.tween_method(_set_display_position, _display_position, target, 0.12)
	else:
		_set_display_position(target)


func _set_display_position(position: Vector2) -> void:
	_display_position = position
	queue_redraw()


func _point(coordinates: Array) -> Vector2:
	return Vector2(float(coordinates[0]), float(coordinates[1]))


func _draw() -> void:
	if _tiles.is_empty():
		return
	var columns := _tiles.size()
	var rows: int = _tiles[0].size()
	var margin := 7.0 if local_view else 34.0
	var stride := floorf(minf((size.x - margin) / columns, (size.y - margin) / rows))
	if stride < 6.0:
		return
	var extent := Vector2(columns, rows) * stride
	var origin := (size - extent) / 2.0
	if not local_view:
		origin += Vector2(7, 7)
	draw_rect(Rect2(origin - Vector2.ONE * 2.0, extent + Vector2.ONE * 4.0), Color("#0d1722"))

	for x in range(columns):
		for y in range(rows):
			var bounds := Rect2(origin + Vector2(x, y) * stride, Vector2.ONE * stride).grow(-1.2)
			_draw_tile(bounds, _tiles[x][y])

	if not local_view:
		_draw_coordinates(origin, stride, columns, rows)
		_draw_path(origin, stride)
	_draw_agent(origin + (_display_position + Vector2.ONE * 0.5) * stride, stride)


func _draw_tile(bounds: Rect2, encoded: Array) -> void:
	var kind := int(encoded[0])
	var middle := bounds.get_center()
	var unit := bounds.size.x
	match kind:
		UNSEEN:
			draw_rect(bounds, UNKNOWN_COLOR)
			draw_circle(middle, maxf(1.0, unit * 0.032), Color("#26384a"))
		WALL:
			draw_rect(bounds, WALL_COLOR)
			draw_rect(bounds.grow(-unit * 0.13), Color("#475e77"), false, 1.0)
		DOOR:
			draw_rect(bounds, FLOOR_COLOR)
			_draw_door(middle, unit, int(encoded[2]))
		KEY:
			draw_rect(bounds, FLOOR_COLOR)
			_draw_key(middle, unit)
		GOAL:
			draw_rect(bounds, Color("#244638"))
			var radius := unit * 0.28
			draw_colored_polygon(PackedVector2Array([
				middle + Vector2(0, -radius), middle + Vector2(radius, 0),
				middle + Vector2(0, radius), middle + Vector2(-radius, 0),
			]), GOAL_COLOR)
			draw_circle(middle, radius * 0.28, Color("#244638"))
		_:
			draw_rect(bounds, FLOOR_COLOR)
			draw_circle(middle, maxf(1.0, unit * 0.023), Color("#30455a"))


func _draw_door(middle: Vector2, unit: float, state: int) -> void:
	var frame := Rect2(middle - Vector2(0.26, 0.34) * unit, Vector2(0.52, 0.68) * unit)
	if state == OPEN:
		draw_rect(frame, DOOR_COLOR, false, maxf(1.3, unit * 0.035))
		draw_line(frame.position, frame.position + Vector2(0, frame.size.y), DOOR_COLOR, unit * 0.12)
		return
	draw_rect(frame, Color("#745238"))
	draw_rect(frame, DOOR_COLOR, false, maxf(1.3, unit * 0.04))
	if state == LOCKED:
		draw_arc(middle - Vector2(0, unit * 0.03), unit * 0.085, PI, TAU, 12, KEY_COLOR, 1.7, true)
		draw_rect(Rect2(middle - Vector2(0.10, 0.03) * unit, Vector2(0.20, 0.17) * unit), KEY_COLOR)
	else:
		draw_circle(middle + Vector2(unit * 0.12, 0), unit * 0.045, KEY_COLOR)


func _draw_key(middle: Vector2, unit: float) -> void:
	var ring := middle - Vector2(unit * 0.14, 0)
	var width := maxf(1.4, unit * 0.053)
	draw_arc(ring, unit * 0.105, 0, TAU, 20, KEY_COLOR, width, true)
	draw_line(ring + Vector2(unit * 0.10, 0), middle + Vector2(unit * 0.24, 0), KEY_COLOR, width, true)
	draw_line(middle + Vector2(unit * 0.17, 0), middle + Vector2(unit * 0.17, unit * 0.13), KEY_COLOR, width, true)


func _draw_coordinates(origin: Vector2, stride: float, columns: int, rows: int) -> void:
	var font := get_theme_default_font()
	var ink := Color("#9dafc3")
	for x in range(columns):
		var position := origin + Vector2((x + 0.5) * stride - 4.0, -7.0)
		draw_string(font, position, str(x), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, ink)
	for y in range(rows):
		var position := origin + Vector2(-19.0, (y + 0.5) * stride + 5.0)
		draw_string(font, position, str(y), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, ink)


func _draw_path(origin: Vector2, stride: float) -> void:
	if _path.size() < 2:
		return
	var centers := PackedVector2Array()
	for cell in _path:
		centers.append(origin + (_point(cell) + Vector2.ONE * 0.5) * stride)
	draw_polyline(centers, PATH_COLOR, maxf(2.0, stride * 0.045), true)
	for center in centers:
		draw_circle(center, stride * 0.063, PATH_COLOR, true, -1.0, true)


func _draw_agent(center: Vector2, unit: float) -> void:
	# The lower center observation cell can contain the carried key. Keep it visible.
	if local_view and int(_tiles[int(_display_position.x)][int(_display_position.y)][0]) == KEY:
		draw_rect(Rect2(center - Vector2.ONE * unit * 0.44, Vector2.ONE * unit * 0.88), ROBOT_COLOR, false, 2.0)
		return
	var forward := Vector2.RIGHT.rotated(_direction * PI / 2.0)
	var side := forward.orthogonal()
	draw_circle(center, unit * 0.36, Color("#194b49"))
	draw_circle(center, unit * 0.27, ROBOT_COLOR, true, -1.0, true)
	draw_colored_polygon(PackedVector2Array([
		center + forward * unit * 0.17,
		center - (forward + side) * unit * 0.11,
		center - (forward - side) * unit * 0.11,
	]), Color("#123139"))
