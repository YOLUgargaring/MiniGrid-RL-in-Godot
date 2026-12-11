extends Control

const GridView = preload("res://grid_view.gd")
const MAP_NAMES := {
	"MiniGrid-Empty-5x5-v0": "Empty · 5×5",
	"MiniGrid-Empty-Random-6x6-v0": "Empty 随机起点 · 6×6",
	"MiniGrid-DoorKey-5x5-v0": "DoorKey · 5×5",
	"MiniGrid-DoorKey-6x6-v0": "DoorKey · 6×6",
}
const ACTION_NAMES := ["左转", "右转", "前进", "拾取", "放下", "交互", "无操作"]
const DOOR_NAMES := {"open": "已开门", "closed": "门已关闭", "locked": "门已锁定"}
const MAX_SEED := 4294967295

@onready var world_view: GridView = %WorldView
@onready var local_view: GridView = %LocalView
@onready var map_select: OptionButton = %MapSelect
@onready var policy_select: OptionButton = %PolicySelect
@onready var seed_input: LineEdit = %SeedInput
@onready var speed_select: OptionButton = %SpeedSelect
@onready var request: HTTPRequest = $Request
@onready var playback: Timer = $Playback
@onready var retry: Button = %Retry
@onready var reset_button: Button = %Reset
@onready var step_button: Button = %Step
@onready var auto_button: Button = %Auto

var _url := "http://127.0.0.1:8765"
var _state: Dictionary = {}
var _pending := ""
var _connected := false
var _playing := false


func _ready() -> void:
	var port := OS.get_environment("MINDGRID_PORT").to_int()
	if port >= 1 and port <= 65535:
		_url = "http://127.0.0.1:%d" % port
	for speed in [2, 5, 10]:
		speed_select.add_item("%d 步/秒" % speed, speed)
	speed_select.select(1)
	_speed_changed(1)

	request.request_completed.connect(_request_completed)
	playback.timeout.connect(_step)
	map_select.item_selected.connect(_map_changed)
	policy_select.item_selected.connect(_policy_changed)
	seed_input.text_submitted.connect(_seed_submitted)
	speed_select.item_selected.connect(_speed_changed)
	retry.pressed.connect(_connect_to_python)
	reset_button.pressed.connect(_reset)
	step_button.pressed.connect(_step)
	auto_button.pressed.connect(_toggle_playback)
	_connect_to_python()


func _connect_to_python() -> void:
	%Connection.text = "连接 Python…"
	%Notice.text = ""
	_send("state")


func _map_changed(index: int) -> void:
	var env_id := str(map_select.get_item_metadata(index))
	_show_policies(env_id, str(_state["policy"]))
	_reset()


func _policy_changed(_index: int) -> void:
	_reset()


func _seed_submitted(_text: String) -> void:
	if not reset_button.disabled:
		_reset()


func _reset() -> void:
	if reset_button.disabled:
		return
	var seed := seed_input.text.strip_edges()
	if seed.length() > 10 or not seed.is_valid_int() or seed.to_int() < 0 or seed.to_int() > MAX_SEED:
		%Notice.text = "请输入 0 至 %d 的整数种子。" % MAX_SEED
		_sync_selections()
		seed_input.grab_focus()
		return
	_set_playing(false)
	_send("reset", {
		"revision": _state["revision"],
		"environment": map_select.get_item_metadata(map_select.selected),
		"policy": policy_select.get_item_metadata(policy_select.selected),
		"seed": seed.to_int(),
	})


func _step() -> void:
	if _can_step():
		_send("step", {"revision": _state["revision"]})


func _toggle_playback() -> void:
	if _playing:
		_set_playing(false)
	elif _can_step():
		_set_playing(true)
		_step()


func _speed_changed(index: int) -> void:
	playback.wait_time = 1.0 / float(speed_select.get_item_id(index))
	if _playing:
		playback.start()


func _set_playing(value: bool) -> void:
	_playing = value
	if value:
		playback.start()
	else:
		playback.stop()
	_refresh_controls()


func _send(operation: String, payload: Dictionary = {}) -> void:
	_pending = operation
	_refresh_controls()
	%Notice.text = ""
	var error: Error
	if operation == "state":
		error = request.request(_url + "/api/state")
	else:
		error = request.request(
			_url + "/api/" + operation,
			PackedStringArray(["Content-Type: application/json"]),
			HTTPClient.METHOD_POST,
			JSON.stringify(payload)
		)
	if error != OK:
		_disconnect("请求发起失败。点击重连以同步状态。")


func _request_completed(result: int, code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
	var operation := _pending
	_pending = ""
	if result != HTTPRequest.RESULT_SUCCESS:
		_disconnect("请确保 Python 服务正在运行，再点击重连。")
		return
	var parsed: Variant = JSON.parse_string(body.get_string_from_utf8())
	if not parsed is Dictionary:
		_disconnect("收到的响应格式不正确。点击重连以同步状态。")
		return
	if code == 200 and parsed.has("revision"):
		_apply_state(parsed, operation == "step", operation != "step")
	elif parsed.has("state") and (
		code == 409 or (code == 400 and parsed.get("error") == "invalid_policy")
	):
		_set_playing(false)
		_apply_state(parsed["state"], false, true)
		match parsed["error"]:
			"invalid_policy":
				%Notice.text = "此地图当前无法使用该智能体。请选择可用的智能体。"
			"stale_state":
				%Notice.text = "已同步 Python 的当前回合。"
			_:
				%Notice.text = "本局已结束。可重置或更换地图。"
	else:
		_disconnect("服务响应异常（HTTP %d）。点击重连以同步状态。" % code)


func _disconnect(message: String) -> void:
	_pending = ""
	_connected = false
	_set_playing(false)
	%Connection.text = "Python 未连接"
	%Connection.add_theme_color_override("font_color", Color("#f6b57e"))
	%Notice.text = message


func _apply_state(snapshot: Dictionary, animate: bool, sync_inputs: bool) -> void:
	_state = snapshot
	_connected = true
	%Connection.text = "●  Python 已连接"
	%Connection.add_theme_color_override("font_color", Color("#84dfc9"))
	if sync_inputs:
		map_select.clear()
		for env_id in snapshot["environments"]:
			map_select.add_item(MAP_NAMES.get(env_id, env_id))
			map_select.set_item_metadata(map_select.item_count - 1, env_id)
		_sync_selections()
		seed_input.text = str(int(snapshot["seed"]))

	world_view.show_state(snapshot, animate)
	local_view.show_state(snapshot, false)
	var map_size: int = snapshot["grid"].size()
	%MapSize.text = "%d × %d" % [map_size, snapshot["grid"][0].size()]
	%Mission.text = (
		"拾取钥匙，开门并抵达目标" if "DoorKey" in str(snapshot["environment"]) else "抵达绿色目标格"
	)
	%Mission.tooltip_text = snapshot["observation"]["mission"]

	var action: Variant = snapshot["action"]
	%ActionValue.text = "等待动作"
	if action != null:
		var id := int(action["id"])
		%ActionValue.text = "%d  %s" % [id, ACTION_NAMES[id]]
	%StepValue.text = "%d / %d" % [snapshot["step"], snapshot["max_steps"]]
	%Progress.max_value = float(snapshot["max_steps"])
	%Progress.value = float(snapshot["step"])
	%RewardValue.text = "本步 %.3f  ·  累计 %.3f" % [snapshot["reward"], snapshot["total_reward"]]
	var carrying: Variant = snapshot["agent"]["carrying"]
	var door: Variant = snapshot["door"]
	%DoorValue.text = "本图无需钥匙" if door == null else (
		"%s  ·  %s" % ["持有钥匙" if carrying != null else "空手", DOOR_NAMES[door]]
	)

	if snapshot["success"]:
		%Outcome.text = "抵达目标"
		%Outcome.add_theme_color_override("font_color", Color("#84dfc9"))
	elif snapshot["truncated"]:
		%Outcome.text = "步数用完"
		%Outcome.add_theme_color_override("font_color", Color("#f6b57e"))
	elif snapshot["terminated"]:
		%Outcome.text = "回合结束"
		%Outcome.add_theme_color_override("font_color", Color("#f6b57e"))
	else:
		%Outcome.text = "进行中"
		%Outcome.add_theme_color_override("font_color", Color("#a4b6c7"))
	if _is_finished():
		_set_playing(false)
	_refresh_controls()


func _sync_selections() -> void:
	var env_id := str(_state["environment"])
	for index in range(map_select.item_count):
		if map_select.get_item_metadata(index) == env_id:
			map_select.select(index)
			break
	_show_policies(env_id, str(_state["policy"]))


func _show_policies(env_id: String, preferred_id: String) -> void:
	policy_select.clear()
	var selected := 0
	for policy: Dictionary in _state["policies"][env_id]:
		var index := policy_select.item_count
		policy_select.add_item(policy["label"])
		policy_select.set_item_metadata(index, policy["id"])
		if policy["id"] == preferred_id:
			selected = index
	policy_select.select(selected)


func _is_finished() -> bool:
	return _state.get("terminated", false) or _state.get("truncated", false)


func _can_step() -> bool:
	return _connected and _pending.is_empty() and not _is_finished()


func _refresh_controls() -> void:
	var ready_to_reset := _connected and _pending.is_empty() and not _playing
	retry.visible = not _connected
	retry.disabled = not _pending.is_empty()
	reset_button.disabled = not ready_to_reset
	map_select.disabled = not ready_to_reset
	policy_select.disabled = not ready_to_reset
	seed_input.editable = ready_to_reset
	step_button.disabled = not _can_step() or _playing
	auto_button.disabled = not _can_step() and not _playing
	auto_button.text = "暂停自动" if _playing else "开始自动"
