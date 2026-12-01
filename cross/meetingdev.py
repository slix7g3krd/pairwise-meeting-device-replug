"""会议客户端设备热插拔与音视频时基核心模块。

本模块把会议里的六类缺陷拆成六个可独立验证的环节，并提供一组
「装配 / 渲染 / 校验 / 指标 / 审计 / 降级 / 确定性 / 重放」辅助入口：

1. 设备切换按回调代际隔离      :func:`mtd_callback_generation`
   设备枚举是异步的，旧设备的采集回调会在切换窗口内继续送数据。
   每次切换递增代际号，回调携带的代际号/设备标识与当前代际不一致时
   在进入混音器之前就被丢弃，两路麦克风不会叠加成回声。

2. 重采样按有理数插值          :func:`mtd_rational_resample`
   设备采样率 44.1kHz、混音器固定 48kHz。按整数倍近似会把比例压成
   1:1，音高与时长都漂移。这里用精确有理数比例 160/147 做整数相位
   累加（不做浮点累加），再按 Catmull-Rom 三次插值取样，输出时长与
   音高都不随时间漂移。

3. 字幕按时基重排              :func:`mtd_subtitle_rebase`
   音频帧受网络抖动影响乱序到达，字幕此前按本地到达时间戳对齐，会
   跟口型差出两秒。这里按媒体时间戳（media_ts）稳定排序，再用最小
   到达延迟把媒体时钟映射到会话时钟，字幕跟随媒体时基而不是到达顺序。

4. 帧率按带宽自适应恢复        :func:`mtd_framerate_recover`
   屏幕共享结束后摄像头恢复，固定请求 30fps 在弱网下会立刻再次掉帧。
   这里对带宽做 EWMA 平滑，按每档帧率的码率预算在帧率阶梯上逐级试探：
   带宽不足立即降档，余量充足每次只升一档，避免来回振荡。

5. 重入按会话恢复              :func:`mtd_room_rejoin`
   会议被来电打断后重连，不能重新建会话拿一份新的成员列表。带 resume
   token 回到同一 session/epoch，只应用成员增量，本地媒体状态（静音、
   摄像头、共享、布局）原样保留。

6. 成员按稳定标识更新          :func:`mtd_member_identity`
   成员不能按列表下标或显示名匹配。以 user_id 等稳定标识为键合并：
   改名不算新成员、顺序变化不串头像、增量里缺少头像时沿用本地缓存，
   旧成员头像不会退化成占位图。

约定
----
* 所有入口都是纯函数：非法或缺失输入返回结构化的中性结果（带
  ``warnings`` / ``error``），不抛异常；输出可直接 JSON 序列化。
* 时间单位统一为毫秒（ms），采样率单位 Hz，带宽单位 kbps。
* 六项修复的默认场景都是确定性的，:func:`determinism_meetingdev`
  在同一配置下两次构建的指纹必须一致。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from fractions import Fraction

__all__ = [
    "mtd_callback_generation",
    "mtd_rational_resample",
    "mtd_subtitle_rebase",
    "mtd_framerate_recover",
    "mtd_room_rejoin",
    "mtd_member_identity",
    "load_meetingdev",
    "build_meetingdev",
    "render_meetingdev",
    "validate_meetingdev",
    "metrics_meetingdev",
    "audit_meetingdev",
    "fallback_meetingdev",
    "determinism_meetingdev",
    "replay_meetingdev",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_IN_RATE = 44100          # 典型耳机/外置声卡采样率
DEFAULT_OUT_RATE = 48000         # 混音器固定采样率
DEFAULT_SIGNAL_HZ = 440.0        # 默认校验信号（人声频段附近的纯音）
DEFAULT_SIGNAL_SECONDS = 0.5

DEFAULT_TARGET_FPS = 30
DEFAULT_MIN_FPS = 5
DEFAULT_START_FPS = 10           # 屏幕共享期间的降级帧率
DEFAULT_FPS_LADDER = (5, 10, 15, 20, 24, 30)
DEFAULT_BITRATE_PER_FPS_KBPS = 40.0
DEFAULT_HEADROOM = 0.8
DEFAULT_EWMA_ALPHA = 0.5
DEFAULT_INTERVAL_S = 1.0
DEFAULT_RECOVERY_STEPS = 20

DEFAULT_CUE_DURATION_MS = 1500.0
DEFAULT_CLOCK_OFFSET_MS = 0.0

_MEMBER_ID_KEYS = ("user_id", "stable_id", "member_id", "id")
_MEMBER_AVATAR_KEYS = ("avatar", "avatar_url", "photo", "picture")


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _as_dict(value):
    """把任意输入归一成字典；非字典返回空字典（默认场景）。"""
    return dict(value) if isinstance(value, dict) else {}


def _as_list(value):
    """把任意输入归一成列表；标量/None 返回空列表。"""
    return list(value) if isinstance(value, (list, tuple)) else []


def _as_number(value, default=None):
    """尽量转成 float；bool、None、非数字回退默认值。"""
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def _as_int(value, default=None):
    """尽量转成 int；非整数回退默认值。"""
    number = _as_number(value, None)
    if number is None:
        return default
    return int(number)


def _cfg(value):
    """把函数入参归一成配置字典。

    标量（如契约测试里的 ``1``）和 ``None`` 都走默认场景；列表按
    ``{"items": [...]}`` 处理，便于直接传入事件/提示列表。
    """
    if isinstance(value, dict):
        # 兼容 load/build 包装过的配置。
        inner = value.get("config")
        if isinstance(inner, dict) and len(value) <= 4:
            return dict(inner)
        return dict(value)
    if isinstance(value, (list, tuple)):
        return {"items": list(value)}
    return {}


def _get_first(mapping, keys, default=None):
    """按顺序取第一个存在且非 None 的键值。"""
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _fingerprint(payload):
    """稳定的内容指纹，用于确定性校验。"""
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# 1. 设备切换按回调代际隔离
# ---------------------------------------------------------------------------


def _default_switch_events():
    """默认热插拔场景：从内置麦克风切到 USB 耳机。

    切设备后，旧设备仍有一批在途回调（generation=0）到达；同时还
    混入一条旧代际的异步枚举结果。按代际隔离后这些都应被丢弃。
    """
    return [
        {"type": "switch", "device": "usb-headset", "at": 0},
        {"type": "enumerate", "generation": 0,
         "devices": ["builtin-mic", "usb-headset"], "at": 1},
        {"type": "enumerate", "generation": 1,
         "devices": ["usb-headset"], "at": 2},
        {"type": "callback", "device": "builtin-mic", "generation": 0,
         "frames": 480, "at": 5},
        {"type": "callback", "device": "usb-headset", "generation": 1,
         "frames": 480, "at": 10},
        {"type": "callback", "device": "builtin-mic", "generation": 0,
         "frames": 480, "at": 15},
        {"type": "callback", "device": "usb-headset", "generation": 1,
         "frames": 480, "at": 20},
        {"type": "callback", "device": "builtin-mic", "generation": 0,
         "frames": 480, "at": 25},
        {"type": "callback", "device": "usb-headset", "generation": 1,
         "frames": 480, "at": 30},
    ]


def _events_from_config(cfg):
    """从配置里取事件流，兼容 events/switches+callbacks 两种写法。"""
    events = _as_list(cfg.get("events") or cfg.get("steps"))
    if events:
        return events
    if cfg.get("callbacks") is not None:
        built = []
        for switch in _as_list(cfg.get("switches")):
            item = dict(switch) if isinstance(switch, dict) else {"device": switch}
            item.setdefault("type", "switch")
            built.append(item)
        for callback in _as_list(cfg.get("callbacks")):
            item = dict(callback) if isinstance(callback, dict) else {}
            item.setdefault("type", "callback")
            built.append(item)
        return built
    return []


def mtd_callback_generation(events=None):
    """按回调代际隔离设备采集回调。

    维护一个单调递增的代际号：每次设备切换/重新枚举成功都开启新一代，
    回调只有在「代际号等于当前代际」且「设备等于当前设备」时才被接受。
    旧设备在切换窗口内送出的回调全部丢弃，因此混音器里只会有一路
    麦克风，不会叠出回声。

    参数
    ----
    events:
        * ``None`` / 标量：使用默认热插拔场景；
        * 事件列表：``{"type": "switch"|"enumerate"|"callback", ...}``；
        * 配置字典：可含 ``events`` 或 ``switches`` + ``callbacks``，
          以及 ``initial_device`` / ``initial_generation``。

    返回
    ----
    dict：``generation``、``active_device``、``accepted`` / ``dropped``
    计数、``accepted_frames`` / ``dropped_frames``、``overlap_frames``、
    ``echo_prevented`` 等。
    """
    if isinstance(events, dict):
        cfg = dict(events)
        events_list = _events_from_config(cfg)
        # 配置里完全没有事件相关字段：按默认演示场景处理；
        # 显式给出空列表则按空事件流处理（返回空结果）。
        if not events_list and not any(
                key in cfg for key in ("events", "steps", "callbacks",
                                       "switches")):
            events_list = _default_switch_events()
    elif isinstance(events, (list, tuple)):
        cfg = {}
        events_list = list(events)
    else:
        # 标量 / None：使用默认演示场景（契约测试以 1 调用）。
        cfg = {}
        events_list = _default_switch_events()

    initial_device = _get_first(cfg, ("initial_device", "active_device"))
    generation = _as_int(_get_first(cfg, ("initial_generation", "generation")), 0)
    active_device = initial_device
    warnings = []
    generations = []
    if active_device is not None:
        generations.append({"generation": generation, "device": active_device})

    accepted = []
    dropped = []
    switch_count = 0

    for index, event in enumerate(events_list):
        if not isinstance(event, dict):
            dropped.append({
                "index": index, "reason": "malformed-event",
                "event": event,
            })
            continue
        kind = str(event.get("type", "callback"))
        device = event.get("device") or event.get("device_id")

        if kind in ("switch", "device_switch", "device-change"):
            new_generation = _as_int(event.get("generation"), None)
            if new_generation is not None and new_generation < generation:
                # 旧切换的异步结果晚到，不能把代际倒回去。
                dropped.append({
                    "index": index, "reason": "stale-switch",
                    "event": event,
                })
                continue
            generation = (
                generation + 1 if new_generation is None else new_generation
            )
            if device:
                active_device = device
            switch_count += 1
            generations.append({
                "generation": generation,
                "device": active_device,
                "at": event.get("at"),
            })
            continue

        if kind in ("enumerate", "enumeration", "device_enumeration"):
            enum_generation = _as_int(event.get("generation"), None)
            if enum_generation is not None and enum_generation != generation:
                dropped.append({
                    "index": index, "reason": "stale-enumeration",
                    "event": event,
                })
                continue
            devices = _as_list(event.get("devices") or event.get("device_list"))
            accepted.append({
                "index": index, "kind": "enumeration",
                "generation": generation, "devices": devices,
                "event": event,
            })
            continue

        # 采集回调
        callback_generation = _as_int(event.get("generation"), None)
        stale_generation = (
            callback_generation is not None
            and callback_generation != generation
        )
        device_mismatch = (
            device is not None
            and active_device is not None
            and device != active_device
        )
        if stale_generation or device_mismatch:
            reason = (
                "stale-generation" if stale_generation else "device-mismatch"
            )
            dropped.append({
                "index": index,
                "reason": reason,
                "generation": callback_generation,
                "device": device,
                "frames": _as_int(event.get("frames"), 0),
                "event": event,
            })
            continue
        if callback_generation is None and device is None:
            warnings.append("callback-without-generation-and-device")
        accepted.append({
            "index": index,
            "kind": "callback",
            "generation": generation,
            "device": device if device is not None else active_device,
            "frames": _as_int(event.get("frames"), 0),
            "event": event,
        })

    accepted_frames = sum(item.get("frames", 0) for item in accepted)
    dropped_frames = sum(item.get("frames", 0) for item in dropped)
    accepted_callbacks = [item for item in accepted if item["kind"] == "callback"]
    accepted_devices = sorted({
        str(item["device"]) for item in accepted_callbacks
        if item.get("device") is not None
    })
    # 代际隔离后同一时刻只可能有一路采集设备在送数据。
    overlap_frames = 0 if len(accepted_devices) <= 1 else accepted_frames
    stale_dropped = len([
        item for item in dropped
        if item["reason"] in ("stale-generation", "stale-switch")
    ])
    mismatch_dropped = len([
        item for item in dropped if item["reason"] == "device-mismatch"
    ])

    return {
        "ok": True,
        "generation": generation,
        "active_device": active_device,
        "generations": generations,
        "switch_count": switch_count,
        "accepted": len(accepted),
        "dropped": len(dropped),
        "accepted_callbacks": accepted_callbacks,
        "accepted_enumerations": [
            item for item in accepted if item["kind"] == "enumeration"
        ],
        "dropped_callbacks": dropped,
        "accepted_frames": accepted_frames,
        "dropped_frames": dropped_frames,
        "stale_callbacks_dropped": stale_dropped,
        "stale_enumerations_dropped": len([
            item for item in dropped
            if item["reason"] == "stale-enumeration"
        ]),
        "device_mismatch_dropped": mismatch_dropped,
        "accepted_devices": accepted_devices,
        "overlap_frames": overlap_frames,
        "echo_detected": len(accepted_devices) > 1,
        "echo_prevented": len(accepted_devices) <= 1 and len(dropped) > 0,
        "generation_isolation": stale_dropped + mismatch_dropped > 0,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 2. 重采样按有理数插值
# ---------------------------------------------------------------------------


def _default_resample_signal(in_rate):
    """默认校验信号：440Hz 纯音，时长 0.5s，便于观察音高漂移。"""
    count = int(round(in_rate * DEFAULT_SIGNAL_SECONDS))
    omega = 2.0 * math.pi * DEFAULT_SIGNAL_HZ
    return [math.sin(omega * index / in_rate) for index in range(count)]


def _cubic_interpolate(samples, index, fraction):
    """Catmull-Rom 三次插值；边界处钳制取样点。"""
    count = len(samples)
    p0 = float(samples[max(index - 1, 0)])
    p1 = float(samples[index])
    p2 = float(samples[min(index + 1, count - 1)])
    p3 = float(samples[min(index + 2, count - 1)])
    t = fraction
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t
    )


def _resample_channel(samples, out_per_in):
    """按有理数比例重采样单声道。

    ``out_per_in`` 是 ``Fraction``（每个输入样本产出的输出样本数）。
    输出第 k 个样本对应输入位置 ``k / out_per_in``，用
    ``divmod(k * step_den, step_num)`` 做整数相位累加，跨块不丢相位。
    """
    count = len(samples)
    if count == 0:
        return []
    # 每个输出样本前进 step 个输入样本；分子分母都是整数，跨块不丢相位。
    step = Fraction(1, 1) / out_per_in
    step_num = step.numerator
    step_den = step.denominator
    # 输出样本数用整数四舍五入（round-half-up），避免长时长下的浮点误差。
    out_count = (count * step_den + step_num // 2) // step_num
    out = []
    for k in range(out_count):
        index, remainder = divmod(k * step_num, step_den)
        if index >= count:
            out.append(float(samples[-1]))
            continue
        fraction = remainder / step_den
        if fraction == 0.0:
            out.append(float(samples[index]))
        else:
            out.append(_cubic_interpolate(samples, index, fraction))
    return out


def mtd_rational_resample(config=None):
    """用有理数比例做重采样，避免整数倍近似的音高/时长漂移。

    参数
    ----
    config:
        * ``None`` / 标量：默认 44.1kHz → 48kHz、440Hz 纯音；
        * 字典：``in_rate`` / ``out_rate``（或 ``input_rate`` /
          ``output_rate``）、``audio`` / ``samples``（一维或二维列表）、
          ``ratio``（``"160/147"`` / ``(160, 147)`` / 浮点）。

    返回
    ----
    dict：精确比例（分子/分母）、输入输出样本数与时长、有理数路径
    与整数倍路径的时长/音高漂移对比、重采样结果等。
    """
    cfg = _cfg(config)
    in_rate = _as_int(_get_first(
        cfg, ("in_rate", "input_rate", "device_rate", "source_rate")),
        DEFAULT_IN_RATE)
    out_rate = _as_int(_get_first(
        cfg, ("out_rate", "output_rate", "mixer_rate", "target_rate")),
        DEFAULT_OUT_RATE)
    if in_rate is None or in_rate <= 0 or out_rate is None or out_rate <= 0:
        return {
            "ok": False,
            "error": "invalid-sample-rate",
            "in_rate": in_rate,
            "out_rate": out_rate,
            "warnings": ["sample rates must be positive"],
        }

    # 目标比例：输出样本 / 输入样本。
    explicit = cfg.get("ratio")
    if isinstance(explicit, Fraction):
        out_per_in = explicit
    elif isinstance(explicit, (list, tuple)) and len(explicit) == 2:
        num = _as_int(explicit[0])
        den = _as_int(explicit[1])
        if not num or not den or num <= 0 or den <= 0:
            return {
                "ok": False, "error": "invalid-ratio", "ratio": explicit,
                "warnings": ["ratio must be positive num/den"],
            }
        out_per_in = Fraction(num, den)
    elif isinstance(explicit, str) and "/" in explicit:
        try:
            num_text, den_text = explicit.split("/", 1)
            out_per_in = Fraction(int(num_text), int(den_text))
        except (ValueError, ZeroDivisionError):
            return {
                "ok": False, "error": "invalid-ratio", "ratio": explicit,
                "warnings": ["ratio string must look like '160/147'"],
            }
    elif explicit is not None and _as_number(explicit) is not None:
        out_per_in = Fraction(_as_number(explicit)).limit_denominator(1_000_000)
    else:
        out_per_in = Fraction(out_rate, in_rate)
    if out_per_in <= 0:
        return {
            "ok": False, "error": "invalid-ratio", "ratio": str(out_per_in),
            "warnings": ["ratio must be positive"],
        }

    # 音频输入：缺省时用 440Hz 纯音。
    audio = _get_first(cfg, ("audio", "samples", "signal", "input"))
    explicit_audio = any(
        key in cfg for key in ("audio", "samples", "signal", "input"))
    if explicit_audio:
        if not isinstance(audio, (list, tuple)):
            return {
                "ok": False,
                "error": "invalid-audio",
                "warnings": ["audio must be a sequence of samples"],
            }
        if not audio:
            # 显式传入空音频：返回空结果，不伪造默认信号。
            return {
                "ok": True,
                "in_rate": in_rate,
                "out_rate": out_rate,
                "ratio": f"{out_per_in.numerator}/{out_per_in.denominator}",
                "input_samples": 0,
                "output_samples": 0,
                "resampled": [],
                "output": [],
                "duration_preserved": True,
                "warnings": ["empty-audio"],
            }
        if isinstance(audio[0], (list, tuple)):
            channels = [list(channel) for channel in audio]
            channel_count = len(channels)
        else:
            channels = [list(audio)]
            channel_count = 1
    else:
        signal = _default_resample_signal(in_rate)
        channels = [signal]
        channel_count = 1
        audio = signal
    input_samples = len(channels[0])
    if any(len(channel) != input_samples for channel in channels):
        return {
            "ok": False,
            "error": "channel-length-mismatch",
            "warnings": ["all channels must have the same length"],
        }

    # 有理数路径：所有声道共享同一相位累加器。
    resampled = [_resample_channel(channel, out_per_in) for channel in channels]
    output_samples = len(resampled[0])
    duration_in_s = input_samples / in_rate
    duration_out_s = output_samples / out_rate
    duration_drift_s = duration_out_s - duration_in_s

    # 整数倍路径（缺陷实现）：把比例四舍五入到整数倍 1:1。
    integer_ratio = max(1, int(round(float(out_per_in))))
    integer_output_samples = input_samples * integer_ratio
    integer_duration_s = integer_output_samples / out_rate
    integer_duration_drift_s = integer_duration_s - duration_in_s
    exact_ratio = Fraction(out_rate, in_rate)
    integer_pitch_drift_cents = 1200.0 * math.log2(
        float(exact_ratio) / integer_ratio
    )
    pitch_drift_cents = 1200.0 * math.log2(
        float(out_per_in) / float(exact_ratio)
    )

    # 纯音路径的插值误差（跳过首尾边界，避免钳制样本影响统计）。
    max_abs_error = None
    if channel_count == 1 and cfg.get("measure_error", True) is not False:
        omega = 2.0 * math.pi * DEFAULT_SIGNAL_HZ
        errors = []
        for k in range(output_samples):
            expected = math.sin(omega * k / out_rate)
            errors.append(abs(resampled[0][k] - expected))
        if len(errors) > 64:
            errors = errors[32:-32]
        max_abs_error = max(errors) if errors else 0.0

    return {
        "ok": True,
        "in_rate": in_rate,
        "input_rate": in_rate,
        "out_rate": out_rate,
        "output_rate": out_rate,
        "ratio": f"{out_per_in.numerator}/{out_per_in.denominator}",
        "ratio_num": out_per_in.numerator,
        "ratio_den": out_per_in.denominator,
        "rational_ratio": float(out_per_in),
        "exact_ratio": float(exact_ratio),
        "ratio_exact": out_per_in == exact_ratio,
        "ratio_reduced": True,
        "integer_ratio": integer_ratio,
        "phase_step": f"{Fraction(1, 1) / out_per_in}",
        "phase_step_num": (Fraction(1, 1) / out_per_in).numerator,
        "phase_step_den": (Fraction(1, 1) / out_per_in).denominator,
        "phase_accumulator": "integer",
        "interpolation": "catmull-rom-cubic",
        "channels": channel_count,
        "input_samples": input_samples,
        "output_samples": output_samples,
        "integer_output_samples": integer_output_samples,
        "duration_in_s": duration_in_s,
        "duration_out_s": duration_out_s,
        "duration_drift_s": duration_drift_s,
        "duration_drift_ms": duration_drift_s * 1000.0,
        "integer_duration_s": integer_duration_s,
        "integer_duration_drift_s": integer_duration_drift_s,
        "integer_duration_drift_ms": integer_duration_drift_s * 1000.0,
        "pitch_drift_cents": pitch_drift_cents,
        "integer_pitch_drift_cents": integer_pitch_drift_cents,
        "pitch_drift_cents_rational": pitch_drift_cents,
        "pitch_drift_cents_integer": integer_pitch_drift_cents,
        "duration_preserved": abs(duration_drift_s) <= 1.0 / out_rate + 1e-12,
        "resampled": resampled if channel_count > 1 else resampled[0],
        "output": resampled if channel_count > 1 else resampled[0],
        "max_abs_error": max_abs_error,
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# 3. 字幕按时基重排
# ---------------------------------------------------------------------------


def _default_subtitle_packets():
    """默认乱序到达场景：媒体时钟 10s 起，网络抖动让到达顺序错乱。

    第 3 条（media_ts=11800）因重传晚了 2.0s 才到，旧实现按本地
    到达时间戳展示时，字幕会比口型晚约两秒。
    """
    return [
        {"seq": 0, "media_ts": 10000.0, "arrival_ts": 10060.0, "text": "大家好"},
        {"seq": 1, "media_ts": 11200.0, "arrival_ts": 11290.0, "text": "今天同步一下进度"},
        {"seq": 2, "media_ts": 10500.0, "arrival_ts": 11040.0, "text": "我这边先说"},
        {"seq": 3, "media_ts": 11800.0, "arrival_ts": 13820.0, "text": "接口已经联调完"},
        {"seq": 4, "media_ts": 10950.0, "arrival_ts": 11010.0, "text": "有两个风险点"},
        {"seq": 5, "media_ts": 12400.0, "arrival_ts": 12480.0, "text": "测试用例还差一半"},
    ]


def _normalize_cue(raw, index):
    """把一条字幕/音频包归一成内部表示。"""
    if not isinstance(raw, dict):
        return None
    media_ts = _as_number(_get_first(
        raw, ("media_ts", "media_time", "pts", "timestamp", "ts")), None)
    arrival_ts = _as_number(_get_first(
        raw, ("arrival_ts", "arrival", "local_ts", "recv_ts", "received_at")),
        None)
    if media_ts is None and arrival_ts is None:
        return None
    if media_ts is None:
        media_ts = arrival_ts
    if arrival_ts is None:
        arrival_ts = media_ts
    return {
        "index": index,
        "seq": _as_int(raw.get("seq"), index),
        "media_ts": float(media_ts),
        "arrival_ts": float(arrival_ts),
        "duration_ms": _as_number(
            _get_first(raw, ("duration_ms", "duration")),
            DEFAULT_CUE_DURATION_MS),
        "text": raw.get("text", ""),
        "raw": raw,
    }


def mtd_subtitle_rebase(packets=None):
    """字幕按媒体时基重排，消除乱序到达造成的时间错位。

    步骤：
    1. 按 ``media_ts``（同值再按 ``seq``）稳定排序，恢复真实播放顺序；
    2. 由 ``arrival_ts - media_ts`` 取最小值作为单向链路延迟估计，
       把媒体时钟平移到会话时钟（只平移，不改顺序与间隔）；
    3. 输出每条字幕的会话时间、与媒体时间的偏差，以及旧实现
       （按本地到达时间戳排序）的错位量对比。

    参数
    ----
    packets:
        * ``None`` / 标量：使用默认乱序场景；
        * 列表：``{"media_ts", "arrival_ts", "text", ...}``；
        * 配置字典：``{"packets": [...], "clock_offset_ms": 0}``。

    返回
    ----
    dict：排序后的 ``cues``、``order``、``clock_offset_ms``、最大错位、
    单调性标记、旧路径的错位统计等。
    """
    if isinstance(packets, dict):
        cfg = dict(packets)
        raw_packets = _as_list(
            cfg.get("packets") or cfg.get("cues") or cfg.get("events")
            or cfg.get("items"))
        clock_offset = _as_number(
            _get_first(cfg, ("clock_offset_ms", "base_ms", "session_base_ms")),
            0.0)
    elif isinstance(packets, (list, tuple)):
        cfg = {}
        raw_packets = list(packets)
        clock_offset = 0.0
    else:
        # 标量 / None：使用默认演示场景（契约测试以 1 调用）。
        cfg = {}
        raw_packets = _default_subtitle_packets()
        clock_offset = 0.0

    cues = []
    warnings = []
    for index, raw in enumerate(raw_packets):
        cue = _normalize_cue(raw, index)
        if cue is None:
            warnings.append(f"malformed-packet@{index}")
            continue
        cues.append(cue)
    if not cues:
        return {
            "ok": False,
            "error": "no-valid-packets",
            "cues": [],
            "warnings": warnings or ["no valid packets"],
        }

    # 1) 按媒体时间戳稳定排序（seq 作为同值次级键）。
    ordered = sorted(cues, key=lambda c: (c["media_ts"], c["seq"], c["index"]))

    # 2) 最小到达延迟 = 单向链路延迟；平移到会话时钟。
    latencies = [cue["arrival_ts"] - cue["media_ts"] for cue in cues]
    link_delay = min(latencies)
    if clock_offset == 0.0:
        clock_offset = link_delay

    for position, cue in enumerate(ordered):
        session_ts = cue["media_ts"] + clock_offset
        cue["position"] = position
        cue["session_ts"] = session_ts
        cue["start_ms"] = session_ts
        cue["end_ms"] = session_ts + cue["duration_ms"]
        cue["latency_ms"] = cue["arrival_ts"] - cue["media_ts"]
        cue["residual_jitter_ms"] = cue["latency_ms"] - link_delay

    # 旧实现：按本地到达时间戳排序（网络抖动下顺序错乱）。
    legacy_order = sorted(cues, key=lambda c: (c["arrival_ts"], c["index"]))
    legacy_position = {
        cue["index"]: position for position, cue in enumerate(legacy_order)
    }
    media_position = {cue["index"]: cue["position"] for cue in ordered}
    misplaced = [
        cue["index"] for cue in cues
        if legacy_position[cue["index"]] != media_position[cue["index"]]
    ]
    max_misplacement = max(
        (abs(legacy_position[idx] - media_position[idx]) for idx in misplaced),
        default=0,
    )

    # 到达顺序下相邻字幕的媒体时间差可以反号，说明发生了乱序。
    arrival_sorted = sorted(cues, key=lambda c: (c["arrival_ts"], c["index"]))
    inversions = 0
    for first, second in zip(arrival_sorted, arrival_sorted[1:]):
        if second["media_ts"] < first["media_ts"]:
            inversions += 1

    session_times = [cue["session_ts"] for cue in ordered]
    media_times = [cue["media_ts"] for cue in ordered]
    # 旧实现把 arrival_ts 直接当成展示时间：每条字幕相对媒体时基
    # 的偏差就是它的剩余抖动，最大者就是「字幕比口型晚多久」。
    legacy_late = {
        cue["index"]: cue["arrival_ts"] - (cue["media_ts"] + link_delay)
        for cue in cues
    }
    max_legacy_late_ms = max(legacy_late.values(), default=0.0)
    max_jitter_ms = max(latencies) - min(latencies)
    max_skew_ms = max_legacy_late_ms

    return {
        "ok": True,
        "clock_offset_ms": clock_offset,
        "link_delay_ms": link_delay,
        "packet_count": len(cues),
        "cues": ordered,
        "subtitle_cues": ordered,
        "order": [cue["index"] for cue in ordered],
        "media_timestamps": media_times,
        "session_timestamps": session_times,
        "timestamps_monotonic": all(
            a <= b for a, b in zip(session_times, session_times[1:])),
        "monotonic": all(
            a <= b for a, b in zip(session_times, session_times[1:])),
        "media_monotonic": all(
            a <= b for a, b in zip(media_times, media_times[1:])),
        "reordered": [cue["index"] for cue in ordered] != list(
            range(len(cues))),
        "inversions": inversions,
        "arrival_inversions": inversions,
        "misplaced_indices": misplaced,
        "misplaced_count": len(misplaced),
        "max_misplacement_positions": max_misplacement,
        "max_jitter_ms": max_jitter_ms,
        "max_skew_ms": max_skew_ms,
        "legacy_order": [cue["index"] for cue in legacy_order],
        "legacy_late_ms": legacy_late,
        "legacy_max_late_ms": max_legacy_late_ms,
        "legacy_max_skew_ms": max_legacy_late_ms,
        "legacy_misplaced_subtitles": len(misplaced),
        "legacy_late_seconds": max_legacy_late_ms / 1000.0,
        "rebase_improved": len(misplaced) > 0 or inversions > 0,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 4. 帧率按带宽自适应恢复
# ---------------------------------------------------------------------------


def _fps_ladder_from_config(cfg):
    ladder = _as_list(cfg.get("ladder") or cfg.get("fps_ladder"))
    values = []
    for item in ladder:
        value = _as_int(item)
        if value is not None and value > 0:
            values.append(value)
    if not values:
        values = list(DEFAULT_FPS_LADDER)
    return sorted(set(values))


def _probe_bandwidth(cfg, step_index):
    """确定每一步的可用带宽：显式列表优先，否则按默认弱网曲线。"""
    bandwidths = _as_list(
        cfg.get("bandwidth") or cfg.get("bandwidth_kbps")
        or cfg.get("samples") or cfg.get("items"))
    if bandwidths:
        value = _as_number(bandwidths[step_index % len(bandwidths)], None)
        if value is not None:
            return max(0.0, value)
    # 默认曲线：共享结束后带宽先跌到谷底，再逐级恢复，超过后保持
    # 最后一段（不再回卷，避免把「恢复完成」又演成一次掉网）。每档
    # 帧率按 40kbps 预算估算：谷底只能跑 5fps，固定 30fps 会连续掉帧，
    # 自适应路径则随带宽恢复逐档爬升到 30fps。
    default_curve = (400.0, 180.0, 150.0, 180.0, 300.0, 420.0,
                     560.0, 700.0, 900.0, 1200.0, 1600.0, 2000.0)
    return default_curve[min(step_index, len(default_curve) - 1)]


def _fps_from_budget(bandwidth_kbps, ladder, bitrate_per_fps, headroom,
                     min_fps):
    """按可用带宽选最高可支撑的帧率档位。"""
    usable = max(0.0, bandwidth_kbps * headroom)
    supported = [
        fps for fps in ladder if fps * bitrate_per_fps <= usable + 1e-9
    ]
    if not supported:
        return min_fps, []
    return max(supported), supported


def mtd_framerate_recover(config=None):
    """按带宽自适应恢复帧率，避免固定 30fps 在弱网下反复掉帧。

    对带宽观测做 EWMA 平滑（避免单次抖动触发降档），再按每档帧率的
    码率预算在帧率阶梯上做加性试探：
    * 预算不足时立即降到可支撑的档位；
    * 预算充足时每次只升一档（探针），升档后带宽回落到不足再退一档。
    这样恢复过程不会一步跳到 30fps 然后立刻掉帧。

    参数
    ----
    config:
        * ``None`` / 标量：默认「共享结束 → 弱网 → 逐步恢复」曲线；
        * 字典：``bandwidth`` / ``bandwidth_kbps`` 列表、
          ``target_fps``、``start_fps``、``ladder``、
          ``bitrate_per_fps_kbps``、``headroom``、``ewma_alpha``、
          ``min_fps``。

    返回
    ----
    dict：每步的观测/平滑带宽与请求帧率、最终帧率、掉帧次数、
    与固定 30fps 路径的对比等。
    """
    cfg = _cfg(config)

    ladder = _fps_ladder_from_config(cfg)
    target_fps = _as_int(_get_first(
        cfg, ("target_fps", "target", "max_fps")), DEFAULT_TARGET_FPS)
    target_fps = min(max(target_fps, ladder[0]), ladder[-1])
    start_fps = _as_int(_get_first(cfg, ("start_fps", "initial_fps")),
                        DEFAULT_START_FPS)
    # 起始帧率对齐到不高于它的最近档位。
    start_candidates = [fps for fps in ladder if fps <= start_fps]
    current_fps = max(start_candidates) if start_candidates else ladder[0]
    min_fps = _as_int(_get_first(cfg, ("min_fps", "floor_fps")), ladder[0])
    bitrate_per_fps = _as_number(_get_first(
        cfg, ("bitrate_per_fps_kbps", "bitrate_per_fps", "kbps_per_fps")),
        DEFAULT_BITRATE_PER_FPS_KBPS)
    headroom = _as_number(_get_first(cfg, ("headroom", "safety")),
                          DEFAULT_HEADROOM)
    headroom = min(max(headroom, 0.05), 1.0)
    alpha = _as_number(_get_first(cfg, ("ewma_alpha", "alpha")),
                       DEFAULT_EWMA_ALPHA)
    alpha = min(max(alpha, 0.0), 1.0)
    interval_s = _as_number(_get_first(cfg, ("interval_s", "interval")),
                            DEFAULT_INTERVAL_S)
    steps = _as_int(_get_first(cfg, ("steps", "duration_s", "include_steps")),
                    None)
    if steps is None:
        bandwidths = _as_list(
            cfg.get("bandwidth") or cfg.get("bandwidth_kbps")
            or cfg.get("samples") or cfg.get("items"))
        steps = len(bandwidths) if bandwidths else DEFAULT_RECOVERY_STEPS
    steps = max(1, min(steps, 512))

    target_index = ladder.index(target_fps)
    current_index = ladder.index(current_fps)
    smooth_bandwidth = None
    history = []
    upgrades = 0
    downgrades = 0
    recovered_step = None
    probe_pending = False
    warnings = []

    for step_index in range(steps):
        observed = _probe_bandwidth(cfg, step_index)
        if smooth_bandwidth is None:
            smooth_bandwidth = observed
        else:
            smooth_bandwidth = (
                alpha * observed + (1.0 - alpha) * smooth_bandwidth
            )
        supported_fps, _ = _fps_from_budget(
            smooth_bandwidth, ladder, bitrate_per_fps, headroom, min_fps)

        requested = current_fps
        if probe_pending:
            # 上一轮升档后带宽仍支撑则确认通过，否则退回。
            if supported_fps >= requested:
                probe_pending = False
            else:
                new_index = max(
                    [i for i, fps in enumerate(ladder)
                     if fps <= max(supported_fps, min_fps)],
                    default=0)
                if new_index < current_index:
                    current_index = new_index
                    requested = ladder[current_index]
                    downgrades += 1
                probe_pending = False
        else:
            if supported_fps < current_fps:
                # 带宽不够：立即降到可支撑档，不做试探。
                new_index = max(
                    [i for i, fps in enumerate(ladder)
                     if fps <= max(supported_fps, min_fps)],
                    default=0)
                if new_index < current_index:
                    current_index = new_index
                    requested = ladder[current_index]
                    downgrades += 1
                else:
                    requested = current_fps
            elif supported_fps > current_fps and current_index < target_index:
                # 有余额：每次只升一档，作为探针。
                current_index = min(current_index + 1, target_index)
                requested = ladder[current_index]
                upgrades += 1
                probe_pending = True

        # 固定 30fps 的旧路径：只要平滑带宽兜不住目标档就算掉帧。
        fixed_supported, _ = _fps_from_budget(
            smooth_bandwidth, ladder, bitrate_per_fps, headroom, min_fps)
        fixed_fps = target_fps

        if requested >= target_fps and recovered_step is None:
            recovered_step = step_index

        history.append({
            "step": step_index,
            "t_s": round(step_index * interval_s, 6),
            "bandwidth_kbps": round(observed, 6),
            "observed_bandwidth_kbps": round(observed, 6),
            "smoothed_bandwidth_kbps": round(smooth_bandwidth, 6),
            "supported_fps": supported_fps,
            "requested_fps": requested,
            "fixed_fps": fixed_fps,
            # 「dropped」只描述自适应路径：请求帧率比上一轮低才算掉帧。
            "dropped": requested < current_fps,
            "fixed_dropped": fixed_supported < target_fps,
        })
        current_fps = requested

    requested_series = [item["requested_fps"] for item in history]
    bandwidth_series = [item["bandwidth_kbps"] for item in history]
    final_fps = requested_series[-1] if requested_series else current_fps
    # 自适应路径相对固定路径的掉帧减少比例。
    fixed_drop_steps = sum(1 for item in history if item["fixed_dropped"])
    adaptive_drop_steps = sum(
        1 for previous, item in zip(history, history[1:])
        if item["requested_fps"] < previous["requested_fps"])

    return {
        "ok": True,
        "target_fps": target_fps,
        "start_fps": ladder[
            ladder.index(start_fps) if start_fps in ladder else 0],
        "min_fps": min_fps,
        "final_fps": final_fps,
        "requested_fps": requested_series,
        "bandwidth_kbps": bandwidth_series,
        "smoothed_bandwidth_kbps": [
            item["smoothed_bandwidth_kbps"] for item in history
        ],
        "supported_fps": [item["supported_fps"] for item in history],
        "history": history,
        "steps": steps,
        "ladder": ladder,
        "bitrate_per_fps_kbps": bitrate_per_fps,
        "headroom": headroom,
        "ewma_alpha": alpha,
        "upgrades": upgrades,
        "downgrades": downgrades,
        "drop_count": adaptive_drop_steps,
        "adaptive_drops": adaptive_drop_steps,
        "fixed_30fps_drops": fixed_drop_steps,
        "fixed_drops": fixed_drop_steps,
        "drops_avoided": max(0, fixed_drop_steps - adaptive_drop_steps),
        "recovered_to_target": final_fps >= target_fps,
        "recovered_at_step": recovered_step,
        # 单步最大升幅不超过相邻档位的最大间距（每次只升一档）。
        "no_full_jump": max(
            [abs(b - a) for a, b in zip(
                requested_series, requested_series[1:])],
            default=0) <= max(
                [b - a for a, b in zip(ladder, ladder[1:])], default=0),
        "monotonic_recovery_after_dip": all(
            b >= a for a, b in zip(
                requested_series[-3:], requested_series[-2:])),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 5. 重入按会话恢复
# ---------------------------------------------------------------------------


def _default_room_state():
    """默认中断/重入场景：来电打断后带 resume token 回到同一会话。"""
    return {
        "session_id": "sess-42",
        "epoch": 3,
        "resume_token": "rt-42-3",
        "members": [
            {"user_id": "u1", "name": "Alice", "avatar": "a1.png"},
            {"user_id": "u2", "name": "Bob", "avatar": "a2.png"},
            {"user_id": "u3", "name": "Carol", "avatar": "a3.png"},
        ],
        "local_state": {
            "muted": True,
            "camera_on": False,
            "sharing": False,
            "layout": "gallery",
        },
        "member_delta": {
            "join": [
                {"user_id": "u4", "name": "Dave", "avatar": "a4.png"},
                {"user_id": "u2", "name": "Bobby", "avatar": "a2.png"},
            ],
            "leave": ["u3"],
        },
    }


def _member_key(member):
    """取成员的稳定标识（优先 user_id）。"""
    if not isinstance(member, dict):
        return None
    value = _get_first(member, _MEMBER_ID_KEYS)
    if value is None:
        return None
    return str(value)


def mtd_room_rejoin(scenario=None):
    """重入时按会话恢复，而不是新建会话重拿成员列表。

    带 resume token 回到同一 ``session_id`` / ``epoch``；本地媒体状态
    （静音、摄像头、共享、布局）原样保留；成员只应用增量，不整体替换。
    如果服务端拒绝 resume（token 过期/会话已被回收），则退化为全新
    会话并在结果里明确标记，避免静默丢状态。

    参数
    ----
    scenario:
        * ``None`` / 标量：默认来电打断场景；
        * 配置字典：``session_id``、``epoch``、``resume_token``、
          ``server_session``、``members``、``local_state``、
          ``member_delta``（``join`` / ``leave`` / ``update``）、
          ``accept_resume``。

    返回
    ----
    dict：``resumed``、会话标识、``added`` / ``removed`` / ``updated``
    成员、保留的本地状态、新会话是否被避免等。
    """
    base = _default_room_state()
    if not isinstance(scenario, dict):
        # 标量 / None：默认来电打断场景。
        provided = dict(base)
    else:
        provided = _cfg(scenario)
    # 默认值只补「调用方没写」的字段；显式传入空列表/空增量则按空处理。
    cfg = dict(base)
    for key in ("session_id", "epoch", "resume_token", "members",
                "local_members", "local_state", "member_delta", "delta",
                "server_session", "server", "accept_resume"):
        if key in provided:
            cfg[key] = provided[key]
    for key in ("members", "local_members", "member_delta", "delta",
                "local_state"):
        if key not in provided:
            cfg.pop(key, None)

    session_id = cfg.get("session_id", base["session_id"])
    epoch = _as_int(cfg.get("epoch"), base["epoch"])
    resume_token = cfg.get("resume_token")
    # 只有默认场景才带演示用的本地媒体状态；显式配置未提供时视为空。
    local_state = dict(_as_dict(cfg.get("local_state")))

    members = _as_list(cfg.get("members") or cfg.get("local_members"))
    if not members and "members" not in cfg and "local_members" not in cfg:
        members = list(base["members"])
    delta = _as_dict(cfg.get("member_delta") or cfg.get("delta"))
    if not delta and "member_delta" not in cfg and "delta" not in cfg:
        delta = dict(base["member_delta"])

    server_session = _as_dict(
        cfg.get("server_session") or cfg.get("server"))
    accept_resume = cfg.get("accept_resume")
    if accept_resume is None:
        # 服务端给了 resume 结果就按它判断；否则默认 resume 成功。
        if "resume_ok" in server_session:
            accept_resume = bool(server_session.get("resume_ok"))
        elif "session_id" in server_session and server_session.get(
                "session_id") != session_id:
            accept_resume = False
        else:
            accept_resume = True

    warnings = []
    if not resume_token:
        accept_resume = False
        warnings.append("missing-resume-token")
    if not accept_resume:
        # 退化：新建会话，成员取服务端完整列表。
        new_session = server_session.get("session_id") or f"{session_id}-new"
        new_members = _as_list(
            server_session.get("members") or server_session.get("member_list"))
        if not new_members:
            new_members = members
        return {
            "ok": True,
            "resumed": False,
            "resume_rejected": True,
            "session_id": new_session,
            "previous_session_id": session_id,
            "epoch": _as_int(server_session.get("epoch"), 0),
            "resume_token": None,
            "members": new_members,
            "member_count": len(new_members),
            "added": [],
            "removed": [],
            "updated": [],
            "local_state": local_state,
            "local_state_preserved": False,
            "new_session_avoided": False,
            "warnings": warnings,
        }

    # resume 成功：会话与 epoch 不变，仅应用成员增量。
    if "epoch" in server_session:
        server_epoch = _as_int(server_session.get("epoch"), epoch)
        if server_epoch is not None and server_epoch < epoch:
            warnings.append("server-epoch-behind-local")
        else:
            epoch = server_epoch

    members_by_id = {}
    order = []
    for member in members:
        key = _member_key(member)
        if key is None:
            warnings.append("member-without-stable-id")
            continue
        members_by_id[key] = dict(member)
        order.append(key)

    added = []
    updated = []
    for member in _as_list(delta.get("join")) + _as_list(delta.get("update")):
        key = _member_key(member)
        if key is None:
            warnings.append("delta-member-without-stable-id")
            continue
        if key in members_by_id:
            merged_member = dict(members_by_id[key])
            merged_member.update(dict(member))
            members_by_id[key] = merged_member
            updated.append(key)
        else:
            members_by_id[key] = dict(member)
            order.append(key)
            added.append(key)

    removed = []
    for member in _as_list(delta.get("leave")) + _as_list(delta.get("remove")):
        key = _member_key(member) if isinstance(member, dict) else str(member)
        if key in members_by_id:
            del members_by_id[key]
            order = [item for item in order if item != key]
            removed.append(key)

    # 服务端给了权威成员列表时，以稳定标识合并（不是整体替换）。
    server_members = _as_list(
        server_session.get("members") or server_session.get("member_list"))
    for member in server_members:
        key = _member_key(member)
        if key is None:
            warnings.append("server-member-without-stable-id")
            continue
        if key in members_by_id:
            merged_member = dict(members_by_id[key])
            merged_member.update(dict(member))
            members_by_id[key] = merged_member
            if key not in updated:
                updated.append(key)
        else:
            members_by_id[key] = dict(member)
            order.append(key)
            added.append(key)

    final_members = [members_by_id[key] for key in order]
    return {
        "ok": True,
        "resumed": True,
        "resume_rejected": False,
        "session_id": session_id,
        "previous_session_id": session_id,
        "epoch": epoch,
        "resume_token": resume_token,
        "resume_token_used": resume_token,
        "members": final_members,
        "member_list": final_members,
        "member_count": len(final_members),
        "added": added,
        "removed": removed,
        "updated": updated,
        "members_added": added,
        "members_removed": removed,
        "members_updated": updated,
        "local_state": local_state,
        "media_state": local_state,
        "local_state_preserved": True,
        "new_session_avoided": True,
        "same_session": True,
        "delta_applied": bool(added or removed or updated),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 6. 成员按稳定标识更新
# ---------------------------------------------------------------------------


def _default_member_update():
    """默认场景：重连后列表顺序变化、有人改名、增量缺头像。"""
    return {
        "local": [
            {"user_id": "u1", "name": "Alice", "avatar": "a1.png"},
            {"user_id": "u2", "name": "Bob", "avatar": "a2.png"},
            {"user_id": "u3", "name": "Carol", "avatar": "a3.png"},
        ],
        "remote": [
            {"user_id": "u3", "name": "Carol", "avatar": "a3.png"},
            {"user_id": "u1", "name": "Alice", "avatar": "a1.png"},
            {"user_id": "u2", "name": "Bobby", "avatar": None},
            {"user_id": "u4", "name": "Dave", "avatar": "a4.png"},
        ],
    }


def _avatar_of(member, keys):
    for key in keys:
        value = member.get(key)
        if value:
            return key, value
    return None, None


def mtd_member_identity(update=None):
    """按稳定标识更新成员，避免顺序/改名导致头像串位或占位。

    以 ``user_id``（或 ``stable_id`` / ``member_id`` / ``id``）为键：
    * 列表顺序变化不影响匹配；
    * 改名视为同一成员；
    * 远端增量缺头像时沿用本地头像；
    * 本地有、远端没有的成员按 ``leave`` 标记，而不是原地覆盖。

    参数
    ----
    update:
        * ``None`` / 标量：默认场景；
        * 字典：``local`` / ``remote``（或 ``members`` / ``updates``），
          可选 ``avatar_keys``、``preserve_order``。

    返回
    ----
    dict：合并后的成员（含 ``changed``、``is_new``、``avatar_source``）、
    新增/更新/移除计数、``avatar_placeholders`` 以及「按下标匹配会
    串头像」的对比统计。
    """
    cfg = dict(update) if isinstance(update, dict) else {}
    base = _default_member_update()
    if not isinstance(update, dict):
        # 标量 / None：默认场景。
        cfg = dict(base)
    else:
        cfg = dict(update)
        if "local" not in cfg and "members" not in cfg and "existing" not in cfg:
            cfg["local"] = list(base["local"])
        if "remote" not in cfg and "updates" not in cfg and "incoming" not in cfg:
            cfg["remote"] = list(base["remote"])
    local = _as_list(cfg.get("local") or cfg.get("members")
                     or cfg.get("existing"))
    remote = _as_list(cfg.get("remote") or cfg.get("updates")
                      or cfg.get("incoming"))
    avatar_keys = tuple(cfg.get("avatar_keys") or _MEMBER_AVATAR_KEYS)
    preserve_order = cfg.get("preserve_order", True) is not False

    warnings = []
    local_by_id = {}
    local_order = []
    for member in local:
        key = _member_key(member)
        if key is None:
            warnings.append("local-member-without-stable-id")
            continue
        local_by_id[key] = dict(member)
        local_order.append(key)

    merged = {key: dict(member) for key, member in local_by_id.items()}
    order = list(local_order)
    added = []
    updated = []
    unchanged = []
    avatar_placeholders = 0
    avatar_preserved = 0

    for member in remote:
        key = _member_key(member)
        if key is None:
            warnings.append("remote-member-without-stable-id")
            continue
        member = dict(member)
        if key not in merged:
            merged[key] = member
            order.append(key)
            added.append(key)
            _, avatar = _avatar_of(member, avatar_keys)
            if not avatar:
                avatar_placeholders += 1
                member["avatar_source"] = "placeholder"
            else:
                member["avatar_source"] = "remote"
            member["is_new"] = True
            member["changed"] = True
            continue

        current = merged[key]
        previous_name = current.get("name")
        avatar_key, avatar_value = _avatar_of(member, avatar_keys)
        if not avatar_value:
            # 远端增量没带头像：沿用本地缓存，不退化成占位图。
            local_avatar_key, local_avatar = _avatar_of(current, avatar_keys)
            if local_avatar:
                for key_name in avatar_keys:
                    if key_name in member:
                        del member[key_name]
                member[local_avatar_key or avatar_keys[0]] = local_avatar
                avatar_preserved += 1
                member["avatar_source"] = "local-cache"
            else:
                avatar_placeholders += 1
                member["avatar_source"] = "placeholder"
        else:
            member["avatar_source"] = "remote"

        changed = any(
            member.get(field) != current.get(field)
            for field in set(current) | set(member)
            if field not in ("avatar_source", "changed", "is_new")
        )
        current.update(member)
        current["changed"] = changed
        current["is_new"] = False
        if changed:
            updated.append(key)
            current["previous_name"] = previous_name
            current["renamed"] = (
                previous_name is not None
                and member.get("name") is not None
                and member.get("name") != previous_name
            )
        else:
            unchanged.append(key)
        merged[key] = current

    remote_ids = {_member_key(member) for member in remote
                  if _member_key(member) is not None}
    removed = [key for key in order if key not in remote_ids]
    # 按稳定标识合并时，远端缺席的成员标记为已离开，不直接删除。
    for key in removed:
        if key in merged:
            merged[key]["left"] = True
            merged[key]["changed"] = True

    if preserve_order:
        final_order = order
    else:
        remote_order = [
            _member_key(member) for member in remote
            if _member_key(member) is not None
        ]
        tail = [key for key in order if key not in remote_order]
        final_order = remote_order + tail
    final_members = [merged[key] for key in final_order]

    # 旧实现：按下标匹配，顺序变化后会串头像。
    positional_mismatch = 0
    positional_avatar_mismatch = 0
    for position, remote_member in enumerate(remote):
        if position >= len(local):
            continue
        local_member = local[position]
        if _member_key(local_member) != _member_key(remote_member):
            positional_mismatch += 1
            local_avatar_key, local_avatar = _avatar_of(
                local_member, avatar_keys)
            remote_avatar_key, remote_avatar = _avatar_of(
                remote_member, avatar_keys)
            if local_avatar and remote_avatar and local_avatar != remote_avatar:
                positional_avatar_mismatch += 1

    return {
        "ok": True,
        "members": final_members,
        "member_list": final_members,
        "member_count": len(final_members),
        "order": final_order,
        "identity_key": "user_id",
        "added": added,
        "updated": updated,
        "removed": removed,
        "unchanged": unchanged,
        "added_count": len(added),
        "updated_count": len(updated),
        "removed_count": len(removed),
        "avatar_placeholders": avatar_placeholders,
        "avatar_preserved": avatar_preserved,
        "avatar_fallbacks": avatar_preserved,
        "renamed": [key for key in updated
                    if merged[key].get("renamed")],
        "stable_identity_used": True,
        "positional_mismatch": positional_mismatch,
        "positional_avatar_mismatch": positional_avatar_mismatch,
        "reorder_safe": positional_mismatch == 0 or all(
            member.get("avatar_source") != "placeholder"
            for member in final_members if not member.get("is_new")),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 装配管线：加载 / 构建 / 渲染 / 校验 / 指标 / 审计 / 降级 / 确定性 / 重放
# ---------------------------------------------------------------------------

_SUPPORTED_RATES = (44100, 48000, 88200, 96000)


def _default_config():
    """所有入口共享的默认配置（保持确定性，不含时间戳）。"""
    room = _default_room_state()
    return {
        "device": {
            "name": "builtin-mic",
            "in_rate": DEFAULT_IN_RATE,
            "out_rate": DEFAULT_OUT_RATE,
            "channels": 1,
        },
        "resample": {
            "in_rate": DEFAULT_IN_RATE,
            "out_rate": DEFAULT_OUT_RATE,
        },
        "subtitle": {"clock_offset_ms": 0.0},
        "video": {
            "target_fps": DEFAULT_TARGET_FPS,
            "start_fps": DEFAULT_START_FPS,
            "ladder": list(DEFAULT_FPS_LADDER),
        },
        "session": {
            "session_id": room["session_id"],
            "epoch": room["epoch"],
            "resume_token": room["resume_token"],
        },
        "members": {
            "local": list(room["members"]),
            "remote": list(room["members"]),
        },
    }


def _normalize_config(source):
    """把 dict / JSON 字符串 / 文件路径 / 标量统一成配置字典。"""
    if source is None:
        return _default_config()
    if isinstance(source, dict):
        # load/build 的产物可能带 config 包装。
        if "config" in source and isinstance(source["config"], dict):
            return dict(source["config"])
        return dict(source)
    if isinstance(source, str):
        if os.path.exists(source):
            try:
                with open(source, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
            except (OSError, ValueError):
                return {"value": source, "warnings": ["config-unreadable"]}
            if isinstance(loaded, dict):
                return loaded
            return {"value": loaded}
        try:
            loaded = json.loads(source)
        except (ValueError, TypeError):
            return {"value": source}
        return loaded if isinstance(loaded, dict) else {"value": loaded}
    if isinstance(source, (list, tuple)):
        return {"items": list(source)}
    return {"value": source}


def load_meetingdev(source=None):
    """加载会议配置：支持 dict、JSON 字符串或文件路径。

    返回的配置补齐默认值，但保留调用方显式给的字段（例如自定义
    ``in_rate`` / ``target_fps`` / ``session_id``）。
    """
    cfg = _default_config()
    loaded = _normalize_config(source)
    warnings = list(_as_list(loaded.pop("warnings", [])))
    for section in ("device", "resample", "subtitle", "video", "session",
                    "members"):
        incoming = loaded.get(section)
        if isinstance(incoming, dict):
            merged = dict(cfg[section])
            merged.update(incoming)
            cfg[section] = merged
    for key, value in loaded.items():
        if key not in cfg:
            cfg[key] = value
    cfg["warnings"] = warnings
    cfg["loaded"] = True
    return cfg


def _rate_supported(rate):
    return rate in _SUPPORTED_RATES


def build_meetingdev(config=None):
    """按配置构建会议客户端实例（六项修复的默认策略在这里接线）。"""
    cfg = load_meetingdev(config)
    device_cfg = _as_dict(cfg.get("device"))
    resample_cfg = _as_dict(cfg.get("resample"))
    video_cfg = _as_dict(cfg.get("video"))
    session_cfg = _as_dict(cfg.get("session"))
    members_cfg = _as_dict(cfg.get("members"))

    in_rate = _as_int(device_cfg.get("in_rate"), DEFAULT_IN_RATE)
    out_rate = _as_int(device_cfg.get("out_rate"), DEFAULT_OUT_RATE)
    if not _rate_supported(in_rate):
        in_rate = DEFAULT_IN_RATE
    if not _rate_supported(out_rate):
        out_rate = DEFAULT_OUT_RATE
    resample_cfg.setdefault("in_rate", in_rate)
    resample_cfg.setdefault("out_rate", out_rate)

    ladder = _fps_ladder_from_config(video_cfg)
    target_fps = _as_int(video_cfg.get("target_fps"), DEFAULT_TARGET_FPS)
    target_fps = min(max(target_fps, ladder[0]), ladder[-1])

    return {
        "config": cfg,
        "device": {
            "name": device_cfg.get("name", "builtin-mic"),
            "in_rate": in_rate,
            "out_rate": out_rate,
            "channels": _as_int(device_cfg.get("channels"), 1),
            "generation": 0,
        },
        "audio": {
            "mixer_rate": out_rate,
            "device_rate": in_rate,
            "ratio": f"{out_rate // math.gcd(out_rate, in_rate)}/"
                     f"{in_rate // math.gcd(out_rate, in_rate)}",
            "resampler": resample_cfg,
        },
        "subtitle": {
            "clock_offset_ms": _as_number(
                _as_dict(cfg.get("subtitle")).get("clock_offset_ms"), 0.0),
            "reorder_by": "media_ts",
        },
        "video": {
            "target_fps": target_fps,
            "start_fps": _as_int(video_cfg.get("start_fps"),
                                 DEFAULT_START_FPS),
            "ladder": ladder,
            "bitrate_per_fps_kbps": _as_number(
                video_cfg.get("bitrate_per_fps_kbps"),
                DEFAULT_BITRATE_PER_FPS_KBPS),
            "headroom": _as_number(
                video_cfg.get("headroom"), DEFAULT_HEADROOM),
        },
        "session": {
            "session_id": session_cfg.get("session_id"),
            "epoch": _as_int(session_cfg.get("epoch"), 0),
            "resume_token": session_cfg.get("resume_token"),
            "resumed": False,
        },
        "members": {
            "local": _as_list(members_cfg.get("local")),
            "remote": _as_list(members_cfg.get("remote")),
            "identity_key": "user_id",
        },
        "stages": [
            "callback-generation",
            "rational-resample",
            "subtitle-rebase",
            "framerate-recover",
            "room-rejoin",
            "member-identity",
        ],
        "build_index": 0,
        "warnings": [],
    }


def render_meetingdev(instance=None):
    """把会议实例渲染成人类可读的纯文本摘要。"""
    inst = instance if isinstance(instance, dict) and "device" in instance \
        else build_meetingdev(instance)
    device = _as_dict(inst.get("device"))
    audio = _as_dict(inst.get("audio"))
    video = _as_dict(inst.get("video"))
    session = _as_dict(inst.get("session"))
    subtitle = _as_dict(inst.get("subtitle"))
    lines = [
        f"device: {device.get('name')} "
        f"{device.get('in_rate')}Hz -> {audio.get('mixer_rate')}Hz",
        f"resample ratio: {audio.get('ratio')}",
        f"subtitle reorder: {subtitle.get('reorder_by')}",
        f"video: {video.get('start_fps')}fps -> "
        f"{video.get('target_fps')}fps (ladder {video.get('ladder')})",
        f"session: {session.get('session_id')} epoch {session.get('epoch')}",
        f"members: {len(_as_list(inst.get('members', {}).get('local')))} local",
    ]
    return "\n".join(lines)


def validate_meetingdev(instance=None):
    """校验配置/实例不变量，并确认明显非法的配置会被拒绝。

    注意：``build_meetingdev`` 会把非法采样率、空帧率阶梯等清洗成默认
    值，因此这里必须直接校验**原始配置**，而不是只看清洗后的实例，
    否则坏配置会被静默放行。
    """
    raw_cfg = load_meetingdev(instance)
    errors = _config_errors(raw_cfg)
    warnings = list(_as_list(raw_cfg.get("warnings")))

    # 自检：非法配置必须被识别为无效。
    bad_candidates = [
        {"device": {"in_rate": -1, "out_rate": 0}},
        {"video": {"ladder": [], "target_fps": 30}},
        {"session": {"session_id": None}},
        {"device": {"in_rate": 12345, "out_rate": 48000}},
    ]
    rejected = [
        bool(_config_errors(load_meetingdev(bad)))
        for bad in bad_candidates
    ]
    bad_rejected = sum(1 for flag in rejected if flag)

    return {
        "ok": not errors,
        "valid": not errors,
        "valid_config": not errors,
        "invalid_rejected": bad_rejected == len(bad_candidates),
        "bad_config_rejected": bad_rejected == len(bad_candidates),
        "errors": errors,
        "warnings": warnings,
    }


def _config_errors(cfg):
    """校验配置字典（load 之后的形态，保留调用方的原始字段）。"""
    errors = []
    cfg = _as_dict(cfg)
    device = _as_dict(cfg.get("device"))
    resample = _as_dict(cfg.get("resample"))
    in_rate = _as_int(
        _get_first(device, ("in_rate", "input_rate", "device_rate")), None)
    if in_rate is None:
        in_rate = _as_int(_get_first(resample, ("in_rate", "input_rate")), None)
    out_rate = _as_int(
        _get_first(device, ("out_rate", "output_rate")), None)
    if out_rate is None:
        out_rate = _as_int(
            _get_first(resample, ("out_rate", "output_rate")), None)
    if in_rate is None or out_rate is None:
        errors.append("missing-sample-rate")
    else:
        if in_rate <= 0 or out_rate <= 0:
            errors.append("missing-sample-rate")
        if not _rate_supported(in_rate):
            errors.append("unsupported-input-rate")
        if not _rate_supported(out_rate):
            errors.append("unsupported-output-rate")

    video = _as_dict(cfg.get("video"))
    ladder = _as_list(video.get("ladder") or video.get("fps_ladder"))
    target_fps = _as_int(video.get("target_fps"), None)
    if not ladder:
        errors.append("empty-fps-ladder")
    elif target_fps is not None and target_fps > max(ladder):
        errors.append("target-fps-outside-ladder")

    session = _as_dict(cfg.get("session"))
    if not session.get("session_id"):
        errors.append("missing-session-id")
    if not isinstance(cfg.get("members", {}), dict):
        errors.append("members-not-dict")
    return errors


#: 各环节「场景」配置的判据：section 里至少有一个键才算自定义场景，
#: 否则回退到该环节的默认演示场景（而不是把空 section 当成空输入）。
_SCENARIO_KEYS = {
    "generation": ("events", "steps", "callbacks", "switches"),
    "subtitle": ("packets", "cues", "events", "items"),
    "video": ("bandwidth", "bandwidth_kbps", "samples", "items", "steps"),
    "session": ("member_delta", "delta", "members", "local_members",
                "server_session", "server", "accept_resume"),
    "members": ("local", "remote", "members", "updates", "existing",
                "incoming"),
}


def _scenario_config(inst, key):
    """从实例配置里取某个环节的默认场景。

    section 存在但没有该环节的场景键（例如只配了 sampling rate）时返回
    ``None``，让对应入口使用默认演示场景。
    """
    cfg = _as_dict(inst.get("config"))
    scenario = cfg.get(key)
    if not isinstance(scenario, dict):
        return None
    if not any(item in scenario for item in _SCENARIO_KEYS.get(key, ())):
        return None
    return scenario


def metrics_meetingdev(instance=None):
    """汇总六项修复的关键指标与达标情况。"""
    inst = instance if isinstance(instance, dict) and "device" in instance \
        else build_meetingdev(instance)
    device = _as_dict(inst.get("device"))
    audio = _as_dict(inst.get("audio"))

    generation = mtd_callback_generation(_scenario_config(inst, "generation"))
    resample = mtd_rational_resample({
        "in_rate": audio.get("device_rate", DEFAULT_IN_RATE),
        "out_rate": audio.get("mixer_rate", DEFAULT_OUT_RATE),
    })
    subtitle = mtd_subtitle_rebase(_scenario_config(inst, "subtitle"))
    video = mtd_framerate_recover(_scenario_config(inst, "video"))
    rejoin = mtd_room_rejoin(_scenario_config(inst, "session"))
    identity = mtd_member_identity(_scenario_config(inst, "members"))

    checks = {
        "single_active_device": not generation["echo_detected"],
        "stale_callbacks_dropped": generation["stale_callbacks_dropped"] > 0,
        "rational_ratio_exact": resample.get("ratio_exact", False),
        "duration_preserved": resample.get("duration_preserved", False),
        "subtitle_monotonic": subtitle.get("timestamps_monotonic", False),
        "subtitle_reordered": subtitle.get("reordered", False),
        "framerate_recovered": video.get("recovered_to_target", False),
        "fewer_drops_than_fixed":
            video.get("adaptive_drops", 0) <= video.get("fixed_drops", 0),
        "session_resumed": rejoin.get("resumed", False),
        "no_new_session": rejoin.get("new_session_avoided", False),
        "stable_identity": identity.get("stable_identity_used", False),
        "no_avatar_placeholder": identity.get("avatar_placeholders", 0) == 0,
    }

    return {
        "ok": True,
        "checks": checks,
        "all_requirements_met": all(checks.values()),
        "callback_generation": {
            "accepted": generation["accepted"],
            "dropped": generation["dropped"],
            "stale_dropped": generation["stale_callbacks_dropped"],
            "overlap_frames": generation["overlap_frames"],
        },
        "rational_resample": {
            "ratio": resample.get("ratio"),
            "duration_drift_ms": resample.get("duration_drift_ms"),
            "pitch_drift_cents": resample.get("pitch_drift_cents"),
            "max_abs_error": resample.get("max_abs_error"),
        },
        "subtitle_rebase": {
            "inversions": subtitle.get("inversions"),
            "max_skew_ms": subtitle.get("max_skew_ms"),
            "cues": subtitle.get("packet_count"),
        },
        "framerate_recover": {
            "final_fps": video.get("final_fps"),
            "adaptive_drops": video.get("adaptive_drops"),
            "fixed_30fps_drops": video.get("fixed_30fps_drops"),
        },
        "room_rejoin": {
            "resumed": rejoin.get("resumed"),
            "session_id": rejoin.get("session_id"),
            "members": rejoin.get("member_count"),
        },
        "member_identity": {
            "added": identity.get("added_count"),
            "updated": identity.get("updated_count"),
            "removed": identity.get("removed_count"),
            "avatar_placeholders": identity.get("avatar_placeholders"),
        },
        "device": device,
    }


def audit_meetingdev(instance=None):
    """逐环节审计六项修复是否就位，返回结构化事件列表。"""
    inst = instance if isinstance(instance, dict) and "device" in instance \
        else build_meetingdev(instance)
    results = {}

    def record(stage, fn):
        try:
            result = fn()
            ok = bool(result.get("ok", True))
            results[stage] = {
                "ok": ok,
                "ran": True,
                "error": result.get("error"),
            }
        except Exception as exc:  # pragma: no cover - 防御性
            results[stage] = {
                "ok": False, "ran": False, "error": str(exc)
            }

    record("callback-generation",
           lambda: mtd_callback_generation(_scenario_config(inst, "generation")))
    record("rational-resample", lambda: mtd_rational_resample({
        "in_rate": _as_dict(inst.get("audio")).get(
            "device_rate", DEFAULT_IN_RATE),
        "out_rate": _as_dict(inst.get("audio")).get(
            "mixer_rate", DEFAULT_OUT_RATE),
    }))
    record("subtitle-rebase",
           lambda: mtd_subtitle_rebase(_scenario_config(inst, "subtitle")))
    record("framerate-recover",
           lambda: mtd_framerate_recover(_scenario_config(inst, "video")))
    record("room-rejoin",
           lambda: mtd_room_rejoin(_scenario_config(inst, "session")))
    record("member-identity",
           lambda: mtd_member_identity(_scenario_config(inst, "members")))

    events = [
        {"stage": stage, "ok": info["ok"], "ran": info["ran"],
         "error": info["error"]}
        for stage, info in results.items()
    ]
    return {
        "ok": all(info["ok"] and info["ran"] for info in results.values()),
        "all_stages_ran": all(info["ran"] for info in results.values()),
        "stages": list(results),
        "events": events,
        "results": results,
    }


def fallback_meetingdev(config=None):
    """构造最小可用降级实例：单一设备、关闭重采样、低帧率、仅必需字段。

    降级路径不应抛异常，所有六个入口都要返回结构化的中性结果。
    """
    cfg = load_meetingdev(config)
    instance = {
        "config": cfg,
        "device": {
            "name": "builtin-mic",
            "in_rate": DEFAULT_OUT_RATE,
            "out_rate": DEFAULT_OUT_RATE,
            "channels": 1,
            "generation": 0,
        },
        "audio": {
            "mixer_rate": DEFAULT_OUT_RATE,
            "device_rate": DEFAULT_OUT_RATE,
            "ratio": "1/1",
            "resampler": {"in_rate": DEFAULT_OUT_RATE,
                          "out_rate": DEFAULT_OUT_RATE},
        },
        "subtitle": {"clock_offset_ms": 0.0, "reorder_by": "media_ts"},
        "video": {
            "target_fps": DEFAULT_MIN_FPS,
            "start_fps": DEFAULT_MIN_FPS,
            "ladder": list(DEFAULT_FPS_LADDER),
            "bitrate_per_fps_kbps": DEFAULT_BITRATE_PER_FPS_KBPS,
            "headroom": DEFAULT_HEADROOM,
        },
        "session": {
            "session_id": None,
            "epoch": 0,
            "resume_token": None,
            "resumed": False,
        },
        "members": {"local": [], "remote": [], "identity_key": "user_id"},
        "stages": ["fallback"],
        "degraded": True,
    }

    outcomes = {}
    safe = True
    for name, fn in (
        ("callback_generation", lambda: mtd_callback_generation({})),
        ("rational_resample", lambda: mtd_rational_resample({
            "in_rate": DEFAULT_OUT_RATE, "out_rate": DEFAULT_OUT_RATE})),
        ("subtitle_rebase", lambda: mtd_subtitle_rebase([])),
        ("framerate_recover", lambda: mtd_framerate_recover({
            "target_fps": DEFAULT_MIN_FPS,
            "start_fps": DEFAULT_MIN_FPS,
            "bandwidth": [0],
        })),
        ("room_rejoin", lambda: mtd_room_rejoin({
            "members": [], "member_delta": {}, "resume_token": None,
        })),
        ("member_identity", lambda: mtd_member_identity({
            "local": [], "remote": []})),
    ):
        try:
            result = fn()
            outcomes[name] = {
                "ok": True,
                "structured": isinstance(result, dict),
                "error": result.get("error"),
                "warnings": _as_list(result.get("warnings")),
            }
        except Exception as exc:  # pragma: no cover - 防御性
            safe = False
            outcomes[name] = {
                "ok": False, "structured": False, "error": str(exc),
                "warnings": [],
            }

    return {
        "ok": True,
        "instance": instance,
        "degraded": True,
        "all_safe": safe and all(
            info["ok"] and info["structured"]
            for info in outcomes.values()),
        "all_errors_structured": all(
            info["structured"] for info in outcomes.values()),
        "outcomes": outcomes,
        "warnings": ["degraded-mode"],
    }


def determinism_meetingdev(instance=None):
    """同一配置两次构建必须得到相同指纹。"""
    if isinstance(instance, dict) and "config" in instance:
        cfg = instance["config"]
    else:
        cfg = instance
    first = build_meetingdev(cfg)
    second = build_meetingdev(cfg)
    fingerprint_a = _fingerprint(first)
    fingerprint_b = _fingerprint(second)

    def run_fixes():
        return {
            "generation": mtd_callback_generation(
                _scenario_config(first, "generation")),
            "resample": mtd_rational_resample({
                "in_rate": first["audio"]["device_rate"],
                "out_rate": first["audio"]["mixer_rate"],
            }),
            "subtitle": mtd_subtitle_rebase(
                _scenario_config(first, "subtitle")),
            "video": mtd_framerate_recover(
                _scenario_config(first, "video")),
            "rejoin": mtd_room_rejoin(_scenario_config(first, "session")),
            "identity": mtd_member_identity(
                _scenario_config(first, "members")),
        }

    fixes_a = _fingerprint(run_fixes())
    fixes_b = _fingerprint(run_fixes())
    deterministic = fingerprint_a == fingerprint_b and fixes_a == fixes_b

    return {
        "ok": True,
        "deterministic": deterministic,
        "fingerprint": fingerprint_a,
        "build_fingerprint": fingerprint_a,
        "fixes_fingerprint": fixes_a,
        "builds_match": fingerprint_a == fingerprint_b,
        "fixes_match": fixes_a == fixes_b,
    }


def replay_meetingdev(events=None, instance=None):
    """按事件流重放六项修复，返回各环节结果。

    事件按 ``type`` 路由：
    ``device`` / ``switch`` / ``callback`` → 代际隔离；
    ``audio`` → 有理数重采样；
    ``subtitle`` → 字幕重排；
    ``bandwidth`` → 帧率恢复；
    ``rejoin`` → 会话恢复；
    ``members`` → 成员合并。
    """
    inst = instance if isinstance(instance, dict) and "config" in instance \
        else build_meetingdev(instance)
    if isinstance(events, dict):
        event_list = _as_list(
            events.get("events") or events.get("steps")
            or events.get("items"))
    elif isinstance(events, (list, tuple)):
        event_list = list(events)
    else:
        # 标量 / None：重放默认热插拔事件流。
        event_list = _default_switch_events()

    generation_events = []
    subtitle_events = []
    bandwidth_samples = []
    results = []
    rejoin_result = None
    member_result = None
    audio_result = None

    for index, event in enumerate(event_list):
        if not isinstance(event, dict):
            results.append({
                "index": index, "type": "unknown", "accepted": False,
                "reason": "malformed-event",
            })
            continue
        kind = str(event.get("type", "callback"))
        if kind in ("device", "switch", "callback", "enumerate"):
            generation_events.append(event)
            results.append({
                "index": index, "type": kind, "stage": "callback-generation",
                "accepted": True,
            })
        elif kind in ("audio", "resample"):
            audio_result = mtd_rational_resample(event)
            results.append({
                "index": index, "type": kind, "stage": "rational-resample",
                "accepted": True,
            })
        elif kind in ("subtitle", "subtitle_packet"):
            subtitle_events.append(event)
            results.append({
                "index": index, "type": kind, "stage": "subtitle-rebase",
                "accepted": True,
            })
        elif kind in ("bandwidth", "fps", "video"):
            bandwidth_samples.append(
                _as_number(event.get("bandwidth_kbps"), 0.0))
            results.append({
                "index": index, "type": kind, "stage": "framerate-recover",
                "accepted": True,
            })
        elif kind in ("rejoin", "resume"):
            rejoin_result = mtd_room_rejoin(event)
            results.append({
                "index": index, "type": kind, "stage": "room-rejoin",
                "accepted": True,
            })
        elif kind in ("members", "member_delta"):
            member_result = mtd_member_identity(event)
            results.append({
                "index": index, "type": kind, "stage": "member-identity",
                "accepted": True,
            })
        else:
            results.append({
                "index": index, "type": kind, "accepted": False,
                "reason": "unknown-event",
            })

    generation = mtd_callback_generation(generation_events) \
        if generation_events else mtd_callback_generation(
            _scenario_config(inst, "generation"))
    subtitle = mtd_subtitle_rebase(subtitle_events) \
        if subtitle_events else mtd_subtitle_rebase(
            _scenario_config(inst, "subtitle"))
    if bandwidth_samples:
        video = mtd_framerate_recover({
            "bandwidth": bandwidth_samples,
            "steps": len(bandwidth_samples),
            **_as_dict(_as_dict(inst.get("config")).get("video")),
        })
    else:
        video = mtd_framerate_recover(_scenario_config(inst, "video"))
    if rejoin_result is None:
        rejoin_result = mtd_room_rejoin(_scenario_config(inst, "session"))
    if member_result is None:
        member_result = mtd_member_identity(
            _scenario_config(inst, "members"))
    if audio_result is None:
        audio_result = mtd_rational_resample({
            "in_rate": inst["audio"]["device_rate"],
            "out_rate": inst["audio"]["mixer_rate"],
        })

    return {
        "ok": True,
        "event_count": len(event_list),
        "processed": len([item for item in results if item.get("accepted")]),
        "rejected": len([item for item in results
                         if not item.get("accepted")]),
        "results": results,
        "callback_generation": generation,
        "rational_resample": audio_result,
        "subtitle_rebase": subtitle,
        "framerate_recover": video,
        "room_rejoin": rejoin_result,
        "member_identity": member_result,
    }
