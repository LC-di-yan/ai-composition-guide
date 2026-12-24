"""API 响应映射层测试。

对应文档：《数据模型与接口.md》§2.6 / §3.2

这里只锁定映射层自身的契约：``FrameSnapshot`` → 响应体的字段翻译。
不依赖图像栈（cv2 / torch），全部用桩件构造快照。
"""

from __future__ import annotations

from aicg.api.mappers import snapshot_to_response
from aicg.schemas import (
    ActionCommand,
    ActionType,
    CalibrationResult,
    CompositionPattern,
    CompositionResult,
    FrameSnapshot,
    PerceptionResult,
    StabilizedCommand,
    Subject,
    SubjectSource,
)


def _snapshot(calibration: CalibrationResult | None = None) -> FrameSnapshot:
    subject = Subject(
        subject_id="s0",
        label="person",
        bbox=(0.3, 0.2, 0.6, 0.9),
        confidence=0.9,
        is_primary=True,
        source=SubjectSource.AUTO,
    )
    perception = PerceptionResult(
        frame_id=1,
        timestamp_ms=1000,
        frame_size=(480, 640),
        subjects=[subject],
        backend="stub",
    )
    composition = CompositionResult(
        composition_score=72.5,
        pattern=CompositionPattern.RULE_OF_THIRDS,
        pattern_label="右三分",
        shot_size_label="七分身",
    )
    raw = ActionCommand(
        action=ActionType.HOLD,
        magnitude_text="保持",
        magnitude_raw=0.0,
        is_hold=True,
        confidence=1.0,
    )
    command = StabilizedCommand(command=raw, raw_command=raw, is_changed=True)
    return FrameSnapshot(
        frame_id=1,
        timestamp_ms=1000,
        frame_size=(480, 640),
        perception=perception,
        composition=composition,
        command=command,
        calibration=calibration,
    )


def test_calibration_maps_real_schema_fields():
    """校准分支必须读 ``CalibrationResult`` 的真实字段。

    此前分支读取 ``method`` / ``ideal_distance_m`` / ``advice`` / ``confidence``
    等不存在的属性；一旦快照附带校准结果，要么 AttributeError，要么静默吐 None。
    """
    cal = CalibrationResult(
        current_distance_m=2.1,
        min_distance_m=2.0,
        max_distance_m=5.0,
        position_ratio=0.3,
        is_in_range=True,
        advice_text="距离合适",
        error_margin=0.52,
        degraded=False,
    )
    resp = snapshot_to_response(_snapshot(calibration=cal))

    out = resp["calibration"]
    assert out["method"] == "bbox_height_ratio"
    assert out["current_distance_m"] == 2.1
    assert out["min_distance_m"] == 2.0
    assert out["max_distance_m"] == 5.0
    assert out["position_ratio"] == 0.3
    assert out["is_in_range"] is True
    assert out["advice"] == "距离合适"
    assert out["error_margin_m"] == 0.52
    assert out["degraded"] is False
    # 旧版本臆造的字段名不应再出现在响应里
    assert "ideal_distance_m" not in out
    assert "confidence" not in out


def test_calibration_block_absent_when_none():
    """未附带校准结果时，响应里不应出现 ``calibration`` 块。"""
    resp = snapshot_to_response(_snapshot(calibration=None))
    assert "calibration" not in resp
