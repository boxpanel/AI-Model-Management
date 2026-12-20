# -*- coding: utf-8 -*-
"""车牌字符集与格式校验（与客户端 app/plate.py 保持一致）。"""
from __future__ import annotations

PLATE_CHARS = (
    "#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新"
    "学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"
)
PROVINCES = set("京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新")
SUFFIX = set("挂学警领使港澳")
COLORS = ["黑色", "蓝色", "绿色", "白色", "黄色"]
MEAN, STD = 0.588, 0.193
INPUT_W, INPUT_H = 168, 48

# 目标检测类别（与客户端 app/detector.py 的 KEEP_CLASSES / CN_NAMES 保持一致）
DET_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "traffic light", "stop sign", "road_sign",
]

# 车牌检测（YOLO-pose）类别，顺序与 yolo26s-plate-detect.pt 一致：0=单层 1=双层
PLATE_DET_CLASSES = ["single", "double"]

_CHAR_ID = {ch: i for i, ch in enumerate(PLATE_CHARS)}


def text_ok(text: str) -> bool:
    """严格校验：省份简称 + 字母 + 4~5 位字母数字（7 位普通牌 / 8 位新能源牌）。"""
    if not text or len(text) not in (7, 8):
        return False
    if text[0] not in PROVINCES:
        return False
    if not ("A" <= text[1] <= "Z"):
        return False
    body = text[2:]
    for ch in body:
        if not ("0" <= ch <= "9" or "A" <= ch <= "Z" or ch in SUFFIX):
            return False
    if len(text) == 8 and any(ch in SUFFIX for ch in body):
        return False
    return sum(ch.isdigit() for ch in text) >= 2


def encode(text: str) -> list[int]:
    """把车牌文本编码为字符索引序列，含未知字符时抛 ValueError。"""
    out = []
    for ch in text:
        if ch not in _CHAR_ID:
            raise ValueError(f"未知字符：{ch}")
        out.append(_CHAR_ID[ch])
    return out
