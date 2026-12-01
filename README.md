# pairwise-meeting-device-replug

## 领域

应用开发

## 主题

会议客户端设备热插拔与音视频时基

## 说明

设备切换按回调代际隔离、重采样按有理数插值、字幕按时基重排。

## 目录

- `cross/__init__.py`
- `cross/meetingdev.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_meetingdev.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
