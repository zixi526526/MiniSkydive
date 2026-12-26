# ADR 001 · Gemini HTTP 优先使用原生 REST

2026-12-26 · 记录现有实现（基线 `8fe0711`）

## 背景与选择

桌面任务需要逐轮发送截图、尽快获取动作，并在反思时读取结构化结果。Gemini HTTP 预设采用原生 REST，让传输层直接处理媒体分辨率、思考配置、流式响应及用量元数据。保留 `openai_compat` 供兼容端点使用。Gemini Live 的双向音视频会话不在本决策范围内。

## 实现边界

- [客户端](../../src/skydive_agent/llm/client.py) 负责模型路由与传输选择。[原生传输层](../../src/skydive_agent/llm/gemini_native.py) 负责消息转换、参数兼容性回退、流式解析和用量归一化。
- [端点识别](../../src/skydive_agent/llm/gemini_http.py) 与[配置](../../src/skydive_agent/config.py) 约束凭据使用范围。切换服务商或自定义网关时不得静默沿用旧密钥。测试记录不保存密钥、带凭据的 URL 或完整请求体。
- 使用原生接口增加了协议维护工作。更换模型或代理后需验证图像输入、反思 JSON、参数回退、用量字段和切换端点时的密钥隔离。

## 验证入口

[原生协议测试](../../tests/test_gemini_native.py) · [客户端接线测试](../../tests/test_gemini_client_native_wiring.py) · [设置与隔离测试](../../tests/test_gemini_http_settings.py) · [架构与需求](../ARD.md)
