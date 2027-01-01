# 参与贡献（Contributing Guide）

**简体中文** | [English](CONTRIBUTING.en.md)

欢迎贡献代码与算法改进！请保持核心轻量、安全，并与 Kairoden Lab 可选插件架构保持兼容。

## 架构底线
- **零强耦合重型依赖**：核心寻优仅依赖 Python `3.10+` 与 `numpy`；`pyaedt`、`scipy` 等均需按需懒加载。
- **严禁 `eval()` / `exec()`**：所有用户或 Agent 传入的数学/约束表达式必须经由 `hfss_opt/safe_expr.py`。
- **仅监听本地回环**：`server.py` 保持绑定 `127.0.0.1` 并做 Origin 校验，禁止 CORS `*`。
- **运行态与源码分离**：优化结果统一存放在 `HFSS_OPT_HOME` 或系统标准用户目录，不得提交进 Git。
- **双语文档同步**：改动面向用户的文档或界面时，请同步更新中英文版本。

## 本地检查命令

```bash
python -m py_compile server.py mcp_plugin.py hfss_opt/*.py hfss_opt/algorithms/*.py
python -m unittest -v tests/test_hfss_opt_v2.py
```

## 许可协议
所有贡献均按 **MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`）发布。
