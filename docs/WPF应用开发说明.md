# WPF 应用开发说明

面向在本仓库改界面 / Bridge 的开发者。  
产品功能与算法见 [应用功能与算法说明.md](应用功能与算法说明.md)；算法目录见 `python_core/README.md`；契约见 [CONTRACTS.md](CONTRACTS.md)。

---

## 1. 解决方案结构

```
DiamondDetect.sln
├── DiamondDetect.Wpf      # Views / ViewModels / Themes（UI）
├── DiamondDetect.Core     # AppConfig、DetectionResult、ResultStore、接口
└── DiamondDetect.Bridge   # pythonnet、SAHI、TrainRunner
```

原则：**UI 不写 softmax / 有效类决策；算法只改 `python_core`（尤其 `inference_common.py`）。** 应用对外 3 类，见 [CONTRACTS.md](CONTRACTS.md)。

---

## 2. 页面与导航

分组名称与快捷键以 [应用功能与算法说明.md](应用功能与算法说明.md) §2 为准。本表只记录 Tab 索引，供改代码时对照。

| Tab 索引（`MainViewModel.Nav*`） | 页面 | View | 左侧分组 | 快捷键 |
|------|------|------|------|------|
| 0 `NavDiamond` | 整盘检测 | `DiamondDetectView` | 盘检测作业 | Ctrl+1 |
| 1 `NavUniformity` | 均匀度分析 | `UniformityView` | 盘质量评估 | Ctrl+2 |
| 2 `NavDetect` | 小图分类 | `DetectionView` | 辅助工具 | Ctrl+6 |
| 3 `NavResults` | 结果管理 | `ResultsView` | 样本与模型 | Ctrl+3 |
| 4 `NavCorrect` | 误分类修正 | `CorrectionView` | 样本与模型 | Ctrl+4 |
| 5 `NavRetrain` | 模型再训练 | `RetrainView` | 样本与模型 | Ctrl+5 |
| 6 `NavSettings` | 设置 | `SettingsPage` | 底部固定 | Ctrl+7 |

左侧栏为数据驱动：`MainViewModel.BuildNavigation()` 生成 `NavGroups` / `FooterNavItems`（`NavItem`：`TabIndex` 为 null 即规划占位，置灰不可点）。**Tab 索引与左侧显示顺序、快捷键解耦**：调整分组或把占位转正只改 `BuildNavigation`，不动 `TabControl` 顺序；跨页跳转仍用 `NavigateTo(MainViewModel.NavResults)` 等常量。占位显示受 `ui_show_planned_modules` / `ui_show_optional_modules` 控制。

跨页共享：`AppSession` + `ResultStore`（DI 单例）。

快捷键：`Ctrl+1…7` 按左侧显示顺序导航（`NavigateShortcutCommand`），`F5` 刷新结果/修正，`Esc` 停止长任务。

均匀度算法：`python_core/diamond_uniformity.py`，Bridge：`IUniformityAnalyzer` / `PythonUniformityAnalyzer`。

---

## 3. MVVM 与线程

- 绑定属性 / `RelayCommand`（CommunityToolkit.Mvvm）。
- 长任务：`Task.Run` + `IProgress` + `CancellationToken`；顶栏 `IsBusy` 与进度条联动。
- **禁止**在后台线程直接改 UI 控件；通过属性变更或 `Dispatcher`。
- 缩略图请走 `Services/ThumbnailCache`（解码限幅 + LRU），勿全分辨率 `BitmapImage`。
- 结果列表刷新走增量同步（`ResultsViewModel.ApplyRowsIncremental`），避免筛选时整表重建。
- 弹窗文案优先 `UserMessage`（附常见排查提示）。
- Bridge 契约版本：`DiamondDetect.Core.BridgeApi.Version`。
- 本地诊断：`LocalDiagnostics` + 配置项 `enable_local_diagnostics`（默认关）。
---

## 4. Bridge 要点

| 类型 | 作用 |
|------|------|
| `PythonRuntimeHost` | 定位 Conda、`PYTHONHOME`、初始化 pythonnet、`sys.path` + `setup_ort_dll_paths` |
| `PythonInferenceEngine` | `inference_engine` / `inference_engine_onnx` |
| `PythonSahiPipeline` | `sahi_detector` 逐图处理；`should_stop` 协作取消；完整模式写 `summary.csv`（`SahiSummaryCsv`） |
| `CancellationBridge` | 将 `CancellationToken` 暴露为 Python `should_stop()` |
| `ProcessTrainRunner` | 子进程 `train.py` |

环境变量：

- `DIAMOND_PYTHON_HOME` / `DIAMOND_PYTHON_DLL`
- `DEFECTS_DEPLOY=1` 机台
- `DEFECTS_VERIFY=1` 或 `--verify` 无 GUI 验收

分类决策在 Python `inference_common`（有效 3 类 argmax）；UI / 修正页类别列表来自 `IInferenceEngine.Classes`。
---

## 5. 新增功能页步骤

1. 在 `Views/` 建 UserControl，在 `ViewModels/` 建 VM。
2. `App.xaml.cs` 注册单例。
3. `MainWindow.xaml` 的 `TabControl` **末尾**追加 TabItem，code-behind 设 `DataContext`；`MainViewModel` 新增对应 `Nav*` 常量（= Tab 索引）。
4. 在 `MainViewModel.BuildNavigation()` 中把对应规划占位改为 `new NavItem(标题, Nav*, 快捷键)`，或在目标分组新增条目；快捷键按左侧显示顺序调整，并同步 [应用功能与算法说明.md](应用功能与算法说明.md) §2 与操作手册。

---

## 6. 调试建议

```powershell
$env:DIAMOND_PYTHON_HOME = "D:\Software\MiniAnaconda\envs\cv-yolo"
dotnet run --project src\DiamondDetect.Wpf
```

- 先看状态栏是否「模型加载成功」。
- Bridge 异常看 Output / 弹窗；ORT 问题优先查 DLL 路径。
- 未处理异常会落盘到 `logs/crash_*.txt`。
---

## 7. 发布

见 [打包部署说明.md](打包部署说明.md)。日常只改 UI：`scripts\publish_wpf.ps1`。
