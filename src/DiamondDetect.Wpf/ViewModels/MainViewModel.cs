using System.IO;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DiamondDetect.Core;
using DiamondDetect.Core.Abstractions;
using DiamondDetect.Core.Services;
using DiamondDetect.Wpf.Services;

namespace DiamondDetect.Wpf.ViewModels;

public partial class MainViewModel : ObservableObject
{
    // TabControl 内页面顺序；左侧栏显示顺序与 Ctrl+N 由 BuildNavigation 决定
    public const int NavDiamond = 0;
    public const int NavUniformity = 1;
    public const int NavDetect = 2;
    public const int NavResults = 3;
    public const int NavCorrect = 4;
    public const int NavRetrain = 5;
    public const int NavSettings = 6;

    private readonly AppSession _session;
    private readonly IInferenceEngine _engine;
    private readonly IPythonRuntimeHost _pythonHost;
    private readonly IConfigService _configService;

    private Action? _refreshResults;
    private Action? _refreshCorrection;
    private Action? _stopDetection;
    private Action? _stopDiamond;
    private Action? _stopUniformity;
    private Action? _stopTrain;

    public MainViewModel(
        AppSession session,
        IInferenceEngine engine,
        IPythonRuntimeHost pythonHost,
        IConfigService configService)
    {
        _session = session;
        _engine = engine;
        _pythonHost = pythonHost;
        _configService = configService;
        WindowTitle = $"钻石缺陷图像分类系统 {AppSession.AppVersion}{session.TitleSuffix}";
        StatusText = "正在初始化…";
        BuildNavigation();
    }

    public AppSession Session => _session;

    public IReadOnlyList<NavGroup> NavGroups { get; private set; } = [];
    public IReadOnlyList<NavItem> FooterNavItems { get; private set; } = [];

    private readonly List<NavItem> _pageNavItems = [];
    private NavItem? _correctionNav;

    private void BuildNavigation()
    {
        var cfg = _configService.Current;
        var showPlanned = cfg.UiShowPlannedModules ?? !_session.IsDeploy;
        var showOptional = showPlanned && cfg.UiShowOptionalModules;

        var correctionNav = new NavItem("误分类修正", NavCorrect, 4);
        _correctionNav = correctionNav;

        var groups = new List<NavGroup>
        {
            new("盘检测作业",
            [
                new("整盘检测", NavDiamond, 1),
                new("盘拼接与标定", "P1", "tile→整盘坐标拼接、圆心/半径与真实圆盘边界标定"),
            ]),
            new("盘质量评估",
            [
                new("均匀度分析", NavUniformity, 2),
                new("分区与环带统计", "P1", "内/中/外环与分区密度统计，依赖盘拼接"),
                new("盘质量报告", "P2", "盘级朝向占比、疏密与漏排扎堆看板，含阈值告警"),
                new("缺陷率统计", "P3", "断钻/局部破损缺陷率独立统计"),
                new("划痕/干摩擦诊断", "可选", "划痕与干摩擦代理诊断接口", optional: true),
            ]),
            new("判定与追溯",
            [
                new("判定规则", "P4", "OK/NG 规则与指标阈值标定（均匀度等只出连续分）"),
                new("批次履历", "P4", "盘号、批次与检测履历"),
                new("导出与 MES", "P4", "结果导出与车间 MES 对接"),
            ]),
            new("样本与模型",
            [
                new("结果管理", NavResults, 3),
                correctionNav,
                new("模型再训练", NavRetrain, 5),
                new("模型评测与发布", "迭代", "固定分层测试集、Macro-F1/点 Precision 门禁、晋升正式权重"),
            ]),
            new("辅助工具",
            [
                new("小图分类", NavDetect, 6),
                new("3D 磨损计量", "P5", "磨损、出露高度、共面活性尖，需 3D 传感", optional: true),
            ]),
        };

        var footer = new List<NavItem>
        {
            new("配方/盘种管理", "可选", "多盘种配方与多模型管理", optional: true),
            new("设置", NavSettings, 7),
        };

        bool Visible(NavItem item) => !item.IsPlanned || (item.IsOptional ? showOptional : showPlanned);

        NavGroups = groups
            .Select(g => new NavGroup(g.Header, g.Items.Where(Visible).ToList()))
            .Where(g => g.Items.Count > 0)
            .ToList();
        FooterNavItems = footer.Where(Visible).ToList();

        _pageNavItems.Clear();
        _pageNavItems.AddRange(NavGroups.SelectMany(g => g.Items).Concat(FooterNavItems).Where(i => !i.IsPlanned));
        SyncNavSelection();
    }

    partial void OnSelectedNavIndexChanged(int value) => SyncNavSelection();

    private void SyncNavSelection()
    {
        foreach (var item in _pageNavItems)
            item.IsSelected = item.TabIndex == SelectedNavIndex;
    }

    [RelayCommand]
    private void NavigateShortcut(object? param)
    {
        if (param is null || !int.TryParse(param.ToString(), out var key)) return;
        var item = _pageNavItems.FirstOrDefault(i => i.Shortcut == key);
        if (item?.TabIndex is { } idx)
            NavigateTo(idx);
    }

    [RelayCommand]
    private void NavigateItem(NavItem? item)
    {
        if (item?.TabIndex is { } idx)
            NavigateTo(idx);
    }

    public void AttachPageActions(
        Action refreshResults,
        Action refreshCorrection,
        Action stopDetection,
        Action stopDiamond,
        Action stopUniformity,
        Action stopTrain)
    {
        _refreshResults = refreshResults;
        _refreshCorrection = refreshCorrection;
        _stopDetection = stopDetection;
        _stopDiamond = stopDiamond;
        _stopUniformity = stopUniformity;
        _stopTrain = stopTrain;
    }

    [ObservableProperty]
    private string windowTitle = "";

    [ObservableProperty]
    private string statusText = "";

    [ObservableProperty]
    private int selectedNavIndex;

    [ObservableProperty]
    private string engineInfo = "引擎未加载";

    [ObservableProperty]
    private bool isBusy;

    public async Task InitializeAsync()
    {
        using var _ = LocalDiagnostics.Measure("engine.init");
        try
        {
            IsBusy = true;
            StatusText = "初始化 Python 运行时…";
            _pythonHost.Initialize();

            StatusText = "自动加载分类模型…";
            var cfg = _configService.Current;
            LocalDiagnostics.Configure(_session.AppRoot, cfg.EnableLocalDiagnostics);
            var root = _session.AppRoot;
            var pt = ResolvePath(root, cfg.PtPath);
            var onnx = PackLayout.ResolveOnnx(root, cfg.OnnxPath);
            if (string.IsNullOrEmpty(onnx))
                onnx = ResolvePath(root, cfg.OnnxPath);

            string msg;
            if (_session.IsDeploy)
            {
                msg = await Task.Run(() => _engine.Load(null, onnx, cfg.UseGpu));
            }
            else
            {
                msg = await Task.Run(() => _engine.Load(
                    File.Exists(pt) ? pt : null,
                    File.Exists(onnx) ? onnx : null,
                    cfg.UseGpu));
            }

            _session.Engine = _engine;
            var yolo = PackLayout.ResolveYolo(root, cfg.YoloPath);
            var yoloOk = File.Exists(yolo);
            EngineInfo = $"{_engine.Backend} / {_engine.Device} · 类别 {_engine.Classes.Count}"
                         + (yoloOk ? " · YOLO 已就绪" : " · 未找到 YOLO");
            StatusText = msg + (yoloOk ? "  ·  钻石检测权重已就绪" : "  ·  缺少 detect_weights/best.pt");
            _session.StatusText = StatusText;
            WriteStartupLog(root, msg, onnx, yolo, yoloOk);
            LocalDiagnostics.Event("engine.loaded", $"{_engine.Backend}/{_engine.Device};yolo={yoloOk}");
        }
        catch (Exception ex)
        {
            EngineInfo = "引擎未加载";
            StatusText = "启动加载失败: " + UserMessage.Format(ex).Split('\n')[0];
            _session.StatusText = StatusText;
            UserMessage.Error("启动失败", ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    public void NavigateTo(int index)
    {
        SelectedNavIndex = index;
        LocalDiagnostics.Event("nav", $"page={index}");
    }

    [RelayCommand]
    private void RefreshCurrent()
    {
        switch (SelectedNavIndex)
        {
            case NavResults:
                _refreshResults?.Invoke();
                StatusText = "已刷新结果列表";
                break;
            case NavCorrect:
                _refreshCorrection?.Invoke();
                StatusText = "已刷新修正列表";
                break;
            default:
                StatusText = "当前页无列表可刷新（结果/修正页可用 F5）";
                break;
        }
    }

    [RelayCommand]
    private void StopBusy()
    {
        _stopDetection?.Invoke();
        _stopDiamond?.Invoke();
        _stopUniformity?.Invoke();
        _stopTrain?.Invoke();
        StatusText = "已发送停止请求";
    }

    public void UpdateCorrectionBadge(int pending)
    {
        if (_correctionNav is not null)
            _correctionNav.Title = pending > 0 ? $"误分类修正 ({pending})" : "误分类修正";
    }

    private static string ResolvePath(string root, string? relative)
    {
        if (string.IsNullOrWhiteSpace(relative))
            return "";
        if (Path.IsPathRooted(relative))
            return relative;
        return Path.GetFullPath(Path.Combine(root, relative));
    }

    private void WriteStartupLog(string root, string engineMsg, string onnx, string yolo, bool yoloOk)
    {
        try
        {
            var dir = Path.Combine(root, "logs");
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "startup.txt"),
                $"time={DateTime.Now:O}\n" +
                $"deploy={_session.IsDeploy}\n" +
                $"appRoot={root}\n" +
                $"pythonHome={_pythonHost.PythonHome}\n" +
                $"pythonDll={_pythonHost.PythonDll}\n" +
                $"onnx={onnx} exists={File.Exists(onnx)}\n" +
                $"yolo={yolo} exists={yoloOk}\n" +
                $"engine={engineMsg}\n");
        }
        catch { /* ignore */ }
    }
}
