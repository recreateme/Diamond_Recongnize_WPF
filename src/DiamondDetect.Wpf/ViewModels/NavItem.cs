using CommunityToolkit.Mvvm.ComponentModel;

namespace DiamondDetect.Wpf.ViewModels;

/// <summary>左侧栏条目：TabIndex 为 null 表示规划占位（置灰不可点）。</summary>
public sealed partial class NavItem : ObservableObject
{
    public NavItem(string title, int tabIndex, int shortcut)
    {
        this.title = title;
        TabIndex = tabIndex;
        Shortcut = shortcut;
        Hint = $"Ctrl+{shortcut}";
    }

    public NavItem(string title, string roadmapTag, string hint, bool optional = false)
    {
        this.title = title;
        RoadmapTag = roadmapTag;
        Hint = $"规划中（{roadmapTag}）：{hint}";
        IsOptional = optional;
    }

    [ObservableProperty]
    private string title;

    [ObservableProperty]
    private bool isSelected;

    public int? TabIndex { get; }
    public int Shortcut { get; }
    public string RoadmapTag { get; } = "";
    public string Hint { get; }
    public bool IsOptional { get; }
    public bool IsPlanned => TabIndex is null;
}

public sealed class NavGroup
{
    public NavGroup(string header, IReadOnlyList<NavItem> items)
    {
        Header = header;
        Items = items;
    }

    public string Header { get; }
    public IReadOnlyList<NavItem> Items { get; }
}
