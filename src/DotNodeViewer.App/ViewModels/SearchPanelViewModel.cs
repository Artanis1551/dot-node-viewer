using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;
using DotNodeViewer.Layout;

namespace DotNodeViewer.App.ViewModels;

/// <summary>
/// Specifies the category of a search match item.
/// </summary>
public enum SearchResultCategory
{
    /// <summary>
    /// Matched an operator node name or instance identifier.
    /// </summary>
    Node,

    /// <summary>
    /// Matched an operator type name (e.g., <c>Conv</c>, <c>Relu</c>).
    /// </summary>
    Operator,

    /// <summary>
    /// Matched an operator semantic category (e.g., <c>Convolution</c>, <c>Activation</c>).
    /// </summary>
    Category,

    /// <summary>
    /// Matched a connected input, output, or weight tensor name.
    /// </summary>
    Tensor,
}

/// <summary>
/// Represents a single match item produced by searching across the active subgraph layout.
/// </summary>
public sealed class SearchResultItem
{
    /// <summary>
    /// Initializes a new instance of the <see cref="SearchResultItem"/> class.
    /// </summary>
    /// <param name="title">The primary headline text for the search result.</param>
    /// <param name="subtitle">The secondary description or context for the search result.</param>
    /// <param name="category">The category of the search match.</param>
    /// <param name="targetNode">The target <see cref="VisualNode"/> to center and select upon navigation.</param>
    /// <param name="categoryBrushKey">The resource brush key for the category accent badge.</param>
    /// <param name="matchedTensorName">The optional tensor name that produced the match.</param>
    public SearchResultItem(
        string title,
        string subtitle,
        SearchResultCategory category,
        VisualNode targetNode,
        string categoryBrushKey,
        string? matchedTensorName = null)
    {
        Title = title;
        Subtitle = subtitle;
        Category = category;
        TargetNode = targetNode;
        CategoryBrushKey = categoryBrushKey;
        MatchedTensorName = matchedTensorName;
    }

    /// <summary>
    /// Gets the primary headline text for the search result.
    /// </summary>
    public string Title { get; }

    /// <summary>
    /// Gets the secondary description or context for the search result.
    /// </summary>
    public string Subtitle { get; }

    /// <summary>
    /// Gets the match category.
    /// </summary>
    public SearchResultCategory Category { get; }

    /// <summary>
    /// Gets the friendly display name of the match category.
    /// </summary>
    public string CategoryDisplayName => Category switch
    {
        SearchResultCategory.Node => "Node",
        SearchResultCategory.Operator => "Op Type",
        SearchResultCategory.Category => "Category",
        SearchResultCategory.Tensor => "Tensor",
        _ => "Match"
    };

    /// <summary>
    /// Gets the target <see cref="VisualNode"/> to center and select upon navigation.
    /// </summary>
    public VisualNode TargetNode { get; }

    /// <summary>
    /// Gets the resource brush key for the category accent badge.
    /// </summary>
    public string CategoryBrushKey { get; }

    /// <summary>
    /// Gets the matched tensor name, or <see langword="null"/> if not a tensor match.
    /// </summary>
    public string? MatchedTensorName { get; }
}

/// <summary>
/// ViewModel managing fast categorized search and filter queries across the active subgraph.
/// </summary>
public sealed partial class SearchPanelViewModel : ObservableObject
{
    private const int MaxResults = 50;

    [ObservableProperty]
    private string _query = string.Empty;

    [ObservableProperty]
    private bool _isOpen;

    [ObservableProperty]
    private SearchResultItem? _selectedResult;

    [ObservableProperty]
    private int _resultCount;

    [ObservableProperty]
    private bool _hasResults;

    [ObservableProperty]
    private string _statusMessage = string.Empty;

    /// <summary>
    /// Action invoked when a search result is activated for canvas navigation.
    /// </summary>
    public Action<VisualNode>? NavigateToNodeRequested { get; set; }

    /// <summary>
    /// Gets the collection of search results matching the current query.
    /// </summary>
    public ObservableCollection<SearchResultItem> Results { get; } = new();

    /// <summary>
    /// Executes a search query across the specified <paramref name="layout"/> using <see cref="GraphIndex.Search(Subgraph, string, int)"/>.
    /// </summary>
    /// <param name="layout">The active positioned layout to search.</param>
    public void PerformSearch(VisualSubgraphLayout? layout)
    {
        Results.Clear();
        SelectedResult = null;

        if (layout is null || string.IsNullOrWhiteSpace(Query))
        {
            IsOpen = false;
            HasResults = false;
            ResultCount = 0;
            StatusMessage = string.Empty;
            return;
        }

        IReadOnlyList<SubgraphSearchMatch> coreMatches = GraphIndex.Search(layout.Subgraph, Query, MaxResults);

        Dictionary<GraphNode, VisualNode> visualByGraphNode = new(ReferenceEqualityComparer.Instance);
        Dictionary<GraphPort, VisualNode> visualByBoundaryPort = new(ReferenceEqualityComparer.Instance);
        for (int i = 0; i < layout.Nodes.Count; i++)
        {
            VisualNode vn = layout.Nodes[i];
            if (vn.GraphNode is not null)
            {
                visualByGraphNode.TryAdd(vn.GraphNode, vn);
            }
            else if (vn.BoundaryPort is not null)
            {
                visualByBoundaryPort.TryAdd(vn.BoundaryPort, vn);
            }
        }

        for (int i = 0; i < coreMatches.Count && Results.Count < MaxResults; i++)
        {
            SubgraphSearchMatch match = coreMatches[i];
            if (match.Node is not null && visualByGraphNode.TryGetValue(match.Node, out VisualNode? nodeVisual))
            {
                string opType = nodeVisual.Title;
                string nodeName = match.Node.Name;
                string categoryName = nodeVisual.Category.ToString();
                string brushKey = $"OpCategory{nodeVisual.Category}Brush";

                SearchResultItem? item = match.Kind switch
                {
                    SubgraphSearchMatchKind.NodeName => new SearchResultItem(
                        title: nodeName,
                        subtitle: $"Operator: {opType} ({categoryName})",
                        category: SearchResultCategory.Node,
                        targetNode: nodeVisual,
                        categoryBrushKey: brushKey),
                    SubgraphSearchMatchKind.OperatorType => new SearchResultItem(
                        title: opType,
                        subtitle: $"Instance: {nodeName} ({categoryName})",
                        category: SearchResultCategory.Operator,
                        targetNode: nodeVisual,
                        categoryBrushKey: brushKey),
                    SubgraphSearchMatchKind.OperatorCategory => new SearchResultItem(
                        title: nodeName,
                        subtitle: $"Category: {categoryName} ({opType})",
                        category: SearchResultCategory.Category,
                        targetNode: nodeVisual,
                        categoryBrushKey: brushKey),
                    SubgraphSearchMatchKind.TensorName => new SearchResultItem(
                        title: nodeName,
                        subtitle: $"Tensor: {match.Tensor?.Name ?? match.MatchedText}",
                        category: SearchResultCategory.Tensor,
                        targetNode: nodeVisual,
                        categoryBrushKey: brushKey,
                        matchedTensorName: match.Tensor?.Name ?? match.MatchedText),
                    _ => null,
                };

                if (item is not null)
                {
                    Results.Add(item);
                }
            }
            else if (match.BoundaryPort is not null && visualByBoundaryPort.TryGetValue(match.BoundaryPort, out VisualNode? portVisual))
            {
                string brushKey = $"OpCategory{portVisual.Category}Brush";
                string matchedTensor = match.Tensor?.Name ?? match.MatchedText ?? match.BoundaryPort.Name;
                Results.Add(new SearchResultItem(
                    title: portVisual.Title,
                    subtitle: $"Boundary Tensor: {matchedTensor}",
                    category: SearchResultCategory.Tensor,
                    targetNode: portVisual,
                    categoryBrushKey: brushKey,
                    matchedTensorName: matchedTensor));
            }
        }

        ResultCount = Results.Count;
        HasResults = Results.Count > 0;
        IsOpen = true;
        StatusMessage = HasResults ? $"{ResultCount} match{(ResultCount == 1 ? string.Empty : "es")}" : "No matching nodes found";
        SelectedResult = Results.FirstOrDefault();
    }

    /// <summary>
    /// Selects and navigates to the specified search result.
    /// </summary>
    /// <param name="item">The search result to activate.</param>
    [RelayCommand]
    public void SelectResult(SearchResultItem? item)
    {
        if (item is null)
        {
            return;
        }

        NavigateToNodeRequested?.Invoke(item.TargetNode);
        IsOpen = false;
    }

    /// <summary>
    /// Clears the query and closes the search results popup.
    /// </summary>
    [RelayCommand]
    public void ClearSearch()
    {
        Query = string.Empty;
        Results.Clear();
        SelectedResult = null;
        IsOpen = false;
        HasResults = false;
        ResultCount = 0;
        StatusMessage = string.Empty;
    }

    /// <summary>
    /// Selects the next item in the search results list.
    /// </summary>
    public void SelectNext()
    {
        if (Results.Count == 0)
        {
            return;
        }

        int index = SelectedResult is not null ? Results.IndexOf(SelectedResult) : -1;
        index = (index + 1) % Results.Count;
        SelectedResult = Results[index];
    }

    /// <summary>
    /// Selects the previous item in the search results list.
    /// </summary>
    public void SelectPrevious()
    {
        if (Results.Count == 0)
        {
            return;
        }

        int index = SelectedResult is not null ? Results.IndexOf(SelectedResult) : 0;
        index = (index - 1 + Results.Count) % Results.Count;
        SelectedResult = Results[index];
    }

    /// <summary>
    /// Confirms the current selection and navigates to it.
    /// </summary>
    public void ConfirmSelection()
    {
        if (SelectedResult is not null)
        {
            SelectResult(SelectedResult);
        }
    }
}

