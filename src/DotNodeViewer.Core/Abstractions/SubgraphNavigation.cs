using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Abstractions;

/// <summary>
/// Classifies the field or element that produced a <see cref="SubgraphSearchMatch"/>.
/// </summary>
public enum SubgraphSearchMatchKind
{
    /// <summary>
    /// Matched a <see cref="GraphNode.Name"/>.
    /// </summary>
    NodeName,

    /// <summary>
    /// Matched an <see cref="OperatorInfo.Name"/>.
    /// </summary>
    OperatorType,

    /// <summary>
    /// Matched an <see cref="OperatorInfo.Category"/> name.
    /// </summary>
    OperatorCategory,

    /// <summary>
    /// Matched a connected <see cref="TensorEdge.Name"/> on an operator node or boundary port.
    /// </summary>
    TensorName,

    /// <summary>
    /// Matched a subgraph boundary <see cref="GraphPort.Name"/>.
    /// </summary>
    BoundaryPort,
}

/// <summary>
/// Represents a single layout-free search match within a <see cref="Subgraph"/>.
/// </summary>
/// <param name="Kind">One of the enumeration values describing what matched the query.</param>
/// <param name="Node">The matched <see cref="GraphNode"/>, or <see langword="null"/> for boundary-port matches.</param>
/// <param name="Tensor">The matched <see cref="TensorEdge"/> when <paramref name="Kind"/> is <see cref="SubgraphSearchMatchKind.TensorName"/>; otherwise, <see langword="null"/>.</param>
/// <param name="BoundaryPort">The matched <see cref="GraphPort"/> when matching a subgraph input or output boundary port.</param>
/// <param name="IsGraphInput"><see langword="true"/> when <paramref name="BoundaryPort"/> is a subgraph input; <see langword="false"/> for outputs or non-boundary matches.</param>
/// <param name="MatchedText">The specific identifier or label text that matched the query.</param>
public sealed record SubgraphSearchMatch(
    SubgraphSearchMatchKind Kind,
    GraphNode? Node,
    TensorEdge? Tensor = null,
    GraphPort? BoundaryPort = null,
    bool IsGraphInput = false,
    string? MatchedText = null);

/// <summary>
/// Describes a child <see cref="DotNodeViewer.Core.Ir.Subgraph"/> referenced by a <see cref="GraphNode"/> attribute
/// (via <see cref="AttributeValue.Graph"/> or <see cref="AttributeValue.GraphList"/>).
/// </summary>
/// <param name="AttributeName">The name of the <see cref="NodeAttribute"/> that holds the child subgraph.</param>
/// <param name="Subgraph">The referenced child <see cref="DotNodeViewer.Core.Ir.Subgraph"/>.</param>
/// <param name="IndexInList">The zero-based index when sourced from <see cref="AttributeValue.GraphList"/>, or <see langword="null"/> for <see cref="AttributeValue.Graph"/>.</param>
public sealed record ChildSubgraphReference(
    string AttributeName,
    Subgraph Subgraph,
    int? IndexInList = null);
