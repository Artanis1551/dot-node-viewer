using DotNodeViewer.Core.Abstractions;
using DotNodeViewer.Core.Ir;

namespace DotNodeViewer.Core.Tests;

/// <summary>
/// Unit tests for layout-free <see cref="GraphIndex.Search(Subgraph, string, int)"/> and
/// child-subgraph enumeration helpers (<see cref="GraphIndex.GetChildSubgraphs"/>, <see cref="GraphIndex.GetAllChildSubgraphs"/>).
/// </summary>
public sealed class SubgraphSearchAndNavigationTests
{
    private static Subgraph CreateSampleSubgraph(out Subgraph thenBranch, out Subgraph elseBranch, out Subgraph loopBody)
    {
        TensorDescriptor fp32 = new(DataType.Float32, TensorShape.Scalar);
        TensorEdge inputEdge = new("model_input_tensor", fp32, TensorKind.Activation);
        TensorEdge convWeight = new("conv0_weight", fp32, TensorKind.Initializer);
        TensorEdge convOut = new("conv0_output", fp32, TensorKind.Activation);
        TensorEdge reluOut = new("relu0_output", fp32, TensorKind.Activation);
        TensorEdge finalOut = new("final_logits", fp32, TensorKind.Activation);

        thenBranch = new Subgraph("then_branch", [], [], [], []);
        elseBranch = new Subgraph("else_branch", [], [], [], []);
        loopBody = new Subgraph("loop_body", [], [], [], []);

        GraphNode convNode = new(
            "backbone_conv_0",
            new OperatorInfo("Conv", OperatorCategory.Layer),
            Inputs: [new NodePort("X", [inputEdge]), new NodePort("W", [convWeight])],
            Outputs: [new NodePort("Y", [convOut])],
            Attributes: []);

        GraphNode reluNode = new(
            "head_act_1",
            new OperatorInfo("Relu", OperatorCategory.Activation),
            Inputs: [new NodePort("X", [convOut])],
            Outputs: [new NodePort("Y", [reluOut])],
            Attributes: []);

        GraphNode ifNode = new(
            "branch_if_2",
            new OperatorInfo("If", OperatorCategory.ControlFlow),
            Inputs: [new NodePort("cond", [reluOut])],
            Outputs: [new NodePort("out", [finalOut])],
            Attributes:
            [
                new NodeAttribute("then_branch", new AttributeValue.Graph(thenBranch)),
                new NodeAttribute("else_branch", new AttributeValue.Graph(elseBranch)),
                new NodeAttribute("branches", new AttributeValue.GraphList([thenBranch, loopBody])),
            ]);

        return new Subgraph(
            "main",
            Nodes: [convNode, reluNode, ifNode],
            Tensors: [inputEdge, convWeight, convOut, reluOut, finalOut],
            Inputs: [new GraphPort("boundary_in", [inputEdge])],
            Outputs: [new GraphPort("boundary_out", [finalOut])]);
    }

    [Test]
    public async Task Search_MatchesNodeNameOpTypeCategoryTensorAndBoundaryPorts()
    {
        Subgraph root = CreateSampleSubgraph(out _, out _, out _);
        GraphIndex index = new(root);

        IReadOnlyList<SubgraphSearchMatch> byNode = index.Search("backbone_conv_0");
        await Assert.That(byNode.Count).IsEqualTo(1);
        await Assert.That(byNode[0].Kind).IsEqualTo(SubgraphSearchMatchKind.NodeName);
        await Assert.That(byNode[0].Node?.Name).IsEqualTo("backbone_conv_0");

        IReadOnlyList<SubgraphSearchMatch> byOp = index.Search("relu");
        await Assert.That(byOp.Any(m => m.Kind == SubgraphSearchMatchKind.OperatorType && m.Node?.Name == "head_act_1")).IsTrue();

        IReadOnlyList<SubgraphSearchMatch> byCategory = index.Search("ControlFlow");
        await Assert.That(byCategory.Count).IsEqualTo(1);
        await Assert.That(byCategory[0].Kind).IsEqualTo(SubgraphSearchMatchKind.OperatorCategory);
        await Assert.That(byCategory[0].Node?.Name).IsEqualTo("branch_if_2");

        IReadOnlyList<SubgraphSearchMatch> byTensor = index.Search("conv0_weight");
        await Assert.That(byTensor.Count).IsEqualTo(1);
        await Assert.That(byTensor[0].Kind).IsEqualTo(SubgraphSearchMatchKind.TensorName);
        await Assert.That(byTensor[0].Tensor?.Name).IsEqualTo("conv0_weight");

        IReadOnlyList<SubgraphSearchMatch> byBoundaryPort = index.Search("boundary_");
        await Assert.That(byBoundaryPort.Count).IsEqualTo(2);
        await Assert.That(byBoundaryPort.Any(m => m.Kind == SubgraphSearchMatchKind.BoundaryPort && m.IsGraphInput)).IsTrue();
        await Assert.That(byBoundaryPort.Any(m => m.Kind == SubgraphSearchMatchKind.BoundaryPort && !m.IsGraphInput)).IsTrue();
    }

    [Test]
    public async Task Search_RespectsMaxResultsAndEmptyQueries()
    {
        Subgraph root = CreateSampleSubgraph(out _, out _, out _);

        await Assert.That(GraphIndex.Search(root, "").Count).IsEqualTo(0);
        await Assert.That(GraphIndex.Search(root, "   ").Count).IsEqualTo(0);
        await Assert.That(GraphIndex.Search(root, "o", maxResults: 0).Count).IsEqualTo(0);

        IReadOnlyList<SubgraphSearchMatch> limited = GraphIndex.Search(root, "0", maxResults: 2);
        await Assert.That(limited.Count).IsEqualTo(2);
    }

    [Test]
    public async Task Search_RanksExactAndNameMatchesAheadOfWeakerMatchesRegardlessOfGraphOrder()
    {
        TensorDescriptor fp32 = new(DataType.Float32, TensorShape.Scalar);
        TensorEdge reluTensor = new("relu_out", fp32, TensorKind.Activation);

        static GraphNode MakeNode(string name, string op, TensorEdge? output = null) => new(
            name,
            new OperatorInfo(op, OperatorCategory.Layer),
            Inputs: [],
            Outputs: output is null ? [] : [new NodePort("Y", [output])],
            Attributes: []);

        Subgraph root = new(
            "ranked",
            Nodes:
            [
                MakeNode("conv_relu_fused", "Fused"),
                MakeNode("plain", "Other", reluTensor),
                MakeNode("x", "Relu"),
                MakeNode("relu", "Op"),
            ],
            Tensors: [reluTensor],
            Inputs: [],
            Outputs: []);

        IReadOnlyList<SubgraphSearchMatch> ranked = GraphIndex.Search(root, "relu");
        string?[] names = [.. ranked.Select(m => m.Node?.Name)];
        await Assert.That(names.SequenceEqual(["relu", "x", "conv_relu_fused", "plain"])).IsTrue();

        IReadOnlyList<SubgraphSearchMatch> top = GraphIndex.Search(root, "relu", maxResults: 1);
        await Assert.That(top.Count).IsEqualTo(1);
        await Assert.That(top[0].Node?.Name).IsEqualTo("relu");
    }

    [Test]
    public async Task ChildSubgraphs_EnumeratesGraphAndGraphListAttributes()
    {
        Subgraph root = CreateSampleSubgraph(out Subgraph thenBranch, out Subgraph elseBranch, out Subgraph loopBody);
        GraphIndex index = new(root);

        IReadOnlyList<ChildSubgraphReference> allChildren = index.GetAllChildSubgraphs();
        await Assert.That(allChildren.Count).IsEqualTo(4);

        await Assert.That(allChildren[0].AttributeName).IsEqualTo("then_branch");
        await Assert.That(allChildren[0].Subgraph).IsEqualTo(thenBranch);
        await Assert.That(allChildren[0].IndexInList).IsNull();

        await Assert.That(allChildren[1].AttributeName).IsEqualTo("else_branch");
        await Assert.That(allChildren[1].Subgraph).IsEqualTo(elseBranch);
        await Assert.That(allChildren[1].IndexInList).IsNull();

        await Assert.That(allChildren[2].AttributeName).IsEqualTo("branches");
        await Assert.That(allChildren[2].Subgraph).IsEqualTo(thenBranch);
        await Assert.That(allChildren[2].IndexInList).IsEqualTo(0);

        await Assert.That(allChildren[3].AttributeName).IsEqualTo("branches");
        await Assert.That(allChildren[3].Subgraph).IsEqualTo(loopBody);
        await Assert.That(allChildren[3].IndexInList).IsEqualTo(1);

        // Node without child subgraph attributes returns empty
        await Assert.That(GraphIndex.GetChildSubgraphs(root.Nodes[0]).Count).IsEqualTo(0);
    }
}
