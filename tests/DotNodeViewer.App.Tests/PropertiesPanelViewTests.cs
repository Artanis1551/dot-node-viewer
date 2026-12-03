using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.VisualTree;
using DotNodeViewer.App.ViewModels;
using DotNodeViewer.App.Views;
using DotNodeViewer.Layout;

namespace DotNodeViewer.App.Tests;

/// <summary>
/// Headless UI tests for <see cref="PropertiesPanelView"/> verifying weight tensor inspection bindings
/// without requiring a <see cref="Window"/> ancestor (ensuring Browser/SingleView compatibility).
/// </summary>
public sealed class PropertiesPanelViewTests
{
    [Before(Test)]
    public void SetUp()
    {
        HeadlessAppSession.EnsureInitialized();
    }

    [Test]
    public async Task PropertiesPanelView_InspectTensorButton_OpensAndClosesWithoutWindowAncestor()
    {
        await HeadlessAppSession.DispatchAsync(async () =>
        {
            string modelPath = ResolveFixturePath("onnx/tiny_cnn_dynamic_batch.onnx");
            MainWindowViewModel vm = new();
            await vm.LoadModelAsync(modelPath);
            await Assert.That(vm.HasError).IsFalse();

            // Host PropertiesPanelView in a Window whose DataContext is null so bindings cannot rely on $parent[Window].
            PropertiesPanelView panel = new() { DataContext = vm };
            Window host = new()
            {
                Width = 380,
                Height = 720,
                DataContext = null,
                Content = panel
            };
            host.Show();

            VisualNode? convNode = vm.CurrentLayout?.Nodes.FirstOrDefault(
                n => n.GraphNode is not null && n.GraphNode.Inputs.Any(p => p.Tensors.Any(t => t.Data is not null)));
            await Assert.That(convNode).IsNotNull();

            vm.SelectedNode = convNode;
            host.Measure(new Size(380, 720));
            host.Arrange(new Rect(0, 0, 380, 720));
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();

            ScrollViewer? scrollViewer = panel.FindControl<ScrollViewer>("PropertiesScrollViewer");
            await Assert.That(scrollViewer).IsNotNull();
            scrollViewer!.Offset = new Vector(0, 120);

            Button? inspectButton = panel.GetVisualDescendants()
                .OfType<Button>()
                .FirstOrDefault(b => b.IsVisible && AutomationProperties.GetName(b) == "Inspect Tensor Weights");

            await Assert.That(inspectButton).IsNotNull();
            await Assert.That(inspectButton!.Command).IsNotNull();
            await Assert.That(inspectButton.Command!.CanExecute(inspectButton.CommandParameter)).IsTrue();

            inspectButton.Command.Execute(inspectButton.CommandParameter);

            // Allow async InspectTensorCommand and Dispatcher.UIThread.Post scroll-to-top to complete
            for (int i = 0; i < 20 && vm.TensorInspector?.IsLoading != false; i++)
            {
                await Task.Delay(25);
                Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            }

            Avalonia.Threading.Dispatcher.UIThread.RunJobs();

            await Assert.That(vm.IsTensorInspectorOpen).IsTrue();
            await Assert.That(vm.TensorInspector).IsNotNull();
            await Assert.That(vm.TensorInspector!.HasData).IsTrue();
            await Assert.That(vm.TensorInspector.PreviewValues.Count).IsGreaterThan(0);
            await Assert.That(scrollViewer.Offset.Y).IsEqualTo(0.0);

            Button? closeButton = panel.GetVisualDescendants()
                .OfType<Button>()
                .FirstOrDefault(b => AutomationProperties.GetAutomationId(b) == "CloseTensorInspectorButton");

            await Assert.That(closeButton).IsNotNull();
            await Assert.That(closeButton!.Command).IsNotNull();
            closeButton.Command!.Execute(closeButton.CommandParameter);

            await Assert.That(vm.IsTensorInspectorOpen).IsFalse();
            await Assert.That(vm.TensorInspector).IsNull();
            host.Close();
        });
    }

    [Test]
    public async Task TensorInspectorViewModel_NaNInfStatusText_FormatsAllStates()
    {
        TensorInspectorViewModel vm = new();
        await Assert.That(vm.NaNInfStatusText).IsEqualTo("None");

        vm.HasNaN = true;
        await Assert.That(vm.NaNInfStatusText).IsEqualTo("NaN");

        vm.HasInfinity = true;
        await Assert.That(vm.NaNInfStatusText).IsEqualTo("NaN + Inf");

        vm.HasNaN = false;
        await Assert.That(vm.NaNInfStatusText).IsEqualTo("Inf");
    }

    private static string ResolveFixturePath(string relative)
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir) && !File.Exists(Path.Combine(dir, "dot-node-viewer.sln")))
        {
            dir = Path.GetDirectoryName(dir);
        }

        if (string.IsNullOrEmpty(dir))
        {
            throw new DirectoryNotFoundException("Could not locate repository root containing dot-node-viewer.sln.");
        }

        return Path.Combine(dir, "tests", "DotNodeViewer.Core.Tests", "Fixtures", relative);
    }
}
