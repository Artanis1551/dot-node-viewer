using System.ComponentModel;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Threading;
using DotNodeViewer.App.ViewModels;

namespace DotNodeViewer.App.Views;

/// <summary>
/// A contextual properties sidebar that displays either the Model &amp; Graph Overview (when no node is selected)
/// or the Node Inspector (displaying typed attributes, activations, weights, and quantization parameters).
/// </summary>
public partial class PropertiesPanelView : UserControl
{
    private INotifyPropertyChanged? _subscribedVm;

    /// <summary>
    /// Initializes a new instance of the <see cref="PropertiesPanelView"/> class.
    /// </summary>
    public PropertiesPanelView()
    {
        InitializeComponent();
        DataContextChanged += OnDataContextChanged;
    }

    private void OnDataContextChanged(object? sender, EventArgs e)
    {
        if (_subscribedVm is not null)
        {
            _subscribedVm.PropertyChanged -= OnViewModelPropertyChanged;
            _subscribedVm = null;
        }

        if (DataContext is INotifyPropertyChanged npc)
        {
            _subscribedVm = npc;
            _subscribedVm.PropertyChanged += OnViewModelPropertyChanged;
        }
    }

    private void OnViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName is nameof(MainWindowViewModel.IsTensorInspectorOpen) or nameof(MainWindowViewModel.TensorInspector)
            && DataContext is MainWindowViewModel vm
            && vm.IsTensorInspectorOpen)
        {
            Dispatcher.UIThread.Post(
                () => PropertiesScrollViewer.Offset = new Vector(0, 0),
                DispatcherPriority.Loaded);
        }
    }
}

