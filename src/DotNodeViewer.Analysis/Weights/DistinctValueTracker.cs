namespace DotNodeViewer.Analysis.Weights;

/// <summary>
/// A bounded open-addressing set of distinct <see cref="double"/> values (compared by value, with <c>-0.0</c> equal to <c>0.0</c>).
/// Once the cap is exceeded the set stops tracking, which makes the steady-state cost of high-cardinality tensors a single flag check.
/// </summary>
internal sealed class DistinctValueTracker
{
    private readonly int _cap;
    private readonly ulong[] _slots;
    private readonly int _shift;
    private bool _hasZero;
    private int _count;

    public DistinctValueTracker(int cap)
    {
        _cap = Math.Max(1, cap);
        int size = 16;
        int bits = 4;
        while (size < _cap * 2)
        {
            size <<= 1;
            bits++;
        }

        _slots = new ulong[size];
        _shift = 64 - bits;
    }

    /// <summary>Gets a value indicating whether more than the cap of distinct values was observed.</summary>
    public bool IsCapped { get; private set; }

    /// <summary>Gets the number of distinct values tracked (at most the cap).</summary>
    public int Count => _count;

    /// <summary>Adds a finite value.</summary>
    public void Add(double value)
    {
        if (IsCapped)
        {
            return;
        }

        if (value == 0.0)
        {
            if (!_hasZero)
            {
                _hasZero = true;
                Increment();
            }

            return;
        }

        ulong bits = BitConverter.DoubleToUInt64Bits(value);
        int index = (int)((bits * 0x9E37_79B9_7F4A_7C15UL) >> _shift);
        int mask = _slots.Length - 1;
        while (true)
        {
            ulong slot = _slots[index];
            if (slot == 0)
            {
                _slots[index] = bits;
                Increment();
                return;
            }

            if (slot == bits)
            {
                return;
            }

            index = (index + 1) & mask;
        }
    }

    private void Increment()
    {
        _count++;
        if (_count > _cap)
        {
            IsCapped = true;
            _count = _cap;
        }
    }
}
