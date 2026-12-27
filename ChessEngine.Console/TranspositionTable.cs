namespace ChessEngine;

public enum BoundType : byte
{
    Exact = 0, // Точная оценка
    Alpha = 1, // Верхняя граница (не смогли улучшить альфу)
    Beta = 2   // Нижняя граница (произошло бета-отсечение)
}

public struct TTEntry
{
    public ulong Key;
    public int Score;
    public Move BestMove;
    public byte Depth;
    public BoundType Flag;
}

public class TranspositionTable
{
    private readonly TTEntry[] _entries;
    private readonly ulong _mask;

    // sizeMB — размер таблицы в мегабайтах (по умолчанию 64 МБ)
    public TranspositionTable(int sizeMB = 64)
    {
        int entrySize = System.Runtime.InteropServices.Marshal.SizeOf<TTEntry>();
        int count = (sizeMB * 1024 * 1024) / entrySize;

        // Округляем вниз до степени двойки для быстрого поиска индекса через & _mask
        int powerOfTwo = 1;
        while (powerOfTwo * 2 <= count)
            powerOfTwo *= 2;

        _entries = new TTEntry[powerOfTwo];
        _mask = (ulong)(powerOfTwo - 1);
    }

    public void Clear() => Array.Clear(_entries);

    public bool Probe(ulong hash, out TTEntry entry)
    {
        entry = _entries[hash & _mask];
        return entry.Key == hash;
    }

    public void Store(ulong hash, int score, Move bestMove, int depth, BoundType flag)
    {
        ref TTEntry entry = ref _entries[hash & _mask];

        // Перезаписываем, если ячейка пуста или новая глубина больше/равна старой
        if (entry.Key == 0 || depth >= entry.Depth)
        {
            entry.Key = hash;
            entry.Score = score;
            entry.BestMove = bestMove;
            entry.Depth = (byte)depth;
            entry.Flag = flag;
        }
    }
}
