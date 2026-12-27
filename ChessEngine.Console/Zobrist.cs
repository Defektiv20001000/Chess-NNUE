namespace ChessEngine;

public static class Zobrist
{
    // Индексы фигур: смещаем -6..+6 на +6 -> получаем 0..12
    public static readonly ulong[,] PieceKeys = new ulong[13, 64];
    public static readonly ulong[] CastleKeys = new ulong[16];
    public static readonly ulong[] EnPassantFileKeys = new ulong[8];
    public static readonly ulong SideToMoveKey;

    static Zobrist()
    {
        // Фиксированный seed гарантирует одинаковые хэши при каждом запуске
        var rng = new Random(1070372);

        for (int p = 0; p < 13; p++)
            for (int sq = 0; sq < 64; sq++)
                PieceKeys[p, sq] = NextUInt64(rng);

        for (int i = 0; i < 16; i++)
            CastleKeys[i] = NextUInt64(rng);

        for (int f = 0; f < 8; f++)
            EnPassantFileKeys[f] = NextUInt64(rng);

        SideToMoveKey = NextUInt64(rng);
    }

    private static ulong NextUInt64(Random rng)
    {
        byte[] buffer = new byte[8];
        rng.NextBytes(buffer);
        return BitConverter.ToUInt64(buffer, 0);
    }
}