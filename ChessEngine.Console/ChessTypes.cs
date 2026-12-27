namespace ChessEngine;

public static class Piece
{
    public const int None = 0;
    // Белые фигуры 1 .. 6
    public const int Pawn = 1;
    public const int Knight = 2;
    public const int Bishop = 3;
    public const int Rook = 4;
    public const int Queen = 5;
    public const int King = 6;

    // Чёрные фигуры: -1 .. -6
    public const int BlackPawn = -1;
    public const int BlackKnight = -2;
    public const int BlackBishop = -3;
    public const int BlackRook = -4;
    public const int BlackQueen = -5;
    public const int BlackKing = -6;

    public static int Type(int piece) => piece < 0 ? -piece : piece;
    public static bool IsWhite(int piece) => piece > 0;
    public static bool IsBlack(int piece) => piece < 0;
}

public enum MoveFlag : byte
{
    Normal = 0,
    DoublePawnPush = 1,
    EnPassant = 2,
    CastleKingSide = 3,
    CastleQueenSide = 4,
    Promotion = 5
}

// Компактный ход (4 байта, Zero-Allocation)
public readonly struct Move
{
    private readonly int _data;

    public int From => _data & 0x3F;                  // 0..63 (6 бит)
    public int To => (_data >> 6) & 0x3F;             // 0..63 (6 бит)
    public int PromotionPiece => (_data >> 12) & 0x7; // 0..6  (3 бита)
    public MoveFlag Flag => (MoveFlag)((_data >> 15) & 0x7); // (3 бита)

    public Move(int from, int to, MoveFlag flag = MoveFlag.Normal, int promotionPiece = 0)
    {
        _data = from | (to << 6) | (promotionPiece << 12) | ((int)flag << 15);
    }

    public static Move Null => default;
    public bool IsNull => _data == 0;

    public override string ToString()
    {
        string f = $"{(char)('a' + (From % 8))}{From / 8 + 1}";
        string t = $"{(char)('a' + (To % 8))}{To / 8 + 1}";
        string p = Flag == MoveFlag.Promotion ? PromotionPiece switch
        {
            Piece.Queen => "q",
            Piece.Rook => "r",
            Piece.Bishop => "b",
            Piece.Knight => "n",
            _ => ""
        } : "";
        return f + t + p;
    }
}

// Снимок состояния перед ходом для мгновенного UnmakeMove
public struct UndoState
{
    public int CapturedPiece;
    public int CastleRights;    // Битовая маска: 1=K, 2=Q, 4=k, 8=q
    public int EnPassantSquare; // -1 если нет, иначе 0..63
    public int HalfMoveClock;
    public ulong ZobristHash;
}
