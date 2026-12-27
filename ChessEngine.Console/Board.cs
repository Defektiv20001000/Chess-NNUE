namespace ChessEngine;

public class Board
{
    public const string StartFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    public readonly int[] Squares = new int[64];
    public bool IsWhiteTurn { get; private set; }
    public int CastleRights { get; private set; }    // 1=K, 2=Q, 4=k, 8=q
    public int EnPassantSquare { get; private set; } // -1 или 0..63
    public int HalfMoveClock { get; private set; }
    public ulong Hash { get; private set; }
    public NeuralNet? Net { get; set; }

    public int WhiteKingSq { get; private set; }
    public int BlackKingSq { get; private set; }

    // Счётчики лёгких и тяжёлых фигур для мгновенной проверки HasNonPawnMaterial() за O(1)
    private int _whiteNonPawnCount;
    private int _blackNonPawnCount;

    // История для UnmakeMove и проверки повторений (без выделения памяти)
    private readonly UndoState[] _history = new UndoState[1024];
    private int _ply = 0;

    private static readonly int[] CastleMask = new int[64];

    // Предрасчитанные таблицы ходов и лучей для 64 клеток (без делений и проверок границ)
    private static readonly int[][] KnightTargets = new int[64][];
    private static readonly int[][] KingTargets = new int[64][];
    private static readonly int[][][] RookRays = new int[64][][];
    private static readonly int[][][] BishopRays = new int[64][][];

    static Board()
    {
        Array.Fill(CastleMask, 15);
        CastleMask[0] &= ~2; // a1 -> убираем Q
        CastleMask[4] &= ~3; // e1 -> убираем K и Q
        CastleMask[7] &= ~1; // h1 -> убираем K
        CastleMask[56] &= ~8; // a8 -> убираем q
        CastleMask[60] &= ~12;// e8 -> убираем k и q
        CastleMask[63] &= ~4; // h8 -> убираем k

        (int dx, int dy)[] knightDirs = { (-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1) };
        (int dx, int dy)[] kingDirs = { (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1) };
        (int dx, int dy)[] rookDirs = { (-1, 0), (1, 0), (0, -1), (0, 1) };
        (int dx, int dy)[] bishopDirs = { (-1, -1), (-1, 1), (1, -1), (1, 1) };

        for (int sq = 0; sq < 64; sq++)
        {
            int x = sq & 7;
            int y = sq >> 3;

            var kList = new List<int>(8);
            foreach (var (dx, dy) in knightDirs)
            {
                int nx = x + dx, ny = y + dy;
                if ((uint)nx < 8 && (uint)ny < 8)
                    kList.Add((ny << 3) | nx);
            }
            KnightTargets[sq] = kList.ToArray();

            var kingList = new List<int>(8);
            foreach (var (dx, dy) in kingDirs)
            {
                int nx = x + dx, ny = y + dy;
                if ((uint)nx < 8 && (uint)ny < 8)
                    kingList.Add((ny << 3) | nx);
            }
            KingTargets[sq] = kingList.ToArray();

            RookRays[sq] = new int[4][];
            for (int d = 0; d < 4; d++)
            {
                var ray = new List<int>(7);
                int nx = x + rookDirs[d].dx, ny = y + rookDirs[d].dy;
                while ((uint)nx < 8 && (uint)ny < 8)
                {
                    ray.Add((ny << 3) | nx);
                    nx += rookDirs[d].dx;
                    ny += rookDirs[d].dy;
                }
                RookRays[sq][d] = ray.ToArray();
            }

            BishopRays[sq] = new int[4][];
            for (int d = 0; d < 4; d++)
            {
                var ray = new List<int>(7);
                int nx = x + bishopDirs[d].dx, ny = y + bishopDirs[d].dy;
                while ((uint)nx < 8 && (uint)ny < 8)
                {
                    ray.Add((ny << 3) | nx);
                    nx += bishopDirs[d].dx;
                    ny += bishopDirs[d].dy;
                }
                BishopRays[sq][d] = ray.ToArray();
            }
        }
    }

    public Board(string fen = StartFen)
    {
        LoadFen(fen);
    }

    public void LoadFen(string fen)
    {
        Array.Clear(Squares);
        _ply = 0;
        CastleRights = 0;
        EnPassantSquare = -1;
        HalfMoveClock = 0;
        _whiteNonPawnCount = 0;
        _blackNonPawnCount = 0;

        string[] parts = fen.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        int x = 0, y = 7;

        foreach (char c in parts[0])
        {
            if (c == '/') { y--; x = 0; }
            else if (char.IsDigit(c)) { x += c - '0'; }
            else
            {
                int piece = c switch
                {
                    'P' => Piece.Pawn,
                    'N' => Piece.Knight,
                    'B' => Piece.Bishop,
                    'R' => Piece.Rook,
                    'Q' => Piece.Queen,
                    'K' => Piece.King,
                    'p' => Piece.BlackPawn,
                    'n' => Piece.BlackKnight,
                    'b' => Piece.BlackBishop,
                    'r' => Piece.BlackRook,
                    'q' => Piece.BlackQueen,
                    'k' => Piece.BlackKing,
                    _ => Piece.None
                };
                int sq = (y << 3) | x;
                Squares[sq] = piece;
                if (piece == Piece.King) WhiteKingSq = sq;
                else if (piece == Piece.BlackKing) BlackKingSq = sq;
                else if (piece >= Piece.Knight && piece <= Piece.Queen) _whiteNonPawnCount++;
                else if (piece <= -Piece.Knight && piece >= -Piece.Queen) _blackNonPawnCount++;
                x++;
            }
        }

        IsWhiteTurn = parts[1] == "w";

        if (parts[2] != "-")
        {
            if (parts[2].Contains('K')) CastleRights |= 1;
            if (parts[2].Contains('Q')) CastleRights |= 2;
            if (parts[2].Contains('k')) CastleRights |= 4;
            if (parts[2].Contains('q')) CastleRights |= 8;
        }

        if (parts[3] != "-")
        {
            int epX = parts[3][0] - 'a';
            int epY = parts[3][1] - '1';
            EnPassantSquare = (epY << 3) | epX;
        }

        if (parts.Length > 4 && int.TryParse(parts[4], out int hmc))
            HalfMoveClock = hmc;

        Hash = ComputeFullHash();
        Net?.RefreshAccumulator(this);
    }

    private ulong ComputeFullHash()
    {
        ulong h = 0;
        for (int sq = 0; sq < 64; sq++)
        {
            int p = Squares[sq];
            if (p != Piece.None) h ^= Zobrist.PieceKeys[p + 6, sq];
        }
        h ^= Zobrist.CastleKeys[CastleRights];
        if (EnPassantSquare != -1) h ^= Zobrist.EnPassantFileKeys[EnPassantSquare & 7];
        if (!IsWhiteTurn) h ^= Zobrist.SideToMoveKey;
        return h;
    }

    // --- ВЫПОЛНЕНИЕ И ОТКАТ ХОДА (ZERO-ALLOCATION) ---

    public void MakeMove(Move move, bool updateNet = true)
    {
        int from = move.From;
        int to = move.To;
        int piece = Squares[from];
        int captured = Squares[to];

        if (updateNet)
            Net?.PushMove(move, piece, captured, IsWhiteTurn);

        _history[_ply++] = new UndoState
        {
            CapturedPiece = captured,
            CastleRights = CastleRights,
            EnPassantSquare = EnPassantSquare,
            HalfMoveClock = HalfMoveClock,
            ZobristHash = Hash
        };

        Hash ^= Zobrist.CastleKeys[CastleRights];
        if (EnPassantSquare != -1) Hash ^= Zobrist.EnPassantFileKeys[EnPassantSquare & 7];

        EnPassantSquare = -1;
        HalfMoveClock = (Piece.Type(piece) == Piece.Pawn || captured != Piece.None) ? 0 : HalfMoveClock + 1;

        if (captured != Piece.None)
        {
            Hash ^= Zobrist.PieceKeys[captured + 6, to];
            if (captured >= Piece.Knight && captured <= Piece.Queen) _whiteNonPawnCount--;
            else if (captured <= -Piece.Knight && captured >= -Piece.Queen) _blackNonPawnCount--;
        }

        Squares[from] = Piece.None;
        Hash ^= Zobrist.PieceKeys[piece + 6, from];

        int placedPiece = piece;
        if (move.Flag == MoveFlag.Promotion)
        {
            placedPiece = IsWhiteTurn ? move.PromotionPiece : -move.PromotionPiece;
            if (IsWhiteTurn) _whiteNonPawnCount++;
            else _blackNonPawnCount++;
        }

        Squares[to] = placedPiece;
        Hash ^= Zobrist.PieceKeys[placedPiece + 6, to];

        if (piece == Piece.King) WhiteKingSq = to;
        else if (piece == Piece.BlackKing) BlackKingSq = to;

        switch (move.Flag)
        {
            case MoveFlag.DoublePawnPush:
                EnPassantSquare = IsWhiteTurn ? from + 8 : from - 8;
                Hash ^= Zobrist.EnPassantFileKeys[EnPassantSquare & 7];
                break;

            case MoveFlag.EnPassant:
                int capPawnSq = IsWhiteTurn ? to - 8 : to + 8;
                int capPawn = Squares[capPawnSq];
                Squares[capPawnSq] = Piece.None;
                Hash ^= Zobrist.PieceKeys[capPawn + 6, capPawnSq];
                break;

            case MoveFlag.CastleKingSide:
                MoveRook(IsWhiteTurn ? 7 : 63, IsWhiteTurn ? 5 : 61);
                break;

            case MoveFlag.CastleQueenSide:
                MoveRook(IsWhiteTurn ? 0 : 56, IsWhiteTurn ? 3 : 59);
                break;
        }

        CastleRights &= CastleMask[from] & CastleMask[to];
        Hash ^= Zobrist.CastleKeys[CastleRights];

        IsWhiteTurn = !IsWhiteTurn;
        Hash ^= Zobrist.SideToMoveKey;
    }

    private void MoveRook(int rookFrom, int rookTo)
    {
        int rook = Squares[rookFrom];
        Squares[rookFrom] = Piece.None;
        Squares[rookTo] = rook;
        Hash ^= Zobrist.PieceKeys[rook + 6, rookFrom];
        Hash ^= Zobrist.PieceKeys[rook + 6, rookTo];
    }

    public void UnmakeMove(Move move, bool updateNet = true)
    {
        if (updateNet)
            Net?.PopMove();

        UndoState state = _history[--_ply];
        IsWhiteTurn = !IsWhiteTurn;

        int from = move.From;
        int to = move.To;
        int movedPiece;
        if (move.Flag == MoveFlag.Promotion)
        {
            movedPiece = IsWhiteTurn ? Piece.Pawn : Piece.BlackPawn;
            if (IsWhiteTurn) _whiteNonPawnCount--;
            else _blackNonPawnCount--;
        }
        else
        {
            movedPiece = Squares[to];
        }
        int captured = state.CapturedPiece;
        if (captured != Piece.None)
        {
            if (captured >= Piece.Knight && captured <= Piece.Queen) _whiteNonPawnCount++;
            else if (captured <= -Piece.Knight && captured >= -Piece.Queen) _blackNonPawnCount++;
        }
        Squares[from] = movedPiece;
        Squares[to] = captured;
        if (movedPiece == Piece.King) WhiteKingSq = from;
        else if (movedPiece == Piece.BlackKing) BlackKingSq = from;
        if (move.Flag == MoveFlag.EnPassant)
        {
            int capPawnSq = IsWhiteTurn ? to - 8 : to + 8;
            Squares[capPawnSq] = IsWhiteTurn ? Piece.BlackPawn : Piece.Pawn;
        }
        else if (move.Flag == MoveFlag.CastleKingSide)
        {
            int rFrom = IsWhiteTurn ? 7 : 63, rTo = IsWhiteTurn ? 5 : 61;
            Squares[rFrom] = Squares[rTo];
            Squares[rTo] = Piece.None;
        }
        else if (move.Flag == MoveFlag.CastleQueenSide)
        {
            int rFrom = IsWhiteTurn ? 0 : 56, rTo = IsWhiteTurn ? 3 : 59;
            Squares[rFrom] = Squares[rTo];
            Squares[rTo] = Piece.None;
        }
        CastleRights = state.CastleRights;
        EnPassantSquare = state.EnPassantSquare;
        HalfMoveClock = state.HalfMoveClock;
        Hash = state.ZobristHash;
    }
    // --- ПРОВЕРКА АТАКИ НА КЛЕТКУ (1D ЛУЧИ И ТАБЛИЦЫ) ---
    public bool IsSquareAttacked(int sq, bool byWhite)
    {
        int x = sq & 7;
        int y = sq >> 3;
        // 1. Пешки
        int pawnDir = byWhite ? -1 : 1;
        int enemyPawn = byWhite ? Piece.Pawn : Piece.BlackPawn;
        int py = y + pawnDir;
        if ((uint)py < 8)
        {
            int rowOffset = py << 3;
            if (x > 0 && Squares[rowOffset + x - 1] == enemyPawn) return true;
            if (x < 7 && Squares[rowOffset + x + 1] == enemyPawn) return true;
        }
        // 2. Кони
        int enemyKnight = byWhite ? Piece.Knight : Piece.BlackKnight;
        int[] kTargets = KnightTargets[sq];
        for (int i = 0; i < kTargets.Length; i++)
            if (Squares[kTargets[i]] == enemyKnight)
                return true;
        // 3. Король
        int enemyKing = byWhite ? Piece.King : Piece.BlackKing;
        int[] kingTargets = KingTargets[sq];
        for (int i = 0; i < kingTargets.Length; i++)
            if (Squares[kingTargets[i]] == enemyKing)
                return true;
        // 4. Ладьи и Ферзи (прямые лучи)
        int enemyRook = byWhite ? Piece.Rook : Piece.BlackRook;
        int enemyQueen = byWhite ? Piece.Queen : Piece.BlackQueen;
        int[][] rRays = RookRays[sq];
        for (int d = 0; d < 4; d++)
        {
            int[] ray = rRays[d];
            for (int i = 0; i < ray.Length; i++)
            {
                int p = Squares[ray[i]];
                if (p != Piece.None)
                {
                    if (p == enemyRook || p == enemyQueen) return true;
                    break;
                }
            }
        }
        // 5. Слоны и Ферзи (диагональные лучи)
        int enemyBishop = byWhite ? Piece.Bishop : Piece.BlackBishop;
        int[][] bRays = BishopRays[sq];
        for (int d = 0; d < 4; d++)
        {
            int[] ray = bRays[d];
            for (int i = 0; i < ray.Length; i++)
            {
                int p = Squares[ray[i]];
                if (p != Piece.None)
                {
                    if (p == enemyBishop || p == enemyQueen) return true;
                    break;
                }
            }
        }
        return false;
    }
    public bool IsInCheck(bool whiteKing)
    {
        int kingSq = whiteKing ? WhiteKingSq : BlackKingSq;
        return IsSquareAttacked(kingSq, !whiteKing);
    }
    // --- ГЕНЕРАТОР ЛЕГАЛЬНЫХ ХОДОВ ---
    public int GenerateLegalMoves(Span<Move> buffer, bool capturesOnly = false)
    {
        Span<Move> pseudoMoves = stackalloc Move[256];
        int pseudoCount = GeneratePseudoLegalMoves(pseudoMoves, capturesOnly);
        int legalCount = 0;
        bool usWhite = IsWhiteTurn;
        for (int i = 0; i < pseudoCount; i++)
        {
            Move m = pseudoMoves[i];
            // Отключаем обновление нейросети при проверке легальности (ускоряет поиск в 2-3 раза)
            MakeMove(m, updateNet: false);
            if (!IsInCheck(usWhite))
                buffer[legalCount++] = m;
            UnmakeMove(m, updateNet: false);
        }
        return legalCount;
    }
    private int GeneratePseudoLegalMoves(Span<Move> moves, bool capturesOnly)
    {
        int count = 0;
        bool white = IsWhiteTurn;
        for (int sq = 0; sq < 64; sq++)
        {
            int p = Squares[sq];
            if (p == Piece.None || (white ? p < 0 : p > 0)) continue;
            int type = Piece.Type(p);
            if (type == Piece.Pawn)
            {
                int x = sq & 7;
                int y = sq >> 3;
                int dir = white ? 1 : -1;
                int startRank = white ? 1 : 6;
                int promoRank = white ? 7 : 0;
                int forwardSq = ((y + dir) << 3) | x;
                if (!capturesOnly && Squares[forwardSq] == Piece.None)
                {
                    if (y + dir == promoRank)
                        AddPromotions(moves, ref count, sq, forwardSq);
                    else
                    {
                        moves[count++] = new Move(sq, forwardSq);
                        int doubleSq = ((y + 2 * dir) << 3) | x;
                        if (y == startRank && Squares[doubleSq] == Piece.None)
                            moves[count++] = new Move(sq, doubleSq, MoveFlag.DoublePawnPush);
                    }
                }
                for (int dx = -1; dx <= 1; dx += 2)
                {
                    int nx = x + dx;
                    if ((uint)nx >= 8) continue;
                    int capSq = ((y + dir) << 3) | nx;
                    int target = Squares[capSq];
                    if (target != Piece.None && (white ? target < 0 : target > 0))
                    {
                        if (y + dir == promoRank) AddPromotions(moves, ref count, sq, capSq);
                        else moves[count++] = new Move(sq, capSq);
                    }
                    else if (capSq == EnPassantSquare)
                    {
                        moves[count++] = new Move(sq, capSq, MoveFlag.EnPassant);
                    }
                }
            }
            else if (type == Piece.Knight)
            {
                int[] kTargets = KnightTargets[sq];
                for (int i = 0; i < kTargets.Length; i++)
                {
                    int to = kTargets[i];
                    int target = Squares[to];
                    if (target == Piece.None)
                    {
                        if (!capturesOnly) moves[count++] = new Move(sq, to);
                    }
                    else if (white ? target < 0 : target > 0)
                    {
                        moves[count++] = new Move(sq, to);
                    }
                }
            }
            else if (type == Piece.King)
            {
                int[] kingTargets = KingTargets[sq];
                for (int i = 0; i < kingTargets.Length; i++)
                {
                    int to = kingTargets[i];
                    int target = Squares[to];
                    if (target == Piece.None)
                    {
                        if (!capturesOnly) moves[count++] = new Move(sq, to);
                    }
                    else if (white ? target < 0 : target > 0)
                    {
                        moves[count++] = new Move(sq, to);
                    }
                }
                // Рокировка
                if (!capturesOnly)
                {
                    if (white && sq == 4)
                    {
                        if ((CastleRights & 1) != 0 && Squares[5] == 0 && Squares[6] == 0 &&
                        !IsSquareAttacked(4, false) && !IsSquareAttacked(5, false) && !IsSquareAttacked(6, false))
                            moves[count++] = new Move(4, 6, MoveFlag.CastleKingSide);
                        if ((CastleRights & 2) != 0 && Squares[3] == 0 && Squares[2] == 0 && Squares[1] == 0 &&
                        !IsSquareAttacked(4, false) && !IsSquareAttacked(3, false) && !IsSquareAttacked(2, false))
                            moves[count++] = new Move(4, 2, MoveFlag.CastleQueenSide);
                    }
                    else if (!white && sq == 60)
                    {
                        if ((CastleRights & 4) != 0 && Squares[61] == 0 && Squares[62] == 0 &&
                        !IsSquareAttacked(60, true) && !IsSquareAttacked(61, true) && !IsSquareAttacked(62, true))
                            moves[count++] = new Move(60, 62, MoveFlag.CastleKingSide);
                        if ((CastleRights & 8) != 0 && Squares[59] == 0 && Squares[58] == 0 && Squares[57] == 0 &&
                        !IsSquareAttacked(60, true) && !IsSquareAttacked(59, true) && !IsSquareAttacked(58, true))
                            moves[count++] = new Move(60, 58, MoveFlag.CastleQueenSide);
                    }
                }
            }
            else
            {
                if (type == Piece.Rook || type == Piece.Queen)
                    AddSlidingMoves(moves, ref count, sq, RookRays[sq], white, capturesOnly);
                if (type == Piece.Bishop || type == Piece.Queen)
                    AddSlidingMoves(moves, ref count, sq, BishopRays[sq], white, capturesOnly);
            }
        }
        return count;
    }
    private void AddPromotions(Span<Move> moves, ref int count, int from, int to)
    {
        moves[count++] = new Move(from, to, MoveFlag.Promotion, Piece.Queen);
        moves[count++] = new Move(from, to, MoveFlag.Promotion, Piece.Rook);
        moves[count++] = new Move(from, to, MoveFlag.Promotion, Piece.Bishop);
        moves[count++] = new Move(from, to, MoveFlag.Promotion, Piece.Knight);
    }
    private void AddSlidingMoves(Span<Move> moves, ref int count, int from,
    int[][] rays, bool white, bool capturesOnly)
    {
        for (int d = 0; d < 4; d++)
        {
            int[] ray = rays[d];
            for (int i = 0; i < ray.Length; i++)
            {
                int to = ray[i];
                int target = Squares[to];
                if (target == Piece.None)
                {
                    if (!capturesOnly) moves[count++] = new Move(from, to);
                }
                else
                {
                    if (white ? target < 0 : target > 0)
                        moves[count++] = new Move(from, to);
                    break;
                }
            }
        }
    }
    // Проверка за O(1), есть ли у текущей стороны фигуры кроме короля и пешек
    public bool HasNonPawnMaterial() => IsWhiteTurn ? _whiteNonPawnCount > 0 : _blackNonPawnCount > 0;
    // Пустой ход (передача очереди хода без движения фигур) для Null-Move Pruning
    public int MakeNullMove()
    {
        int oldEp = EnPassantSquare;
        if (EnPassantSquare != -1)
        {
            Hash ^= Zobrist.EnPassantFileKeys[EnPassantSquare & 7];
            EnPassantSquare = -1;
        }
        IsWhiteTurn = !IsWhiteTurn;
        Hash ^= Zobrist.SideToMoveKey;
        return oldEp;
    }
    public void UnmakeNullMove(int oldEp)
    {
        IsWhiteTurn = !IsWhiteTurn;
        Hash ^= Zobrist.SideToMoveKey;
        if (oldEp != -1)
        {
            EnPassantSquare = oldEp;
            Hash ^= Zobrist.EnPassantFileKeys[oldEp & 7];
        }
    }
    // --- ПРОВЕРКА НИЧЬИХ ---
    public bool IsDraw()
    {
        if (HalfMoveClock >= 100) return true;
        int limit = Math.Max(0, _ply - HalfMoveClock);
        for (int i = _ply - 2; i >= limit; i -= 2)
            if (_history[i].ZobristHash == Hash)
                return true;
        return false;
    }
}