using System.Diagnostics;

namespace ChessEngine;

public static class BootstrapTeacher
{
    private static readonly int[] MaterialValues = { 0, 100, 320, 330, 500, 900, 0 };

    private static readonly int[] PawnPst = {
         0,  0,  0,  0,  0,  0,  0,  0,
         5, 10, 10,-20,-20, 10, 10,  5,
         5, -5,-10,  0,  0,-10, -5,  5,
         0,  0,  0, 20, 20,  0,  0,  0,
         5,  5, 10, 25, 25, 10,  5,  5,
        10, 10, 20, 30, 30, 20, 10, 10,
        50, 50, 50, 50, 50, 50, 50, 50,
         0,  0,  0,  0,  0,  0,  0,  0
    };

    private static readonly int[] KnightPst = {
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50
    };

    private static readonly int[] BishopPst = {
        -20,-10,-10,-10,-10,-10,-10,-20,
        -10,  5,  0,  0,  0,  0,  5,-10,
        -10, 10, 10, 10, 10, 10, 10,-10,
        -10,  0, 10, 10, 10, 10,  0,-10,
        -10,  5,  5, 10, 10,  5,  5,-10,
        -10,  0, 5, 10, 10,  5,  0,-10,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -20,-10,-10,-10,-10,-10,-10,-20
    };

    private static readonly int[] RookPst = {
          0,  0,  0,  5,  5,  0,  0,  0,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
          5, 10, 10, 10, 10, 10, 10,  5,
          0,  0,  0,  0,  0,  0,  0,  0
    };

    private static readonly int[] QueenPst = {
        -20,-10,-10, -5, -5,-10,-10,-20,
        -10,  0,  5,  0,  0,  0,  0,-10,
        -10,  5,  5,  5,  5,  5,  0,-10,
          0,  0,  5,  5,  5,  5,  0, -5,
         -5,  0,  5,  5,  5,  5,  0, -5,
        -10,  0,  5,  5,  5,  5,  0,-10,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -20,-10,-10, -5, -5,-10,-10,-20
    };

    private static readonly int[] KingMidPst = {
         20, 30, 10,  0,  0, 10, 30, 20,
         20, 20,  0,  0,  0,  0, 20, 20,
        -10,-20,-20,-20,-20,-20,-20,-10,
        -20,-30,-30,-40,-40,-30,-30,-20,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30
    };

    public static int EvaluatePosition(Board board)
    {
        int pieceCount = 0;
        for (int sq = 0; sq < 64; sq++)
            if (board.Squares[sq] != Piece.None)
                pieceCount++;

        float pstWeight = Math.Clamp((pieceCount - 8) / 24.0f, 0f, 1f);

        int whiteMaterial = 0, blackMaterial = 0;
        int whitePst = 0, blackPst = 0;

        for (int sq = 0; sq < 64; sq++)
        {
            int p = board.Squares[sq];
            if (p == Piece.None) continue;

            if (p > 0)
            {
                whiteMaterial += MaterialValues[p];
                whitePst += GetPstBonus(p, sq);
            }
            else
            {
                int type = -p;
                blackMaterial += MaterialValues[type];
                blackPst += GetPstBonus(type, sq ^ 56);
            }
        }

        int materialDiff = whiteMaterial - blackMaterial;
        int pstDiff = (int)((whitePst - blackPst) * pstWeight);
        int tempo = board.IsWhiteTurn ? 10 : -10;

        return materialDiff + pstDiff + tempo;
    }

    private static int GetPstBonus(int pieceType, int sq) => pieceType switch
    {
        Piece.Pawn => PawnPst[sq],
        Piece.Knight => KnightPst[sq],
        Piece.Bishop => BishopPst[sq],
        Piece.Rook => RookPst[sq],
        Piece.Queen => QueenPst[sq],
        Piece.King => KingMidPst[sq],
        _ => 0
    };

    // Короткий Alpha-Beta поиск учителя на глубину 2 + Quiescence (не зевает одноходовые маты и вилки)
    private static int TeacherSearch(Board board, int depth, int alpha, int beta, int ply = 0)
    {
        if (depth <= 0)
            return TeacherQuiescence(board, alpha, beta);

        Span<Move> moves = stackalloc Move[256];
        int count = board.GenerateLegalMoves(moves);

        if (count == 0)
            return board.IsInCheck(board.IsWhiteTurn) ? -30000 + ply : 0;

        for (int i = 0; i < count; i++)
        {
            board.MakeMove(moves[i], updateNet: false);
            int score = -TeacherSearch(board, depth - 1, -beta, -alpha, ply + 1);
            board.UnmakeMove(moves[i], updateNet: false);

            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    private static int TeacherQuiescence(Board board, int alpha, int beta, int depth = 0)
    {
        int eval = EvaluatePosition(board);
        int standPat = board.IsWhiteTurn ? eval : -eval;

        if (standPat >= beta) return beta;
        if (standPat > alpha) alpha = standPat;
        if (depth >= 5) return standPat;

        Span<Move> captures = stackalloc Move[256];
        int count = board.GenerateLegalMoves(captures, capturesOnly: true);

        for (int i = 0; i < count; i++)
        {
            board.MakeMove(captures[i], updateNet: false);
            int score = -TeacherQuiescence(board, -beta, -alpha, depth + 1);
            board.UnmakeMove(captures[i], updateNet: false);

            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    public static void Pretrain(NeuralNet net, string weightsPath, int totalPositions = 300000, int epochs = 4, string? epdPath = null)
    {
        var sw = Stopwatch.StartNew();
        var baseFens = !string.IsNullOrEmpty(epdPath)
            ? SelfPlayTrainer.LoadUniquePositions(epdPath, maxCount: 150000)
            : new List<string>();

        Console.WriteLine($"[BOOTSTRAP] Генерация {totalPositions} позиций (база EPD: {baseFens.Count}, Alpha-Beta глубина 2)...");

        var dataset = new (int[] usFeats, int[] themFeats, float targetStm)[totalPositions];
        int generated = 0;

        Parallel.For(0, 10, threadId =>
        {
            var board = new Board();
            var rng = new Random(1337 + threadId * 97);
            Span<Move> moves = stackalloc Move[256];

            while (true)
            {
                int idx = Interlocked.Increment(ref generated) - 1;
                if (idx >= totalPositions) break;

                // Берём реальную позицию из EPD (если есть) и делаем 4..12 случайных ходов для разнообразия
                if (baseFens.Count > 0 && rng.NextDouble() < 0.85)
                {
                    board.LoadFen(baseFens[rng.Next(baseFens.Count)]);
                    int extraPlies = rng.Next(2, 10);
                    for (int p = 0; p < extraPlies; p++)
                    {
                        int count = board.GenerateLegalMoves(moves);
                        if (count == 0 || board.IsDraw()) break;
                        board.MakeMove(moves[rng.Next(count)], updateNet: false);
                    }
                }
                else
                {
                    board.LoadFen(Board.StartFen);
                    int targetPlies = rng.Next(6, 16);
                    for (int p = 0; p < targetPlies; p++)
                    {
                        int count = board.GenerateLegalMoves(moves);
                        if (count == 0 || board.IsDraw()) break;
                        board.MakeMove(moves[rng.Next(count)], updateNet: false);
                    }
                }

                // Оценка через 2-ходовой Alpha-Beta поиск учителя (с точки зрения ХОДЯЩЕГО)
                int stmCp = TeacherSearch(board, depth: 2, alpha: -35000, beta: 35000);
                float targetStm = Math.Clamp(stmCp / 400f, -4.5f, 4.5f);

                SelfPlayTrainer.ExtractPerspectives(board, out var usFeats, out var themFeats);
                dataset[idx] = (usFeats, themFeats, targetStm);
            }
        });

        Console.WriteLine($"[BOOTSTRAP] Позиции готовы за {sw.Elapsed.TotalSeconds:F1} сек. Начинаю обучение ({epochs} эпох)...");

        var shuffleRng = new Random(42);
        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            for (int i = dataset.Length - 1; i > 0; i--)
            {
                int j = shuffleRng.Next(i + 1);
                (dataset[i], dataset[j]) = (dataset[j], dataset[i]);
            }

            // Шаг обучения адаптирован под сигмоиду (0.004f -> 0.0015f)
            float lr = epoch <= 2 ? 0.01f : 0.003f;
            double totalLoss = 0;

            for (int i = 0; i < dataset.Length; i++)
                totalLoss += net.TrainStep(dataset[i].usFeats, dataset[i].themFeats, dataset[i].targetStm, lr);

            var testBoard = new Board { Net = net };
            testBoard.LoadFen(Board.StartFen);
            int startW = net.Evaluate(true);
            int startB = net.Evaluate(false);

            testBoard.LoadFen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            int queenEval = net.Evaluate(true);

            Console.WriteLine($"   Эпоха {epoch}/{epochs} | Loss: {totalLoss / dataset.Length:F5} | Старт Б/Ч: {startW:+#;-#;0}/{startB:+#;-#;0} cp | Лишний ферзь: {queenEval:+#;-#;0} cp");
        }

        net.Save(weightsPath);
        Console.WriteLine($"[BOOTSTRAP] Завершено за {sw.Elapsed.TotalSeconds:F1} сек!");
    }
}
