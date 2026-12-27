using System.Diagnostics;

namespace ChessEngine;

public class SelfPlayTrainer
{
    private readonly NeuralNet _net;
    private readonly string _weightsPath;
    private readonly object _trainLock = new();

    public SelfPlayTrainer(NeuralNet net, string weightsPath = "nnue_weights.bin")
    {
        _net = net;
        _weightsPath = weightsPath;
    }

    private struct TrainingSample
    {
        public int[] UsFeatures;
        public int[] ThemFeatures;
        public float TargetStm;
        public bool IsWhiteTurn;
        public int Ply;
    }

    public static void ExtractPerspectives(Board board, out int[] usFeatures, out int[] themFeatures)
    {
        Span<int> whiteBuf = stackalloc int[32];
        Span<int> blackBuf = stackalloc int[32];
        int count = 0;

        for (int sq = 0; sq < 64; sq++)
        {
            int p = board.Squares[sq];
            if (p != Piece.None)
            {
                whiteBuf[count] = NeuralNet.GetWhiteFeatureIndex(p, sq);
                blackBuf[count] = NeuralNet.GetBlackFeatureIndex(p, sq);
                count++;
            }
        }

        if (board.IsWhiteTurn)
        {
            usFeatures = whiteBuf[..count].ToArray();
            themFeatures = blackBuf[..count].ToArray();
        }
        else
        {
            usFeatures = blackBuf[..count].ToArray();
            themFeatures = whiteBuf[..count].ToArray();
        }
    }

    public static List<string> LoadUniquePositions(string path, int maxCount = 150000)
    {
        var result = new List<string>(maxCount);
        if (!File.Exists(path)) return result;

        var rng = Random.Shared;
        int seen = 0;

        foreach (string rawLine in File.ReadLines(path))
        {
            string line = rawLine.Trim();
            if (string.IsNullOrEmpty(line) || line.StartsWith('#')) continue;

            int semiIdx = line.IndexOf(';');
            if (semiIdx > 0) line = line[..semiIdx].Trim();

            string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 4)
            {
                string fen = parts.Length >= 6
                    ? string.Join(' ', parts[..6])
                    : $"{parts[0]} {parts[1]} {parts[2]} {parts[3]} 0 1";

                seen++;
                if (result.Count < maxCount)
                {
                    result.Add(fen);
                }
                else
                {
                    int replaceIdx = rng.Next(seen);
                    if (replaceIdx < maxCount)
                        result[replaceIdx] = fen;
                }
            }
        }
        return result;
    }

    public void TrainOnPositions(string epdPath, int searchDepth = 12, int epochs = 3, float learningRate = 0.0008f)
    {
        var fens = LoadUniquePositions(epdPath);
        if (fens.Count == 0)
        {
            Console.WriteLine($"[POSITIONS] Файл {epdPath} не найден или пуст. Пропускаю этап.");
            return;
        }

        var sw = Stopwatch.StartNew();
        Console.WriteLine($"[POSITIONS] Загружено {fens.Count} уникальных позиций. Просчёт с лимитом 8000 узлов (10 потоков)...");

        var dataset = new TrainingSample[fens.Count];
        int processed = 0;

        Parallel.For(0, 10, threadId =>
        {
            var threadNet = _net.CreateWorkerCopy();
            var board = new Board { Net = threadNet };
            var search = new Search(board, ttSizeMB: 16) { Verbose = false };

            while (true)
            {
                int idx = Interlocked.Increment(ref processed) - 1;
                if (idx >= fens.Count) break;

                board.LoadFen(fens[idx]);
                Move bestMove = search.FindBestMove(maxDepth: searchDepth, timeLimitMs: 1000, maxNodes: 8000);

                bool isQuiet = !bestMove.IsNull
                               && !board.IsInCheck(board.IsWhiteTurn)
                               && board.Squares[bestMove.To] == Piece.None
                               && bestMove.Flag != MoveFlag.EnPassant
                               && bestMove.Flag != MoveFlag.Promotion;

                int stmCp = search.LastScore;
                if (isQuiet && Math.Abs(stmCp) <= 1500)
                {
                    ExtractPerspectives(board, out var usFeats, out var themFeats);
                    dataset[idx] = new TrainingSample
                    {
                        UsFeatures = usFeats,
                        ThemFeatures = themFeats,
                        TargetStm = Math.Clamp(stmCp / 400f, -4.0f, 4.0f),
                        IsWhiteTurn = board.IsWhiteTurn,
                        Ply = 20
                    };
                }

                if ((idx + 1) % 2000 == 0)
                {
                    double pps = (idx + 1) / Math.Max(sw.Elapsed.TotalSeconds, 0.1);
                    Console.WriteLine($"   Размечено {idx + 1}/{fens.Count} позиций ({pps:F0} поз/с)...");
                }
            }
        });

        Console.WriteLine($"[POSITIONS] Разметка завершена за {sw.Elapsed.TotalSeconds:F1} сек. Начинаю обучение ({epochs} эпох)...");

        const int batchSize = 128;
        var batchBuffer = new (int[] us, int[] them, float target)[batchSize];
        var rng = new Random(42);

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            for (int i = dataset.Length - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (dataset[i], dataset[j]) = (dataset[j], dataset[i]);
            }

            double totalLoss = 0;
            int batchCount = 0;
            int fill = 0;

            for (int i = 0; i < dataset.Length; i++)
            {
                if (dataset[i].UsFeatures == null) continue;

                batchBuffer[fill++] = (dataset[i].UsFeatures, dataset[i].ThemFeatures, dataset[i].TargetStm);
                if (fill == batchSize)
                {
                    totalLoss += _net.TrainBatch(batchBuffer.AsSpan(0, fill), learningRate);
                    batchCount++;
                    fill = 0;
                }
            }

            if (fill > 0)
            {
                totalLoss += _net.TrainBatch(batchBuffer.AsSpan(0, fill), learningRate);
                batchCount++;
            }

            Console.Write($"   Эпоха {epoch}/{epochs} | Loss: {totalLoss / Math.Max(batchCount, 1):F4} | ");
            PrintSanityCheck();
        }

        _net.Save(_weightsPath);
        Console.WriteLine("[POSITIONS] Обучение на уникальных позициях завершено и сохранено!");
    }

    public void RunTraining(int totalGames = 30000, int searchDepth = 12, float learningRate = 0.0008f, string? epdPath = null)
    {
        var openingFens = !string.IsNullOrEmpty(epdPath) ? LoadUniquePositions(epdPath) : new List<string>();
        int threads = 10;
        int completedGames = 0;
        int whiteWins = 0, blackWins = 0, draws = 0;

        const int BufferCapacity = 50000;
        const int BatchSize = 128;
        var replayBuffer = new TrainingSample[BufferCapacity];
        var batchBuffer = new (int[] us, int[] them, float target)[BatchSize];
        int bufferCount = 0;
        int bufferHead = 0;
        var trainRng = new Random(777);

        var sw = Stopwatch.StartNew();
        double[] windowTimes = new double[5];

        Console.WriteLine($"Запуск Self-Play ({threads} потоков) | Партий: {totalGames} | Лимит: 6000 узлов | Дебютных позиций: {openingFens.Count}");
        PrintSanityCheck();

        var options = new ParallelOptions { MaxDegreeOfParallelism = threads };

        Parallel.For(0, totalGames, options,
            () =>
            {
                var threadNet = _net.CreateWorkerCopy();
                var board = new Board { Net = threadNet };
                var search = new Search(board, ttSizeMB: 16) { Verbose = false };
                var rng = new Random(Guid.NewGuid().GetHashCode());
                return (board, search, threadNet, rng);
            },
            (gameIdx, loopState, local) =>
            {
            var (board, search, threadNet, rng) = local;

            if (openingFens.Count > 0 && rng.NextDouble() < 0.85)
                board.LoadFen(openingFens[rng.Next(openingFens.Count)]);
            else
                board.LoadFen(Board.StartFen);

            var gameSamples = new List<TrainingSample>(120);
            Span<Move> legalMoves = stackalloc Move[256];
            int ply = 0;
            float whiteOutcome = 0f;
            bool isDecisive = false;

            while (true)
            {
                if (board.IsDraw() || ply >= 200)
                {
                    whiteOutcome = 0f;
                    break;
                }

                int moveCount = board.GenerateLegalMoves(legalMoves);
                if (moveCount == 0)
                {
                    if (board.IsInCheck(board.IsWhiteTurn))
                    {
                        whiteOutcome = board.IsWhiteTurn ? -5.0f : 5.0f;
                        isDecisive = true;
                    }
                    else
                    {
                        whiteOutcome = 0f;
                    }
                    break;
                }

                Move chosenMove;
                if (ply < 4)
                {
                    threadNet.RefreshAccumulator(board);
                    chosenMove = search.FindMoveWithTemperature(3, rng);
                }
                else
                {
                    chosenMove = search.FindBestMove(maxDepth: searchDepth, timeLimitMs: 500, maxNodes: 6000);
                }

                if (chosenMove.IsNull)
                        chosenMove = legalMoves[0];
                    bool isQuiet = !board.IsInCheck(board.IsWhiteTurn)
                    && board.Squares[chosenMove.To] == Piece.None
                    && chosenMove.Flag != MoveFlag.EnPassant
                    && chosenMove.Flag != MoveFlag.Promotion;
                    // Отсекаем матовые оценки (> 1500 cp)
                    if (ply >= 4 && isQuiet && Math.Abs(search.LastScore) <= 1500)
                    {
                        float stmVal = Math.Clamp(search.LastScore / 400f, -4.5f, 4.5f);
                        ExtractPerspectives(board, out var usFeats, out var themFeats);
                        gameSamples.Add(new TrainingSample
                        {
                            UsFeatures = usFeats,
                            ThemFeatures = themFeats,
                            TargetStm = stmVal,
                            IsWhiteTurn = board.IsWhiteTurn,
                            Ply = ply
                        });
                    }
                    board.MakeMove(chosenMove);
                    ply++;
                }
                lock (_trainLock)
                {
                    if (whiteOutcome > 0) whiteWins++;
                    else if (whiteOutcome < 0) blackWins++;
                    else draws++;
                    float outcomeWeight = isDecisive ? 0.20f : 0.10f;
                    for (int i = 0; i < gameSamples.Count; i++)
                    {
                        var s = gameSamples[i];
                        // Исход партии примешиваем только начиная с 16-го полухода
                        if (s.Ply >= 16)
                        {
                            float stmOutcome = s.IsWhiteTurn ? whiteOutcome : -whiteOutcome;
                            s.TargetStm = (1f - outcomeWeight) * s.TargetStm + outcomeWeight * stmOutcome;
                        }
                        replayBuffer[bufferHead] = s;
                        bufferHead = (bufferHead + 1) % BufferCapacity;
                        if (bufferCount < BufferCapacity) bufferCount++;
                    }
                    float batchLoss = 0f;
                    int actualBatchSize = Math.Min(BatchSize, bufferCount);
                    if (bufferCount >= 1000)
                    {
                        for (int b = 0; b < actualBatchSize; b++)
                        {
                            var sample = replayBuffer[trainRng.Next(bufferCount)];
                            batchBuffer[b] = (sample.UsFeatures, sample.ThemFeatures, sample.TargetStm);
                        }
                        batchLoss = _net.TrainBatch(batchBuffer.AsSpan(0, actualBatchSize), learningRate);
                    }
                    completedGames++;
                    if (completedGames % 50 == 0)
                    {
                        int stepIdx = (completedGames / 50) % 5;
                        double now = sw.Elapsed.TotalSeconds;
                        double gamesPerSec = completedGames >= 250
                        ? 250.0 / Math.Max(now - windowTimes[stepIdx], 0.1)
                        : completedGames / Math.Max(now, 0.1);
                        windowTimes[stepIdx] = now;
                        Console.WriteLine($"Партия {completedGames,5}/{totalGames} | {gamesPerSec:F1} игр/с | Б/Ч/Н: {whiteWins}/{blackWins}/{draws} | Loss: {batchLoss:F4}");
                    }
                    if (completedGames % 250 == 0)
                    {
                        _net.Save(_weightsPath);
                        PrintSanityCheck();
                    }
                }
                return local;
            },
_ => { }
);
        _net.Save(_weightsPath);
        Console.WriteLine("Обучение завершено! Веса сохранены.");
    }
    private void PrintSanityCheck()
    {
        var testBoard = new Board { Net = _net.CreateWorkerCopy() };
        testBoard.LoadFen(Board.StartFen);
        int startW = testBoard.Net.Evaluate(true);
        int startB = testBoard.Net.Evaluate(false);
        testBoard.LoadFen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        int extraQueenEval = testBoard.Net.Evaluate(true);
        Console.WriteLine($"   [ТЕСТ РАЗУМА] Старт Б/Ч: {startW:+#;-#;0}/{startB:+#;-#;0} cp | Лишний ферзь: {extraQueenEval:+#;-#;0} cp (разница: {extraQueenEval - startW:+#;-#;0} cp)");
    }
    private (Board board, Search search, NeuralNet threadNet) CreateWorker(int ttSizeMB = 16)
    {
        var threadNet = _net.CreateWorkerCopy();
        var board = new Board { Net = threadNet };
        var search = new Search(board, ttSizeMB: ttSizeMB) { Verbose = false };
        return (board, search, threadNet);
    }
    public void RunMixedTraining(int totalGames = 40000, int epdChunkSize = 50000, int refreshEpdEveryGames = 5000, float learningRate = 0.0008f, string? epdPath = null)
    {
        if (string.IsNullOrEmpty(epdPath) || !File.Exists(epdPath))
        {
            Console.WriteLine($"[IMPROVE] Файл {epdPath} не найден.");
            return;
        }
        const int threads = 10;
        const int maxBufferSize = 150000;
        const int batchSize = 128;
        const int maxNodesPerMove = 6000;
        var (epdPool, openingFens) = BuildEpdPool(epdPath, epdChunkSize, threads);
        if (epdPool.Count == 0)
        {
            Console.WriteLine("[IMPROVE] Не удалось собрать тихие позиции из EPD.");
            return;
        }
        var replayBuffer = new TrainingSample[maxBufferSize];
        var batchBuffer = new (int[] us, int[] them, float target)[batchSize];
        int bufferCount = 0;
        int bufferHead = 0;
        var trainRng = new Random(777);
        int completedGames = 0;
        int whiteWins = 0, blackWins = 0, draws = 0;
        double rollingLoss = 0;
        int lossCount = 0;
        var sw = Stopwatch.StartNew();
        double[] windowTimes = new double[5];
        Console.WriteLine($"Запуск Improve ({threads} потоков) | Партий: {totalGames} | Лимит: {maxNodesPerMove} узлов | EPD-пул: {epdPool.Count}");
        PrintSanityCheck();
        var options = new ParallelOptions { MaxDegreeOfParallelism = threads };
        while (completedGames < totalGames)
        {
            int nextTarget = Math.Min(totalGames, completedGames + refreshEpdEveryGames);
            Parallel.For(completedGames, nextTarget, options,
            () =>
            {
                var (board, search, threadNet) = CreateWorker(ttSizeMB: 16);
                var rng = new Random(Guid.NewGuid().GetHashCode());
                return (board, search, threadNet, rng);
            },
            (gameIdx, loopState, local) =>
            {
                var (board, search, threadNet, rng) = local;
                if (openingFens.Count > 0 && rng.NextDouble() < 0.85)
                    board.LoadFen(openingFens[rng.Next(openingFens.Count)]);
                else
                    board.LoadFen(Board.StartFen);
                var gameSamples = new List<TrainingSample>(120);
                Span<Move> legalMoves = stackalloc Move[256];
                int ply = 0;
                float whiteOutcome = 0f;
                bool isDecisive = false;
                while (true)
                {
                    if (board.IsDraw() || ply >= 200)
                    {
                        whiteOutcome = 0f;
                        break;
                    }
                    int moveCount = board.GenerateLegalMoves(legalMoves);
                    if (moveCount == 0)
                    {
                        if (board.IsInCheck(board.IsWhiteTurn))
                        {
                            whiteOutcome = board.IsWhiteTurn ? -5.0f : 5.0f;
                            isDecisive = true;
                        }
                        else
                        {
                            whiteOutcome = 0f;
                        }
                        break;
                    }
                    Move chosenMove;
                    if (ply < 4)
                    {
                        threadNet.RefreshAccumulator(board);
                        chosenMove = search.FindMoveWithTemperature(3, rng);
                    }
                    else
                    {
                        chosenMove = search.FindBestMove(maxDepth: 12, timeLimitMs: 500, maxNodes: maxNodesPerMove);
                    }
                    if (chosenMove.IsNull)
                        chosenMove = legalMoves[0];
                    bool isQuiet = !board.IsInCheck(board.IsWhiteTurn)
        && board.Squares[chosenMove.To] == Piece.None
        && chosenMove.Flag != MoveFlag.EnPassant
        && chosenMove.Flag != MoveFlag.Promotion;
                    // Фильтруем матовые оценки (> 1500 cp)
                    if (ply >= 4 && isQuiet && Math.Abs(search.LastScore) <= 1500)
                    {
                        float stmVal = Math.Clamp(search.LastScore / 400f, -4.5f, 4.5f);
                        ExtractPerspectives(board, out var usFeats, out var themFeats);
                        gameSamples.Add(new TrainingSample
                        {
                            UsFeatures = usFeats,
                            ThemFeatures = themFeats,
                            TargetStm = stmVal,
                            IsWhiteTurn = board.IsWhiteTurn,
                            Ply = ply
                        });
                    }
                    board.MakeMove(chosenMove);
                    ply++;
                }
                float progress = (float)gameIdx / totalGames;
                float currentLr = learningRate * (1.0f - 0.5f * progress);
                lock (_trainLock)
                {
                    if (whiteOutcome > 0) whiteWins++;
                    else if (whiteOutcome < 0) blackWins++;
                    else draws++;
                    float outcomeWeight = isDecisive ? 0.20f : 0.10f;
                    for (int i = 0; i < gameSamples.Count; i++)
                    {
                        var s = gameSamples[i];
                        // Исход партии примешиваем только начиная с 16-го полухода
                        if (s.Ply >= 16)
                        {
                            float stmOutcome = s.IsWhiteTurn ? whiteOutcome : -whiteOutcome;
                            s.TargetStm = (1f - outcomeWeight) * s.TargetStm + outcomeWeight * stmOutcome;
                        }
                        replayBuffer[bufferHead] = s;
                        bufferHead = (bufferHead + 1) % maxBufferSize;
                        if (bufferCount < maxBufferSize) bufferCount++;
                    }
                    if (bufferCount >= 1000)
                    {
                        for (int b = 0; b < batchSize; b++)
                        {
                            TrainingSample sample = (b % 2 == 0)
                ? replayBuffer[trainRng.Next(bufferCount)]
                : epdPool[trainRng.Next(epdPool.Count)];
                            batchBuffer[b] = (sample.UsFeatures, sample.ThemFeatures, sample.TargetStm);
                        }
                        rollingLoss += _net.TrainBatch(batchBuffer.AsSpan(0, batchSize), currentLr);
                        lossCount++;
                    }
                    completedGames++;
                    if (completedGames % 50 == 0)
                    {
                        int stepIdx = (completedGames / 50) % 5;
                        double now = sw.Elapsed.TotalSeconds;
                        double gamesPerSec = completedGames >= 250
            ? 250.0 / Math.Max(now - windowTimes[stepIdx], 0.1)
            : completedGames / Math.Max(now, 0.1);
                        windowTimes[stepIdx] = now;
                        double avgLoss = lossCount > 0 ? rollingLoss / lossCount : 0;
                        Console.WriteLine($"Партия {completedGames,5}/{totalGames} | {gamesPerSec:F1} игр/с | Б/Ч/Н: {whiteWins}/{blackWins}/{draws} | LR: {currentLr:F5} | Loss: {avgLoss:F4}");
                        rollingLoss = 0;
                        lossCount = 0;
                    }
                    if (completedGames % 250 == 0)
                    {
                        _net.Save(_weightsPath);
                        PrintSanityCheck();
                    }
                }
                return local;
            },
            _ => { }
            );
            if (completedGames < totalGames)
            {
                Console.WriteLine($"[IMPROVE] Обновление порции EPD ({epdChunkSize} позиций)...");
                var (newPool, newFens) = BuildEpdPool(epdPath, epdChunkSize, threads);
                if (newPool.Count > 0)
                {
                    epdPool = newPool;
                    openingFens = newFens;
                }
            }
        }
        _net.Save(_weightsPath);
        Console.WriteLine("[IMPROVE] Гибридное обучение успешно завершено!");
    }
    private (List<TrainingSample> samples, List<string> fens) BuildEpdPool(string epdPath, int maxPositions, int threads)
    {
        var rawFens = LoadUniquePositions(epdPath, maxPositions);
        var result = new List<TrainingSample>(rawFens.Count);
        int processed = 0;
        var sw = Stopwatch.StartNew();
        Console.WriteLine($"[IMPROVE] Разметка {rawFens.Count} позиций из EPD ({threads} потоков)...");
        Parallel.For(0, threads, _ =>
        {
            var (board, search, _) = CreateWorker(ttSizeMB: 16);
            while (true)
            {
                int idx = Interlocked.Increment(ref processed) - 1;
                if (idx >= rawFens.Count) break;
                board.LoadFen(rawFens[idx]);
                Move bestMove = search.FindBestMove(maxDepth: 12, timeLimitMs: 1000, maxNodes: 8000);
                bool isQuiet = !bestMove.IsNull
                && !board.IsInCheck(board.IsWhiteTurn)
                && board.Squares[bestMove.To] == Piece.None
                && bestMove.Flag != MoveFlag.EnPassant
                && bestMove.Flag != MoveFlag.Promotion;
                int stmCp = search.LastScore;
                if (isQuiet && Math.Abs(stmCp) <= 1500)
                {
                    ExtractPerspectives(board, out var usFeats, out var themFeats);
                    var sample = new TrainingSample
                    {
                        UsFeatures = usFeats,
                        ThemFeatures = themFeats,
                        TargetStm = Math.Clamp(stmCp / 400f, -4.0f, 4.0f),
                        IsWhiteTurn = board.IsWhiteTurn,
                        Ply = 20
                    };
                    lock (result)
                    {
                        result.Add(sample);
                    }
                }
                if ((idx + 1) % 10000 == 0)
                {
                    double pps = (idx + 1) / Math.Max(sw.Elapsed.TotalSeconds, 0.1);
                    Console.WriteLine($"   Размечено {idx + 1}/{rawFens.Count} позиций ({pps:F0} поз/с)...");
                }
            }
        });
        Console.WriteLine($"[IMPROVE] EPD-пул готов: {result.Count} тихих позиций за {sw.Elapsed.TotalSeconds:F1} сек.");
        return (result, rawFens);
    }
}
