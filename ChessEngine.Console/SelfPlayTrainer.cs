using System.Diagnostics;

namespace ChessEngine;

public class SelfPlayTrainer
{
    private const int DefaultThreads = 10;
    private const int BatchSize = 128;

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

    private (Board board, Search search, NeuralNet threadNet) CreateWorker(int ttSizeMB = 16)
    {
        var threadNet = _net.CreateWorkerCopy();
        var board = new Board { Net = threadNet };
        var search = new Search(board, ttSizeMB: ttSizeMB) { Verbose = false };
        return (board, search, threadNet);
    }

    private static bool IsQuietMove(Board board, Move move) =>
        !move.IsNull
        && !board.IsInCheck(board.IsWhiteTurn)
        && board.Squares[move.To] == Piece.None
        && move.Flag != MoveFlag.EnPassant
        && move.Flag != MoveFlag.Promotion;

    private static TrainingSample CreateSample(Board board, int stmCp, float maxClamp, int ply)
    {
        ExtractPerspectives(board, out var usFeats, out var themFeats);
        return new TrainingSample
        {
            UsFeatures = usFeats,
            ThemFeatures = themFeats,
            TargetStm = Math.Clamp(stmCp / 400f, -maxClamp, maxClamp),
            IsWhiteTurn = board.IsWhiteTurn,
            Ply = ply
        };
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
                    result.Add(fen);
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

    private (List<TrainingSample> samples, List<string> fens) LabelEpdPositions(
        string epdPath, int maxPositions, int searchDepth, ulong maxNodes, int logEvery, string tag)
    {
        var rawFens = LoadUniquePositions(epdPath, maxPositions);
        var result = new List<TrainingSample>(rawFens.Count);
        if (rawFens.Count == 0) return (result, rawFens);

        int processed = 0;
        var sw = Stopwatch.StartNew();
        Console.WriteLine($"[{tag}] Разметка {rawFens.Count} позиций ({DefaultThreads} потоков, лимит {maxNodes} узлов)...");

        Parallel.For(0, DefaultThreads, _ =>
        {
            var (board, search, _) = CreateWorker(ttSizeMB: 16);

            while (true)
            {
                int idx = Interlocked.Increment(ref processed) - 1;
                if (idx >= rawFens.Count) break;

                board.LoadFen(rawFens[idx]);
                Move bestMove = search.FindBestMove(maxDepth: searchDepth, timeLimitMs: 1000, maxNodes: maxNodes);

                if (IsQuietMove(board, bestMove) && Math.Abs(search.LastScore) <= 1500)
                {
                    var sample = CreateSample(board, search.LastScore, maxClamp: 4.0f, ply: 20);
                    lock (result)
                        result.Add(sample);
                }

                if ((idx + 1) % logEvery == 0)
                {
                    double pps = (idx + 1) / Math.Max(sw.Elapsed.TotalSeconds, 0.1);
                    Console.WriteLine($"   Размечено {idx + 1}/{rawFens.Count} позиций ({pps:F0} поз/с)...");
                }
            }
        });

        Console.WriteLine($"[{tag}] Готово: {result.Count} тихих позиций за {sw.Elapsed.TotalSeconds:F1} сек.");
        return (result, rawFens);
    }

    private static float PlaySelfPlayGame(
        Board board, Search search, NeuralNet threadNet, Random rng,
        List<string> openingFens, int searchDepth, ulong maxNodes, List<TrainingSample> outSamples)
    {
        if (openingFens.Count > 0 && rng.NextDouble() < 0.85)
            board.LoadFen(openingFens[rng.Next(openingFens.Count)]);
        else
            board.LoadFen(Board.StartFen);

        Span<Move> legalMoves = stackalloc Move[256];
        int ply = 0;

        while (true)
        {
            if (board.IsDraw() || ply >= 200)
                return 0f;

            int moveCount = board.GenerateLegalMoves(legalMoves);
            if (moveCount == 0)
                return board.IsInCheck(board.IsWhiteTurn) ? (board.IsWhiteTurn ? -5.0f : 5.0f) : 0f;

            Move chosenMove;
            if (ply < 4)
            {
                threadNet.RefreshAccumulator(board);
                chosenMove = search.FindMoveWithTemperature(3, rng);
            }
            else
                chosenMove = search.FindBestMove(maxDepth: searchDepth, timeLimitMs: 500, maxNodes: maxNodes);

            if (chosenMove.IsNull)
                chosenMove = legalMoves[0];

            if (ply >= 4 && IsQuietMove(board, chosenMove) && Math.Abs(search.LastScore) <= 1500)
                outSamples.Add(CreateSample(board, search.LastScore, maxClamp: 4.5f, ply: ply));

            board.MakeMove(chosenMove);
            ply++;
        }
    }

    private static void PushGameSamplesToBuffer(
        List<TrainingSample> gameSamples, float whiteOutcome,
        TrainingSample[] buffer, ref int bufferHead, ref int bufferCount)
    {
        bool isDecisive = MathF.Abs(whiteOutcome) > 1.0f;
        float outcomeWeight = isDecisive ? 0.20f : 0.10f;

        for (int i = 0; i < gameSamples.Count; i++)
        {
            var s = gameSamples[i];
            if (s.Ply >= 16)
            {
                float stmOutcome = s.IsWhiteTurn ? whiteOutcome : -whiteOutcome;
                s.TargetStm = (1f - outcomeWeight) * s.TargetStm + outcomeWeight * stmOutcome;
            }

            buffer[bufferHead] = s;
            bufferHead = (bufferHead + 1) % buffer.Length;
            if (bufferCount < buffer.Length) bufferCount++;
        }
    }

    public void RunMixedTraining(int totalGames = 40000, int epdChunkSize = 50000, int refreshEpdEveryGames = 5000, float learningRate = 0.0008f, string? epdPath = null)
    {
        if (string.IsNullOrEmpty(epdPath) || !File.Exists(epdPath))
        {
            Console.WriteLine($"[IMPROVE] Файл {epdPath} не найден.");
            return;
        }
        const int maxBufferSize = 150000;
        const ulong maxNodesPerMove = 6000;
        var (epdPool, openingFens) = LabelEpdPositions(epdPath, epdChunkSize, searchDepth: 12, maxNodes: 8000, logEvery: 10000, tag: "IMPROVE");
        if (epdPool.Count == 0)
        {
            Console.WriteLine("[IMPROVE] Не удалось собрать тихие позиции из EPD.");
            return;
        }
        var replayBuffer = new TrainingSample[maxBufferSize];
        var batchBuffer = new (int[] us, int[] them, float target)[BatchSize];
        int bufferCount = 0, bufferHead = 0;
        int completedGames = 0, whiteWins = 0, blackWins = 0, draws = 0;
        double rollingLoss = 0;
        int lossCount = 0;
        var trainRng = new Random(777);
        var sw = Stopwatch.StartNew();
        double[] windowTimes = new double[5];
        Console.WriteLine($"Запуск Improve ({DefaultThreads} потоков) | Партий: {totalGames} | Лимит: {maxNodesPerMove} узлов | EPD-пул: {epdPool.Count}");
        PrintSanityCheck();
        var options = new ParallelOptions { MaxDegreeOfParallelism = DefaultThreads };
        while (completedGames < totalGames)
        {
            int nextTarget = Math.Min(totalGames, completedGames + refreshEpdEveryGames);
            Parallel.For(completedGames, nextTarget, options,
            () =>
            {
                var (board, search, threadNet) = CreateWorker(ttSizeMB: 16);
                return (board, search, threadNet, rng: new Random(Guid.NewGuid().GetHashCode()), samples: new List<TrainingSample>(120));
            },
            (gameIdx, _, local) =>
            {
                local.samples.Clear();
                float whiteOutcome = PlaySelfPlayGame(local.board, local.search, local.threadNet, local.rng, openingFens, searchDepth: 12, maxNodesPerMove, local.samples);
                float progress = (float)gameIdx / totalGames;
                float currentLr = learningRate * (1.0f - 0.5f * progress);
                lock (_trainLock)
                {
                    if (whiteOutcome > 0) whiteWins++;
                    else if (whiteOutcome < 0) blackWins++;
                    else draws++;
                    PushGameSamplesToBuffer(local.samples, whiteOutcome, replayBuffer, ref bufferHead, ref bufferCount);
                    if (bufferCount >= 1000)
                    {
                        for (int b = 0; b < BatchSize; b++)
                        {
                            TrainingSample sample = (b % 2 == 0)
                                ? replayBuffer[trainRng.Next(bufferCount)]
                                : epdPool[trainRng.Next(epdPool.Count)];
                            batchBuffer[b] = (sample.UsFeatures, sample.ThemFeatures, sample.TargetStm);
                        }
                        rollingLoss += _net.TrainBatch(batchBuffer.AsSpan(0, BatchSize), currentLr);
                        lossCount++;
                    }
                    completedGames++;
                    double avgLoss = lossCount > 0 ? rollingLoss / lossCount : 0;
                    if (LogAndCheckpoint(completedGames, totalGames, sw, windowTimes, whiteWins, blackWins, draws, currentLr, avgLoss, showLr: true))
                    {
                        rollingLoss = 0;
                        lossCount = 0;
                    }
                }
                return local;
            },
            _ => { }
            );
            if (completedGames < totalGames)
            {
                Console.WriteLine($"[IMPROVE] Обновление порции EPD ({epdChunkSize} позиций)...");
                var (newPool, newFens) = LabelEpdPositions(epdPath, epdChunkSize, searchDepth: 12, maxNodes: 8000, logEvery: 10000, tag: "IMPROVE");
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

    private bool LogAndCheckpoint(
        int completedGames, int totalGames, Stopwatch sw, double[] windowTimes,
        int whiteWins, int blackWins, int draws, float lr, double loss, bool showLr)
    {
        bool logged = false;
        if (completedGames % 50 == 0)
        {
            int stepIdx = (completedGames / 50) % 5;
            double now = sw.Elapsed.TotalSeconds;
            double gamesPerSec = completedGames >= 250
            ? 250.0 / Math.Max(now - windowTimes[stepIdx], 0.1)
            : completedGames / Math.Max(now, 0.1);
            windowTimes[stepIdx] = now;
            string lrPart = showLr ? $" | LR: {lr:F5}" : "";
            Console.WriteLine($"Партия {completedGames,5}/{totalGames} | {gamesPerSec:F1} игр/с | Б/Ч/Н: {whiteWins}/{blackWins}/{draws}{lrPart} | Loss: {loss:F4}");
            logged = true;
        }
        if (completedGames % 250 == 0)
        {
            _net.Save(_weightsPath);
            PrintSanityCheck();
        }
        return logged;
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
}