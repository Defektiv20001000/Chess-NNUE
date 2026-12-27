namespace ChessEngine;

public class UciHandler
{
    private readonly Board _board;
    private readonly Search _search;
    private readonly string _weightsPath;

    public UciHandler(NeuralNet net, string weightsPath = "nnue_weights.bin")
    {
        _weightsPath = weightsPath;
        _board = new Board();
        _board.Net = net;
        _search = new Search(_board, ttSizeMB: 64);
    }

    public void Loop()
    {
        while (true)
        {
            string? line = Console.ReadLine();
            if (line == null) break;

            string[] tokens = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (tokens.Length == 0) continue;

            switch (tokens[0])
            {
                case "positions":
                    string epdFile = Path.Combine(AppContext.BaseDirectory, "positions.epd");
                    var posTrainer = new SelfPlayTrainer(_board.Net!, _weightsPath);
                    posTrainer.TrainOnPositions(epdFile, searchDepth: 5, epochs: 2, learningRate: 0.0002f);
                    return;

                case "train":
                    string epdOpening = Path.Combine(AppContext.BaseDirectory, "positions.epd");
                    var trainer = new SelfPlayTrainer(_board.Net!, _weightsPath);
                    trainer.RunTraining(totalGames: 5000, searchDepth: 5, learningRate: 0.0002f, epdPath: epdOpening);
                    return;

                case "improve":
                    string epdImprove = Path.Combine(AppContext.BaseDirectory, "positions.epd");
                    var hybridTrainer = new SelfPlayTrainer(_board.Net!, _weightsPath);
                    hybridTrainer.RunMixedTraining(totalGames: 40000, epdChunkSize: 50000, refreshEpdEveryGames: 5000, learningRate: 0.00003f, epdPath: epdImprove);
                    return;

                case "bootstrap":
                    string bootEpd = Path.Combine(AppContext.BaseDirectory, "positions.epd");
                    BootstrapTeacher.Pretrain(_board.Net!, _weightsPath, totalPositions: 300000, epochs: 4, epdPath: bootEpd);
                    return;


                case "uci":
                    Console.WriteLine("id name Chess2.0-NNUE");
                    Console.WriteLine("id author SelfPlay-AI");
                    Console.WriteLine("uciok");
                    break;

                case "isready":
                    Console.WriteLine("readyok");
                    break;

                case "ucinewgame":
                    _board.LoadFen(Board.StartFen);
                    break;

                case "position":
                    ParsePosition(tokens);
                    break;

                case "go":
                    ParseGo(tokens);
                    break;

                case "quit":
                    return;
            }
        }
    }

    private void ParsePosition(string[] tokens)
    {
        int idx = 1;
        if (idx < tokens.Length && tokens[idx] == "startpos")
        {
            _board.LoadFen(Board.StartFen);
            idx++;
        }
        else if (idx < tokens.Length && tokens[idx] == "fen")
        {
            idx++;
            var fenParts = new List<string>();
            while (idx < tokens.Length && tokens[idx] != "moves")
            {
                fenParts.Add(tokens[idx]);
                idx++;
            }
            _board.LoadFen(string.Join(" ", fenParts));
        }

        if (idx < tokens.Length && tokens[idx] == "moves")
        {
            idx++;
            while (idx < tokens.Length)
            {
                Move m = ParseUciMove(tokens[idx]);
                if (!m.IsNull)
                    _board.MakeMove(m);
                idx++;
            }
        }
    }

    private void ParseGo(string[] tokens)
    {
        int depth = 6;
        long moveTime = 3000;

        for (int i = 1; i < tokens.Length - 1; i++)
        {
            if (tokens[i] == "depth" && int.TryParse(tokens[i + 1], out int d))
            {
                depth = d;
                moveTime = 60000;
            }
            else if (tokens[i] == "movetime" && long.TryParse(tokens[i + 1], out long mt))
            {
                moveTime = Math.Max(50, mt - 100);
                depth = 20;
            }
            else if ((tokens[i] == "wtime" && _board.IsWhiteTurn) || (tokens[i] == "btime" && !_board.IsWhiteTurn))
            {
                if (long.TryParse(tokens[i + 1], out long timeLeft))
                {
                    moveTime = Math.Max(100, timeLeft / 25);
                    depth = 20;
                }
            }
        }

        Move best = _search.FindBestMove(depth, moveTime);
        Console.WriteLine($"bestmove {best}");
    }

    private Move ParseUciMove(string uciStr)
    {
        Span<Move> legal = stackalloc Move[256];
        int count = _board.GenerateLegalMoves(legal);
        for (int i = 0; i < count; i++)
        {
            if (legal[i].ToString() == uciStr)
                return legal[i];
        }
        return Move.Null;
    }
}
