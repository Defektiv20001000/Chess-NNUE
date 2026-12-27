using System.Diagnostics;

namespace ChessEngine;

public class Search
{
    private const int Infinity = 50000;
    private const int MateScore = 49000;
    private const int MaxPly = 64;

    // Базовые ориентиры стоимости фигур только для Delta Pruning в Quiescence
    private static readonly int[] DeltaPieceValues = { 0, 100, 320, 330, 500, 900, 0 };

    private readonly Board _board;
    private readonly TranspositionTable _tt;

    // Эвристики для сортировки ходов
    private readonly Move[,] _killers = new Move[MaxPly, 2];
    private readonly int[,] _history = new int[64, 64];
    public int LastScore { get; private set; }
    public bool Verbose { get; set; } = true;

    public ulong Nodes { get; private set; }
    public Move BestMove { get; private set; }

    private Stopwatch _timer = new();
    private long _timeLimitMs;
    private ulong _nodeLimit;
    private bool _stopSearch;

    public Search(Board board, int ttSizeMB = 64)
    {
        _board = board;
        _tt = new TranspositionTable(ttSizeMB);
    }

    public Move FindBestMove(int maxDepth, long timeLimitMs = 5000, ulong maxNodes = ulong.MaxValue)
    {
        Nodes = 0;
        BestMove = Move.Null;
        _timeLimitMs = timeLimitMs;
        _nodeLimit = maxNodes;
        _stopSearch = false;
        _timer.Restart();

        Array.Clear(_killers);
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++)
                _history[i, j] /= 2;

        _board.Net?.RefreshAccumulator(_board);

        Move lastCompletedBestMove = Move.Null;

        for (int depth = 1; depth <= maxDepth; depth++)
        {
            int score = Negamax(depth, 0, -Infinity, Infinity);

            if (_stopSearch && depth > 1)
            {
                if (!BestMove.IsNull)
                    lastCompletedBestMove = BestMove;
                break;
            }

            LastScore = score;
            if (!BestMove.IsNull)
                lastCompletedBestMove = BestMove;

            long elapsed = Math.Max(_timer.ElapsedMilliseconds, 1);
            ulong nps = (Nodes * 1000) / (ulong)elapsed;
            if (Verbose)
                Console.WriteLine($"info depth {depth} score cp {score} nodes {Nodes} nps {nps} time {elapsed} pv {lastCompletedBestMove}");

            if (Math.Abs(score) > MateScore - 100)
                break;
        }

        if (lastCompletedBestMove.IsNull)
        {
            Span<Move> fallback = stackalloc Move[256];
            if (_board.GenerateLegalMoves(fallback) > 0)
                lastCompletedBestMove = fallback[0];
        }

        BestMove = lastCompletedBestMove;
        return BestMove;
    }

    private int Negamax(int depth, int ply, int alpha, int beta, bool allowNull = true)
    {
        bool isPv = (beta - alpha) > 1;
        if (Nodes >= _nodeLimit || ((++Nodes & 2047) == 0 && _timer.ElapsedMilliseconds >= _timeLimitMs))
        {
            _stopSearch = true;
            return 0;
        }

        if (ply >= MaxPly)
            return _board.Net!.Evaluate(_board.IsWhiteTurn);

        if (ply > 0 && _board.IsDraw())
            return 0;

        bool isRoot = (ply == 0);
        bool inCheck = _board.IsInCheck(_board.IsWhiteTurn);

        if (inCheck && ply < 24)
            depth++;

        // Запрос в Transposition Table (Fail-Soft возврат ttScore)
        Move ttMove = Move.Null;
        if (_tt.Probe(_board.Hash, out var ttEntry))
        {
            ttMove = ttEntry.BestMove;
            if (!isRoot && ttEntry.Depth >= depth)
            {
                int ttScore = ScoreFromTT(ttEntry.Score, ply);
                if (ttEntry.Flag == BoundType.Exact) return ttScore;
                if (ttEntry.Flag == BoundType.Alpha && ttScore <= alpha) return ttScore;
                if (ttEntry.Flag == BoundType.Beta && ttScore >= beta) return ttScore;
            }
        }

        if (depth >= 4 && ttMove.IsNull && !inCheck)
            depth--;

        if (depth <= 0)
            return Quiescence(ply, alpha, beta);

        // Статическая оценка для RFP и NMP (вычисляется только если не корень и не шах)
        int staticEval = 0;
        if (!isRoot && !inCheck)
        {
            staticEval = _board.Net!.Evaluate(_board.IsWhiteTurn);

            // 2. Reverse Futility Pruning (Static Null Move Pruning)
            if (depth <= 6 && staticEval - 120 * depth >= beta && Math.Abs(beta) < MateScore - 100)
                return staticEval;

            // Null-Move Pruning
            if (allowNull && depth >= 3 && staticEval >= beta && _board.HasNonPawnMaterial())
            {
                int oldEp = _board.MakeNullMove();
                int nullScore = -Negamax(depth - 3, ply + 1, -beta, -beta + 1, allowNull: false);
                _board.UnmakeNullMove(oldEp);

                if (_stopSearch) return 0;
                if (nullScore >= beta)
                    return nullScore;
            }
        }

        Span<Move> moves = stackalloc Move[256];
        int count = _board.GenerateLegalMoves(moves);

        if (count == 0)
            return inCheck ? -MateScore + ply : 0;

        SortMoves(moves, count, ply, ttMove);

        int origAlpha = alpha;
        Move bestMove = moves[0];
        int bestScore = -Infinity;
        int movesSearched = 0;

        for (int i = 0; i < count; i++)
        {
            Move move = moves[i];

            bool isCapture = move.Flag == MoveFlag.EnPassant || _board.Squares[move.To] != Piece.None;
            bool isPromotion = move.Flag == MoveFlag.Promotion;
            bool isQuietMove = !isCapture && !isPromotion && !move.Equals(ttMove);

            if (ply > 0 && !isPv && !inCheck && isQuietMove && bestScore > -MateScore + 100)
            {
                // Мягкий Late Move Pruning: отбрасываем только глубокий хвост тихих ходов
                if (depth <= 3 && movesSearched >= (8 + 2 * depth * depth))
                    continue;
            }

            _board.MakeMove(move);
            movesSearched++;

            int score;
            if (i == 0 || isRoot)
            {
                score = -Negamax(depth - 1, ply + 1, -beta, -alpha);
            }
            else
            {
                // 4. Late Move Reductions (LMR) с учётом таблицы истории
                int reduction = 0;
                if (depth >= 3 && i >= 4 && !inCheck && !isCapture && !isPromotion)
                {
                    reduction = (i >= 10 && depth >= 5) ? 2 : 1;
                    if (_history[move.From, move.To] >= 2000 && reduction > 1)
                        reduction--;
                }

                score = -Negamax(depth - 1 - reduction, ply + 1, -alpha - 1, -alpha);

                if (score > alpha && reduction > 0)
                    score = -Negamax(depth - 1, ply + 1, -alpha - 1, -alpha);

                if (score > alpha && score < beta)
                    score = -Negamax(depth - 1, ply + 1, -beta, -alpha);
            }

            _board.UnmakeMove(move);

            if (_stopSearch)
                return 0;

            if (score > bestScore)
            {
                bestScore = score;
                bestMove = move;

                if (isRoot)
                    BestMove = move;
            }

            if (score > alpha)
            {
                alpha = score;
                if (alpha >= beta)
                {
                    if (!isCapture && !isPromotion && ply < MaxPly)
                    {
                        if (!move.Equals(_killers[ply, 0]))
                        {
                            _killers[ply, 1] = _killers[ply, 0];
                            _killers[ply, 0] = move;
                        }
                        int bonus = depth * depth;
                        _history[move.From, move.To] += bonus - _history[move.From, move.To] * Math.Abs(bonus) / 16384;
                    }
                    break;
                }
            }
        }

        BoundType flag = bestScore <= origAlpha ? BoundType.Alpha
                       : bestScore >= beta ? BoundType.Beta
                                                : BoundType.Exact;

        _tt.Store(_board.Hash, ScoreToTT(bestScore, ply), bestMove, depth, flag);

        return bestScore;
    }

    private int Quiescence(int ply, int alpha, int beta)
    {
        if (Nodes >= _nodeLimit || ((++Nodes & 2047) == 0 && _timer.ElapsedMilliseconds >= _timeLimitMs))
        {
            _stopSearch = true;
            return 0;
        }

        if (ply >= MaxPly)
            return _board.Net!.Evaluate(_board.IsWhiteTurn);

        int origAlpha = alpha;
        bool inCheck = _board.IsInCheck(_board.IsWhiteTurn);
        Move ttMove = Move.Null;

        if (_tt.Probe(_board.Hash, out var ttEntry))
        {
            ttMove = ttEntry.BestMove;
            int ttScore = ScoreFromTT(ttEntry.Score, ply);
            if (ttEntry.Flag == BoundType.Exact) return ttScore;
            if (ttEntry.Flag == BoundType.Alpha && ttScore <= alpha) return ttScore;
            if (ttEntry.Flag == BoundType.Beta && ttScore >= beta) return ttScore;
        }

        int standPat = -Infinity;
        if (!inCheck)
        {
            standPat = _board.Net!.Evaluate(_board.IsWhiteTurn);
            if (standPat >= beta)
                return standPat;
            if (standPat > alpha)
                alpha = standPat;
        }

        Span<Move> moves = stackalloc Move[256];
        // Если под шахом — генерируем ВСЕ легальные ходы, иначе — только взятия!
        int count = _board.GenerateLegalMoves(moves, capturesOnly: !inCheck);

        if (inCheck && count == 0)
            return -MateScore + ply;

        SortMoves(moves, count, ply, ttMove);

        int bestScore = standPat;
        Move bestMove = Move.Null;
        bool hasNonPawn = _board.HasNonPawnMaterial();

        for (int i = 0; i < count; i++)
        {
            Move move = moves[i];

            // Delta Pruning применяем только когда король НЕ под шахом
            if (!inCheck && move.Flag != MoveFlag.Promotion && hasNonPawn)
            {
                int victimType = move.Flag == MoveFlag.EnPassant ? Piece.Pawn : Piece.Type(_board.Squares[move.To]);
                if (standPat + DeltaPieceValues[victimType] + 200 < alpha)
                    continue;
            }

            _board.MakeMove(move);
            int score = -Quiescence(ply + 1, -beta, -alpha);
            _board.UnmakeMove(move);

            if (_stopSearch)
                return 0;

            if (score > bestScore)
            {
                bestScore = score;
                bestMove = move;
            }

            if (score > alpha)
            {
                alpha = score;
                if (alpha >= beta)
                    break;
            }
        }
        BoundType flag = bestScore <= origAlpha ? BoundType.Alpha
        : bestScore >= beta ? BoundType.Beta
        : BoundType.Exact;
        _tt.Store(_board.Hash, ScoreToTT(bestScore, ply), bestMove, 0, flag);
        return bestScore;
    }
    private void SortMoves(Span<Move> moves, int count, int ply, Move ttMove)
    {
        if (count <= 1) return;
        Span<int> scores = stackalloc int[256];
        for (int i = 0; i < count; i++)
        {
            Move m = moves[i];
            if (m.Equals(ttMove))
            {
                scores[i] = 1_000_000;
            }
            else if (_board.Squares[m.To] != Piece.None || m.Flag == MoveFlag.EnPassant)
            {
                int victim = m.Flag == MoveFlag.EnPassant ? Piece.Pawn : Piece.Type(_board.Squares[m.To]);
                int attacker = Piece.Type(_board.Squares[m.From]);
                scores[i] = 100_000 + victim * 10 - attacker;
            }
            else if (m.Flag == MoveFlag.Promotion)
            {
                // 4. Превращения пешек оцениваются сразу после хороших взятий
                scores[i] = 95_000 + m.PromotionPiece * 10;
            }
            else if (ply < MaxPly && m.Equals(_killers[ply, 0]))
            {
                scores[i] = 90_000;
            }
            else if (ply < MaxPly && m.Equals(_killers[ply, 1]))
            {
                scores[i] = 80_000;
            }
            else
            {
                scores[i] = _history[m.From, m.To];
            }
        }
        for (int i = 1; i < count; i++)
        {
            Move keyMove = moves[i];
            int keyScore = scores[i];
            int j = i - 1;
            while (j >= 0 && scores[j] < keyScore)
            {
                moves[j + 1] = moves[j];
                scores[j + 1] = scores[j];
                j--;
            }
            moves[j + 1] = keyMove;
            scores[j + 1] = keyScore;
        }
    }
    private static int ScoreToTT(int score, int ply)
    {
        if (score > MateScore - 100) return score + ply;
        if (score < -MateScore + 100) return score - ply;
        return score;
    }
    private static int ScoreFromTT(int score, int ply)
    {
        if (score > MateScore - 100) return score - ply;
        if (score < -MateScore + 100) return score + ply;
        return score;
    }
    // 5. Выбор хода с температурой через Iterative Deepening для прогрева TT и Killers
    public Move FindMoveWithTemperature(int maxDepth, Random rng)
    {
        Nodes = 0;
        _nodeLimit = ulong.MaxValue;
        Span<Move> moves = stackalloc Move[256];
        int count = _board.GenerateLegalMoves(moves);
        if (count == 0) return Move.Null;
        if (count == 1)
        {
            LastScore = _board.Net!.Evaluate(_board.IsWhiteTurn);
            return moves[0];
        }
        _timeLimitMs = 5000;
        _stopSearch = false;
        _timer.Restart();
        Array.Clear(_killers);
        int[] scores = new int[count];
        // Итеративное углубление в корне: прогревает TT и отсечения на каждом шаге
        for (int d = 1; d <= maxDepth; d++)
        {
            for (int i = 0; i < count; i++)
            {
                _board.MakeMove(moves[i]);
                scores[i] = -Negamax(d - 1, 1, -Infinity, Infinity);
                _board.UnmakeMove(moves[i]);
            }
        }
        var scoredMoves = new List<(Move move, int score)>(count);
        for (int i = 0; i < count; i++)
            scoredMoves.Add((moves[i], scores[i]));
        scoredMoves.Sort((a, b) => b.score.CompareTo(a.score));
        int topK = Math.Min(3, scoredMoves.Count);
        int bestScore = scoredMoves[0].score;
        double[] weights = new double[topK];
        double sum = 0;
        for (int i = 0; i < topK; i++)
        {
            double diff = (scoredMoves[i].score - bestScore) / 100.0;
            weights[i] = Math.Exp(Math.Clamp(diff, -10.0, 0.0));
            sum += weights[i];
        }
        double roll = rng.NextDouble() * sum;
        double cumulative = 0;
        for (int i = 0; i < topK; i++)
        {
            cumulative += weights[i];
            if (roll <= cumulative)
            {
                LastScore = scoredMoves[i].score;
                return scoredMoves[i].move;
            }
        }
        LastScore = scoredMoves[0].score;
        return scoredMoves[0].move;
    }
}