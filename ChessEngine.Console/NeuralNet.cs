using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace ChessEngine;

public class NeuralNet
{
    public const int InputSize = 768;      // 12 типов фигур * 64 клетки
    public const int Hidden1Size = 256;    // Размер одного аккумулятора (256 для белых + 256 для чёрных = 512)
    public const int CombinedH1Size = 512; // [accUs (256) | accThem (256)]
    public const int Hidden2Size = 32;
    private const int MaxStackDepth = 1024; // Было 256 — теперь не переполнится в длинных партиях + QSearch

    // Константы квантования:
    // Scale1 = 128 гарантирует, что clamped * clamped <= 16384 (не переполняет signed short 32767!)
    // Scale2 = 128 повышает точность весов W2 и W3 в 2 раза при том же итоговом сдвиге >> 14
    private const int Scale1 = 128; // 1.0f -> 128 (сдвиг >> 7)
    private const int Shift1 = 7;
    private const int Scale2 = 256; // 1.0f -> 128 (сдвиг >> 7)
    private const int Shift2 = 8;


    // Обучаемые веса (float) — используются в TrainBatch и сохраняются на диск
    public readonly float[] W1;
    public readonly float[] B1;
    public readonly float[] W2;
    public readonly float[] B2;
    public readonly float[] W3;
    public readonly float[] B3;

    // Квантованные веса (short / int) — общие для главной сети и всех воркеров
    private readonly short[] _w1Q;
    private readonly short[] _b1Q;
    private readonly short[] _w2Q;
    private readonly int[] _b2Q;
    private readonly short[] _w3Q;
    private readonly int[] _b3Q;

    // Непрерывный плоский стек аккумуляторов на short (в 2 раза компактнее в кэше L1)
    private readonly short[] _accStack = new short[MaxStackDepth * CombinedH1Size];
    private int _accPly = 0;

    // Смещения слоёв в общих плоских буферах оптимизатора и градиентов
    private const int OffW1 = 0;
    private const int OffB1 = OffW1 + (InputSize * Hidden1Size);
    private const int OffW2 = OffB1 + Hidden1Size;
    private const int OffB2 = OffW2 + (CombinedH1Size * Hidden2Size);
    private const int OffW3 = OffB2 + Hidden2Size;
    private const int OffB3 = OffW3 + Hidden2Size;
    private const int TotalParams = OffB3 + 1;

    // Состояние оптимизатора Adam и буфер накопления градиентов батча (используются только в главной сети под lock)
    private readonly float[] _adamM;
    private readonly float[] _adamV;
    private readonly float[] _gradBuffer;
    private long _adamStep = 0;

    public NeuralNet()
    {
        W1 = new float[InputSize * Hidden1Size];
        B1 = new float[Hidden1Size];
        W2 = new float[CombinedH1Size * Hidden2Size];
        B2 = new float[Hidden2Size];
        W3 = new float[Hidden2Size];
        B3 = new float[1];

        _w1Q = new short[InputSize * Hidden1Size];
        _b1Q = new short[Hidden1Size];
        _w2Q = new short[CombinedH1Size * Hidden2Size];
        _b2Q = new int[Hidden2Size];
        _w3Q = new short[Hidden2Size];
        _b3Q = new int[1];

        _adamM = new float[TotalParams];
        _adamV = new float[TotalParams];
        _gradBuffer = new float[TotalParams];

        InitializeRandomWeights();
    }

    // Приватный конструктор для воркеров: разделяет общие массивы весов (float и квантованные), но имеет свой _accStack
    private NeuralNet(
        float[] w1, float[] b1, float[] w2, float[] b2, float[] w3, float[] b3,
        short[] w1Q, short[] b1Q, short[] w2Q, int[] b2Q, short[] w3Q, int[] b3Q)
    {
        W1 = w1;
        B1 = b1;
        W2 = w2;
        B2 = b2;
        W3 = w3;
        B3 = b3;

        _w1Q = w1Q;
        _b1Q = b1Q;
        _w2Q = w2Q;
        _b2Q = b2Q;
        _w3Q = w3Q;
        _b3Q = b3Q;

        _adamM = Array.Empty<float>();
        _adamV = Array.Empty<float>();
        _gradBuffer = Array.Empty<float>();
    }

    public NeuralNet CreateWorkerCopy() =>
        new NeuralNet(W1, B1, W2, B2, W3, B3, _w1Q, _b1Q, _w2Q, _b2Q, _w3Q, _b3Q);

    public void QuantizeWeights()
    {
        for (int i = 0; i < W1.Length; i++)
            _w1Q[i] = (short)Math.Clamp(MathF.Round(W1[i] * Scale1), -32000f, 32000f);

        for (int j = 0; j < Hidden1Size; j++)
            _b1Q[j] = (short)Math.Clamp(MathF.Round(B1[j] * Scale1), -32000f, 32000f);

        for (int i = 0; i < W2.Length; i++)
            _w2Q[i] = (short)Math.Clamp(MathF.Round(W2[i] * Scale2), -32000f, 32000f);

        // Смещения B2 сразу переводим в масштаб произведений (Scale1 * Scale2)
        for (int k = 0; k < Hidden2Size; k++)
            _b2Q[k] = (int)MathF.Round(B2[k] * (Scale1 * Scale2));

        for (int k = 0; k < Hidden2Size; k++)
            _w3Q[k] = (short)Math.Clamp(MathF.Round(W3[k] * Scale2), -32000f, 32000f);

        _b3Q[0] = (int)MathF.Round(B3[0] * (Scale1 * Scale2));
    }

    public void InitializeRandomWeights(int seed = 42)
    {
        var rng = new Random(seed);
        float scale1 = MathF.Sqrt(2.0f / InputSize) * 0.5f;
        float scale2 = MathF.Sqrt(2.0f / CombinedH1Size) * 0.5f;
        float scale3 = MathF.Sqrt(2.0f / Hidden2Size) * 0.5f;

        for (int i = 0; i < W1.Length; i++)
            W1[i] = (float)(rng.NextDouble() * 2 - 1) * scale1;

        Array.Fill(B1, 0.25f);

        for (int i = 0; i < W2.Length; i++)
            W2[i] = (float)(rng.NextDouble() * 2 - 1) * scale2;

        Array.Fill(B2, 0.25f);

        for (int k = 0; k < Hidden2Size; k++)
            W3[k] = (float)(rng.NextDouble() * 2 - 1) * scale3;

        B3[0] = 0f;
        QuantizeWeights();
    }

    public static int GetWhiteFeatureIndex(int piece, int sq)
    {
        int pieceIdx = piece > 0 ? (piece - 1) : (-piece + 5);
        return pieceIdx * 64 + sq;
    }

    public static int GetBlackFeatureIndex(int piece, int sq)
    {
        int flippedPiece = -piece;
        int flippedSq = sq ^ 56;
        int pieceIdx = flippedPiece > 0 ? (flippedPiece - 1) : (-flippedPiece + 5);
        return pieceIdx * 64 + flippedSq;
    }

    public void RefreshAccumulator(Board board)
    {
        _accPly = 0;
        Span<short> accW = _accStack.AsSpan(0, Hidden1Size);
        Span<short> accB = _accStack.AsSpan(Hidden1Size, Hidden1Size);

        _b1Q.CopyTo(accW);
        _b1Q.CopyTo(accB);

        for (int sq = 0; sq < 64; sq++)
        {
            int p = board.Squares[sq];
            if (p != Piece.None)
            {
                AddFeatureQ(accW, GetWhiteFeatureIndex(p, sq));
                AddFeatureQ(accB, GetBlackFeatureIndex(p, sq));
            }
        }
    }

    public void PushMove(Move move, int movingPiece, int capturedPiece, bool wasWhiteTurn)
    {
        int prevOffset = _accPly * CombinedH1Size;
        if (_accPly + 1 < MaxStackDepth) _accPly++;
        int currOffset = _accPly * CombinedH1Size;

        Array.Copy(_accStack, prevOffset, _accStack, currOffset, CombinedH1Size);
        Span<short> accW = _accStack.AsSpan(currOffset, Hidden1Size);
        Span<short> accB = _accStack.AsSpan(currOffset + Hidden1Size, Hidden1Size);

        int from = move.From;
        int to = move.To;

        SubBothQ(accW, accB, movingPiece, from);

        if (capturedPiece != Piece.None)
            SubBothQ(accW, accB, capturedPiece, to);

        int placedPiece = move.Flag == MoveFlag.Promotion
            ? (wasWhiteTurn ? move.PromotionPiece : -move.PromotionPiece)
            : movingPiece;
        AddBothQ(accW, accB, placedPiece, to);

        if (move.Flag == MoveFlag.EnPassant)
        {
            int capPawnSq = wasWhiteTurn ? to - 8 : to + 8;
            int capPawn = wasWhiteTurn ? Piece.BlackPawn : Piece.Pawn;
            SubBothQ(accW, accB, capPawn, capPawnSq);
        }
        else if (move.Flag == MoveFlag.CastleKingSide)
        {
            int rFrom = wasWhiteTurn ? 7 : 63, rTo = wasWhiteTurn ? 5 : 61;
            int rook = wasWhiteTurn ? Piece.Rook : Piece.BlackRook;
            SubBothQ(accW, accB, rook, rFrom);
            AddBothQ(accW, accB, rook, rTo);
        }
        else if (move.Flag == MoveFlag.CastleQueenSide)
        {
            int rFrom = wasWhiteTurn ? 0 : 56, rTo = wasWhiteTurn ? 3 : 59;
            int rook = wasWhiteTurn ? Piece.Rook : Piece.BlackRook;
            SubBothQ(accW, accB, rook, rFrom);
            AddBothQ(accW, accB, rook, rTo);
        }
    }

    public void PopMove()
    {
        if (_accPly > 0) _accPly--;
    }

    public void ToggleTurn(bool isNowWhiteTurn) { }

    // Сверхбыстрый целочисленный прямой проход на short + AVX2 (MultiplyAddAdjacent)
    public int Evaluate(bool isWhiteTurn)
    {
        int baseOffset = _accPly * CombinedH1Size;
        ReadOnlySpan<short> accUs = _accStack.AsSpan(baseOffset + (isWhiteTurn ? 0 : Hidden1Size), Hidden1Size);
        ReadOnlySpan<short> accThem = _accStack.AsSpan(baseOffset + (isWhiteTurn ? Hidden1Size : 0), Hidden1Size);

        Span<short> h1Act = stackalloc short[CombinedH1Size];
        Span<Vector<short>> vH1Span = MemoryMarshal.Cast<short, Vector<short>>(h1Act);

        var vZero = Vector<short>.Zero;
        var vOne = new Vector<short>(Scale1); // 256
        int halfVecs = Hidden1Size / Vector<short>.Count; // 256 / 16 = 16 векторов на AVX2

        // 1. Первая половина (0..255) = НАШИ фигуры: SCReLU -> clamp(x, 0, 256)^2 >> 8
        ReadOnlySpan<Vector<short>> vUsSpan = MemoryMarshal.Cast<short, Vector<short>>(accUs);
        for (int v = 0; v < halfVecs; v++)
        {
            var clamped = Vector.Min(Vector.Max(vUsSpan[v], vZero), vOne);
            vH1Span[v] = Vector.ShiftRightArithmetic(clamped * clamped, Shift1);
        }

        // 2. Вторая половина (256..511) = Фигуры СОПЕРНИКА: SCReLU
        ReadOnlySpan<Vector<short>> vThemSpan = MemoryMarshal.Cast<short, Vector<short>>(accThem);
        for (int v = 0; v < halfVecs; v++)
        {
            var clamped = Vector.Min(Vector.Max(vThemSpan[v], vZero), vOne);
            vH1Span[halfVecs + v] = Vector.ShiftRightArithmetic(clamped * clamped, Shift1);
        }

        // 3. Второй скрытый слой (512 -> 32) с SCReLU -> выходной слой (32 -> 1)
        int sumOut = _b3Q[0];

        if (Avx2.IsSupported)
        {
            ReadOnlySpan<Vector256<short>> v256H1 = MemoryMarshal.Cast<short, Vector256<short>>(h1Act);
            ReadOnlySpan<Vector256<short>> v256W2 = MemoryMarshal.Cast<short, Vector256<short>>(_w2Q.AsSpan());
            int vecsPerNeuron = CombinedH1Size / 16; // 512 / 16 = 32 вектора
            for (int k = 0; k < Hidden2Size; k++)
            {
                var accVec = Vector256<int>.Zero;
                int w2Offset = k * vecsPerNeuron;
                for (int v = 0; v < vecsPerNeuron; v++)
                {
                    accVec = Avx2.Add(accVec, Avx2.MultiplyAddAdjacent(v256H1[v], v256W2[w2Offset + v]));
                }
                Vector128<int> sum128 = Sse2.Add(accVec.GetLower(), accVec.GetUpper());
                sum128 = Sse2.Add(sum128, Sse2.Shuffle(sum128, 0b_01_00_11_10));
                sum128 = Sse2.Add(sum128, Sse2.Shuffle(sum128, 0b_10_11_00_01));
                int rawSum = _b2Q[k] + sum128.ToScalar();
                int h2Clamped = Math.Clamp(rawSum >> Shift2, 0, Scale1);
                int h2Act = (h2Clamped * h2Clamped) >> Shift1;
                sumOut += h2Act * _w3Q[k];
            }
        }
        else
        {
            for (int k = 0; k < Hidden2Size; k++)
            {
                int rawSum = _b2Q[k];
                int w2Offset = k * CombinedH1Size;
                for (int j = 0; j < CombinedH1Size; j++)
                    rawSum += h1Act[j] * _w2Q[w2Offset + j];
                int h2Clamped = Math.Clamp(rawSum >> Shift2, 0, Scale1);
                int h2Act = (h2Clamped * h2Clamped) >> Shift1;
                sumOut += h2Act * _w3Q[k];
            }
        }
        // Переводим из масштаба (Scale1 * Scale2 = 16384) в сантипешки (* 400): (sumOut * 400) >> 14
        int cp = (sumOut * 400) >> (Shift1 + Shift2);
        return Math.Clamp(cp, -15000, 15000);
    }
    private static void UpdateAdam(float[] weights, int wIdx, float[] m, float[] v, int adamIdx, float grad, float lr, float beta1Corr, float beta2Corr)
    {
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        float mNew = beta1 * m[adamIdx] + (1.0f - beta1) * grad;
        float vNew = beta2 * v[adamIdx] + (1.0f - beta2) * (grad * grad);
        m[adamIdx] = mNew;
        v[adamIdx] = vNew;
        float mHat = mNew / beta1Corr;
        float vHat = vNew / beta2Corr;
        weights[wIdx] -= lr * mHat / (MathF.Sqrt(vHat) + eps);
    }
    // Накопление градиентов одного примера в общий буфер батча
    private float AccumulateSampleGradients(int[] usFeatures, int[] themFeatures, float targetStm)
    {
        Span<float> h1Raw = stackalloc float[CombinedH1Size];
        Span<float> h1Act = stackalloc float[CombinedH1Size];
        Span<float> h2Raw = stackalloc float[Hidden2Size];
        Span<float> h2Act = stackalloc float[Hidden2Size];
        Span<float> dH1 = stackalloc float[CombinedH1Size];
        Span<float> usRaw = h1Raw.Slice(0, Hidden1Size);
        Span<float> themRaw = h1Raw.Slice(Hidden1Size, Hidden1Size);
        B1.CopyTo(usRaw);
        B1.CopyTo(themRaw);
        foreach (int feat in usFeatures)
            AddFeatureFloat(usRaw, feat);
        foreach (int feat in themFeatures)
            AddFeatureFloat(themRaw, feat);
        for (int j = 0; j < CombinedH1Size; j++)
        {
            float c = Math.Clamp(h1Raw[j], 0f, 1f);
            h1Act[j] = c * c;
        }
        float sumOut = B3[0];
        for (int k = 0; k < Hidden2Size; k++)
        {
            int w2Offset = k * CombinedH1Size;
            float s = B2[k];
            for (int j = 0; j < CombinedH1Size; j++)
                s += h1Act[j] * W2[w2Offset + j];
            h2Raw[k] = s;
            float c = Math.Clamp(s, 0f, 1f);
            float act = c * c;
            h2Act[k] = act;
            sumOut += act * W3[k];
        }
        float predProb = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(sumOut, -10f, 10f)));
        float targetProb = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(targetStm, -10f, 10f)));
        float error = predProb - targetProb;
        float dOut = error;
        _gradBuffer[OffB3] += dOut;
        dH1.Clear();
        for (int k = 0; k < Hidden2Size; k++)
        {
            _gradBuffer[OffW3 + k] += dOut * h2Act[k];
            float screlu2Grad = (h2Raw[k] > 0f && h2Raw[k] < 1f) ? (2.0f * h2Raw[k]) : 0.0f;
            float dH2 = dOut * W3[k] * screlu2Grad;
            if (dH2 == 0f) continue;
            _gradBuffer[OffB2 + k] += dH2;
            int w2Offset = k * CombinedH1Size;
            int gradW2Base = OffW2 + w2Offset;
            for (int j = 0; j < CombinedH1Size; j++)
            {
                dH1[j] += dH2 * W2[w2Offset + j];
                _gradBuffer[gradW2Base + j] += dH2 * h1Act[j];
            }
        }
        for (int j = 0; j < Hidden1Size; j++)
        {
            float gradUs = (h1Raw[j] > 0f && h1Raw[j] < 1f) ? (2.0f * h1Raw[j]) : 0.0f;
            float dUs = dH1[j] * gradUs;
            int jThem = Hidden1Size + j;
            float gradThem = (h1Raw[jThem] > 0f && h1Raw[jThem] < 1f) ? (2.0f * h1Raw[jThem]) : 0.0f;
            float dThem = dH1[jThem] * gradThem;
            if (dUs != 0f || dThem != 0f)
                _gradBuffer[OffB1 + j] += dUs + dThem;
            if (dUs != 0f)
            {
                foreach (int feat in usFeatures)
                    _gradBuffer[OffW1 + feat * Hidden1Size + j] += dUs;
            }
            if (dThem != 0f)
            {
                foreach (int feat in themFeatures)
                    _gradBuffer[OffW1 + feat * Hidden1Size + j] += dThem;
            }
        }
        return error * error;
    }
    // Настоящий Mini-Batch Adam: усредняет градиенты по батчу и делает 1 чистый шаг оптимизатора
    public float TrainBatch(ReadOnlySpan<(int[] usFeatures, int[] themFeatures, float targetStm)> batch, float learningRate)
    {
        if (batch.IsEmpty) return 0f;
        Array.Clear(_gradBuffer);
        double batchLoss = 0;
        for (int i = 0; i < batch.Length; i++)
        {
            ref readonly var sample = ref batch[i];
            batchLoss += AccumulateSampleGradients(sample.usFeatures, sample.themFeatures, sample.targetStm);
        }
        float invBatch = 1.0f / batch.Length;
        _adamStep++;
        float beta1Corr = 1.0f - MathF.Pow(0.9f, _adamStep);
        float beta2Corr = 1.0f - MathF.Pow(0.999f, _adamStep);
        // Обновляем W1 (пропускаем признаки с нулевым градиентом в текущем батче)
        for (int i = 0; i < W1.Length; i++)
        {
            float g = _gradBuffer[OffW1 + i];
            if (g != 0f)
                UpdateAdam(W1, i, _adamM, _adamV, OffW1 + i, g * invBatch, learningRate, beta1Corr, beta2Corr);
        }
        for (int j = 0; j < Hidden1Size; j++)
        {
            float g = _gradBuffer[OffB1 + j];
            if (g != 0f)
                UpdateAdam(B1, j, _adamM, _adamV, OffB1 + j, g * invBatch, learningRate, beta1Corr, beta2Corr);
        }
        for (int i = 0; i < W2.Length; i++)
        {
            float g = _gradBuffer[OffW2 + i];
            if (g != 0f)
                UpdateAdam(W2, i, _adamM, _adamV, OffW2 + i, g * invBatch, learningRate, beta1Corr, beta2Corr);
        }
        for (int k = 0; k < Hidden2Size; k++)
        {
            float g = _gradBuffer[OffB2 + k];
            if (g != 0f)
                UpdateAdam(B2, k, _adamM, _adamV, OffB2 + k, g * invBatch, learningRate, beta1Corr, beta2Corr);
        }
        for (int k = 0; k < Hidden2Size; k++)
        {
            float g = _gradBuffer[OffW3 + k];
            if (g != 0f)
                UpdateAdam(W3, k, _adamM, _adamV, OffW3 + k, g * invBatch, learningRate, beta1Corr, beta2Corr);
        }
        UpdateAdam(B3, 0, _adamM, _adamV, OffB3, _gradBuffer[OffB3] * invBatch, learningRate, beta1Corr, beta2Corr);
        // Обновляем квантованные веса 1 раз после шага батча (воркеры сразу увидят их со следующего хода/партии)
        QuantizeWeights();
        return (float)(batchLoss * invBatch);
    }
    public float TrainStep(int[] usFeatures, int[] themFeatures, float targetStm, float learningRate)
    {
        var single = new (int[], int[], float)[] { (usFeatures, themFeatures, targetStm) };
        return TrainBatch(single, learningRate);
    }
    private void AddBothQ(Span<short> accW, Span<short> accB, int piece, int sq)
    {
        AddFeatureQ(accW, GetWhiteFeatureIndex(piece, sq));
        AddFeatureQ(accB, GetBlackFeatureIndex(piece, sq));
    }

    private void SubBothQ(Span<short> accW, Span<short> accB, int piece, int sq)
    {
        SubFeatureQ(accW, GetWhiteFeatureIndex(piece, sq));
        SubFeatureQ(accB, GetBlackFeatureIndex(piece, sq));
    }

    private void AddFeatureQ(Span<short> acc, int featIdx)
    {
        Span<Vector<short>> vAcc = MemoryMarshal.Cast<short, Vector<short>>(acc);
        ReadOnlySpan<Vector<short>> vW = MemoryMarshal.Cast<short, Vector<short>>(
            _w1Q.AsSpan(featIdx * Hidden1Size, Hidden1Size));

        for (int v = 0; v < vAcc.Length; v++)
            vAcc[v] += vW[v];
    }

    private void SubFeatureQ(Span<short> acc, int featIdx)
    {
        Span<Vector<short>> vAcc = MemoryMarshal.Cast<short, Vector<short>>(acc);
        ReadOnlySpan<Vector<short>> vW = MemoryMarshal.Cast<short, Vector<short>>(
            _w1Q.AsSpan(featIdx * Hidden1Size, Hidden1Size));

        for (int v = 0; v < vAcc.Length; v++)
            vAcc[v] -= vW[v];
    }

    private void AddFeatureFloat(Span<float> acc, int featIdx)
    {
        Span<Vector<float>> vAcc = MemoryMarshal.Cast<float, Vector<float>>(acc);
        ReadOnlySpan<Vector<float>> vW = MemoryMarshal.Cast<float, Vector<float>>(
            W1.AsSpan(featIdx * Hidden1Size, Hidden1Size));

        for (int v = 0; v < vAcc.Length; v++)
            vAcc[v] += vW[v];
    }

    public void Save(string path)
    {
        using var bw = new BinaryWriter(File.Open(path, FileMode.Create));
        for (int i = 0; i < W1.Length; i++) bw.Write(W1[i]);
        for (int j = 0; j < Hidden1Size; j++) bw.Write(B1[j]);
        for (int i = 0; i < W2.Length; i++) bw.Write(W2[i]);
        for (int k = 0; k < Hidden2Size; k++) bw.Write(B2[k]);
        for (int k = 0; k < Hidden2Size; k++) bw.Write(W3[k]);
        bw.Write(B3[0]);
    }

    public void Load(string path)
    {
        if (!File.Exists(path)) return;
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs);
        long expectedBytes = (W1.Length + B1.Length + W2.Length + B2.Length + W3.Length + 1) * sizeof(float);
        if (fs.Length != expectedBytes) return;

        for (int i = 0; i < W1.Length; i++) W1[i] = br.ReadSingle();
        for (int j = 0; j < Hidden1Size; j++) B1[j] = br.ReadSingle();
        for (int i = 0; i < W2.Length; i++) W2[i] = br.ReadSingle();
        for (int k = 0; k < Hidden2Size; k++) B2[k] = br.ReadSingle();
        for (int k = 0; k < Hidden2Size; k++) W3[k] = br.ReadSingle();
        B3[0] = br.ReadSingle();

        QuantizeWeights();
    }

}