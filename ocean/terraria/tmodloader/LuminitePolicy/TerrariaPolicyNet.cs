using System;
using System.IO;
using System.Runtime.InteropServices;

namespace LuminitePolicy;

/// <summary>
/// Pure C# inference runtime for PufferLib 5.0 Terraria checkpoints (.bin).
/// Matches ocean/terraria/terraria_net.h and src/puffercpu.c weight layout and
/// forward math exactly (learned 16x8 tile embedding + linear proj + N-layer
/// MinGRU + fused actor/value decoder + masked 6-head multidiscrete).
/// </summary>
public sealed class TerrariaPolicyNet
{
    public const int ObsSize = 458;
    public const int GridCells = 315;
    public const int NumScalars = ObsSize - GridCells; // 143
    public const int TileVocab = 16;
    public const int EmbDim = 8;
    public const int MapEmb = GridCells * EmbDim; // 2520
    public const int ConcatDim = MapEmb + NumScalars; // 2663
    public const int NumHeads = 6;
    public const int AtnTotal = 3 + 3 + 3 + 16 + 10 + 13; // 48
    public const int DecoderOut = AtnTotal + 1; // 49

    public static readonly int[] ActSizes = { 3, 3, 3, 16, 10, 13 };

    public int Hidden { get; }
    public int Layers { get; }
    public int WeightCount { get; }

    private readonly float[] _weights;
    private readonly int _offEmbed;
    private readonly int _offProj;
    private readonly int _offDecoder;
    private readonly int[] _offMinGru;

    private readonly float[] _concat = new float[ConcatDim];
    private readonly float[] _projOut;
    private readonly float[] _mingruState;
    private readonly float[] _mingruOut;
    private readonly float[] _mingruBuf;
    private readonly float[] _decoderOut = new float[DecoderOut];
    private readonly byte[] _mask = new byte[AtnTotal];

    private static int Align8(int n) => (n + 7) & ~7;

    public static int ExpectedWeightCount(int hidden, int layers)
    {
        int n = 0;
        n = Align8(n + TileVocab * EmbDim);
        n = Align8(n + hidden * ConcatDim);
        n = Align8(n + DecoderOut * hidden);
        for (int l = 0; l < layers; l++)
            n = Align8(n + 3 * hidden * hidden);
        return n;
    }

    public static int TileId(float v)
    {
        if (v < -0.60f) return 14;
        if (v < -0.10f) return 13;
        if (v < 0.04f) return 0;
        if (v < 0.11f) return 1;
        if (v < 0.20f) return 2;
        if (v < 0.30f) return 3;
        if (v < 0.40f) return 4;
        if (v < 0.50f) return 5;
        if (v < 0.60f) return 6;
        if (v < 0.675f) return 7;
        if (v < 0.725f) return 8;
        if (v < 0.80f) return 9;
        if (v < 0.90f) return 10;
        if (v < 0.975f) return 11;
        return 12;
    }

    private TerrariaPolicyNet(float[] weights, int hidden, int layers)
    {
        Hidden = hidden;
        Layers = layers;
        WeightCount = weights.Length;
        _weights = weights;

        int idx = 0;
        _offEmbed = idx;
        idx = Align8(idx + TileVocab * EmbDim);

        _offProj = idx;
        idx = Align8(idx + hidden * ConcatDim);

        _offDecoder = idx;
        idx = Align8(idx + DecoderOut * hidden);

        _offMinGru = new int[layers];
        for (int l = 0; l < layers; l++)
        {
            _offMinGru[l] = idx;
            idx = Align8(idx + 3 * hidden * hidden);
        }

        _projOut = new float[hidden];
        _mingruState = new float[layers * hidden];
        _mingruOut = new float[hidden];
        _mingruBuf = new float[3 * hidden];
    }

    public static TerrariaPolicyNet Load(string path, int hidden = 0, int layers = 0)
    {
        byte[] raw = File.ReadAllBytes(path);
        if (raw.Length % 4 != 0)
            throw new InvalidDataException($"Checkpoint byte size {raw.Length} is not a multiple of 4.");

        int numFloats = raw.Length / 4;
        if (hidden <= 0 || layers <= 0)
        {
            // Auto-detect standard PufferLib Terraria hidden/layer configs.
            int[] candHidden = { 256, 512, 128, 1024 };
            int[] candLayers = { 2, 1, 3, 4 };
            bool matched = false;
            foreach (int h in candHidden)
            {
                foreach (int l in candLayers)
                {
                    if (ExpectedWeightCount(h, l) == numFloats)
                    {
                        hidden = h;
                        layers = l;
                        matched = true;
                        break;
                    }
                }
                if (matched) break;
            }
            if (!matched)
                throw new InvalidDataException(
                    $"Unrecognized checkpoint float count {numFloats} (expected {ExpectedWeightCount(256, 2)} for hidden=256, layers=2).");
        }
        else
        {
            int need = ExpectedWeightCount(hidden, layers);
            if (numFloats != need)
                throw new InvalidDataException(
                    $"Checkpoint float count mismatch: got {numFloats}, need {need} for hidden={hidden}, layers={layers}.");
        }

        float[] floats = new float[numFloats];
        Buffer.BlockCopy(raw, 0, floats, 0, raw.Length);
        return new TerrariaPolicyNet(floats, hidden, layers);
    }

    public void ResetState() => Array.Clear(_mingruState, 0, _mingruState.Length);

    public static void ComputeActionMask(ReadOnlySpan<float> obs, Span<byte> mask)
    {
        mask.Fill(1);
        int anySlot = 0;
        for (int k = 0; k < 10; k++)
        {
            byte ok = obs[376 + 2 * k + 1] > 0.0f ? (byte)1 : (byte)0;
            mask[25 + k] = ok;
            anySlot |= ok;
        }
        if (anySlot == 0) mask[25] = 1;
        mask[35] = 1; // no-craft always valid
        for (int k = 1; k <= 10; k++)
            mask[35 + k] = obs[405 + (k - 1)] > 0.5f ? (byte)1 : (byte)0;
        for (int k = 11; k <= 12; k++)
            mask[35 + k] = obs[431 + (k - 11)] > 0.5f ? (byte)1 : (byte)0;
    }

    private static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    private void LinearNoBias(ReadOnlySpan<float> input, int wOff, int inDim, int outDim, Span<float> output)
    {
        ReadOnlySpan<float> w = _weights.AsSpan(wOff, outDim * inDim);
        for (int o = 0; o < outDim; o++)
        {
            int row = o * inDim;
            float sum = 0.0f;
            for (int i = 0; i < inDim; i++)
                sum += input[i] * w[row + i];
            output[o] = sum;
        }
    }

    public void Step(
        ReadOnlySpan<float> obs,
        bool resetState,
        bool greedy,
        bool useActionMask,
        Span<int> actionsOut,
        out float value,
        Random rng = null)
    {
        if (obs.Length < ObsSize)
            throw new ArgumentException($"Expected obs length >= {ObsSize}, got {obs.Length}.");
        if (actionsOut.Length < NumHeads)
            throw new ArgumentException($"Expected actionsOut length >= {NumHeads}.");

        if (resetState) ResetState();

        // 1. Tile embedding lookup (315 x 8 = 2520) + 143 scalars = 2663
        for (int cell = 0; cell < GridCells; cell++)
        {
            int row = TileId(obs[cell]);
            int src = _offEmbed + row * EmbDim;
            int dst = cell * EmbDim;
            for (int d = 0; d < EmbDim; d++)
                _concat[dst + d] = _weights[src + d];
        }
        obs.Slice(GridCells, NumScalars).CopyTo(_concat.AsSpan(MapEmb, NumScalars));

        // 2. Projection linear (2663 -> H)
        LinearNoBias(_concat, _offProj, ConcatDim, Hidden, _projOut);

        // 3. MinGRU layers (H -> 3*H gated + highway)
        float[] x = _projOut;
        for (int l = 0; l < Layers; l++)
        {
            LinearNoBias(x, _offMinGru[l], Hidden, 3 * Hidden, _mingruBuf);
            int stateOff = l * Hidden;
            for (int h = 0; h < Hidden; h++)
            {
                float hid = _mingruBuf[h];
                float gate = _mingruBuf[Hidden + h];
                float hw = _mingruBuf[2 * Hidden + h];
                float s = _mingruState[stateOff + h];
                float gateS = Sigmoid(gate);
                float hTilde = hid >= 0.0f ? hid + 0.5f : Sigmoid(hid);
                float mingruOut = s + gateS * (hTilde - s);
                float hwS = Sigmoid(hw);
                _mingruOut[h] = hwS * mingruOut + (1.0f - hwS) * x[h];
                _mingruState[stateOff + h] = mingruOut;
            }
            x = _mingruOut;
        }

        // 4. Decoder linear (H -> 49: 48 logits + 1 value)
        LinearNoBias(x, _offDecoder, Hidden, DecoderOut, _decoderOut);
        value = _decoderOut[AtnTotal];

        // 5. Masked 6-head multidiscrete
        if (useActionMask)
            ComputeActionMask(obs, _mask);
        else
            Array.Fill(_mask, (byte)1);

        int inAdr = 0;
        for (int head = 0; head < NumHeads; head++)
        {
            int n = ActSizes[head];
            int first = -1;
            for (int i = 0; i < n; i++)
            {
                if (_mask[inAdr + i] != 0)
                {
                    first = i;
                    break;
                }
            }
            if (first < 0) first = 0;

            if (greedy)
            {
                int best = first;
                float bestVal = _decoderOut[inAdr + first];
                for (int i = first + 1; i < n; i++)
                {
                    if (_mask[inAdr + i] != 0 && _decoderOut[inAdr + i] > bestVal)
                    {
                        bestVal = _decoderOut[inAdr + i];
                        best = i;
                    }
                }
                actionsOut[head] = best;
            }
            else
            {
                float maxLogit = _decoderOut[inAdr + first];
                for (int i = first + 1; i < n; i++)
                {
                    if (_mask[inAdr + i] != 0 && _decoderOut[inAdr + i] > maxLogit)
                        maxLogit = _decoderOut[inAdr + i];
                }
                float expSum = 0.0f;
                for (int i = 0; i < n; i++)
                {
                    if (_mask[inAdr + i] != 0)
                        expSum += MathF.Exp(_decoderOut[inAdr + i] - maxLogit);
                }
                float u = (float)(rng ?? Random.Shared).NextDouble();
                float cdf = 0.0f;
                int chosen = first;
                for (int i = 0; i < n; i++)
                {
                    if (_mask[inAdr + i] == 0) continue;
                    cdf += MathF.Exp(_decoderOut[inAdr + i] - maxLogit) / expSum;
                    if (u < cdf)
                    {
                        chosen = i;
                        break;
                    }
                }
                actionsOut[head] = chosen;
            }
            inAdr += n;
        }
    }
}
