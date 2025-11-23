using System;
using System.Linq;
using System.Collections.Generic;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using iTSurgery.CardioFlowDesignFramework.Matrix;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;   
using UnityEngine;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using OrtFloat16 = Microsoft.ML.OnnxRuntime.Float16;


public sealed class OnnxPredictorDML : IDisposable
{
    private readonly InferenceSession _sess;
    private readonly string _inName, _outName;
    private const string PreferredOutName = "prob1";
    private readonly int[] _patch = new[] { 96, 160, 160 }; // 学習パッチに合わせる
    private readonly float _overlap = 0.2f;
    private readonly UnetPreproc.Config _cfg;
    //change here
    private readonly int _ttaPasses = 8;
    static readonly int[] _batchCandidates = new[] { 4, 6, 8, 10 };
    static readonly (bool flipZ, bool flipY, bool flipX)[] _ttaMirrors = new[]
    {
        (false, false, false),
        (true,  false, false),
        (false, true,  false),
        (false, false, true),
        (true,  true,  false),
        (true,  false, true),
        (false, true,  true),
        (true,  true,  true),
    };
    static IEnumerable<(bool flipZ, bool flipY, bool flipX)> SelectTtaMirrors(int passes)
    {
        if (passes <= 1)
        {
            yield return _ttaMirrors[0];
            yield break;
        }
        if (passes <= 3)
        {
            int count = Math.Min(3, _ttaMirrors.Length);
            for (int i = 0; i < count; i++)
                yield return _ttaMirrors[i];
            yield break;
        }
        foreach (var combo in _ttaMirrors)
            yield return combo;
    }
    const int _tuneBatchesToTry = 2;
    static bool Try<T>(Func<T> f, out T result) { try { result = f(); return true; } catch { result = default; return false; } }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static ushort FloatToHalfBits(float f)
    {
        // IEEE754 binary16 変換（fast & safe）
        uint x = SingleToUInt32BitsCompat(f);
        uint sign = (x >> 16) & 0x8000u;
        uint mant = x & 0x007FFFFFu;
        int  exp  = (int)((x >> 23) & 0xFF) - 127 + 15;

        if (exp <= 0)
        {
            if (exp < -10) return (ushort)sign; // underflow → ±0
            mant = (mant | 0x00800000u) >> (1 - exp);
            return (ushort)(sign | (mant + 0x00001000u >> 13));
        }
        else if (exp >= 31)
        {
            // inf/NaN
            return (ushort)(sign | 0x7C00u | (mant != 0 ? 0x200u : 0u));
        }
        else
        {
            return (ushort)(sign | ((uint)exp << 10) | ((mant + 0x00001000u) >> 13));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float HalfBitsToFloat(ushort h)
    {
        uint sign = (uint)(h & 0x8000) << 16;
        uint exp = (uint)(h & 0x7C00) >> 10;
        uint mant = (uint)(h & 0x03FF);

        uint f;
        if (exp == 0)
        {
            if (mant == 0)
            {
                f = sign; // ±0
            }
            else
            {
                // subnormal → normalize
                exp = 1;
                while ((mant & 0x0400) == 0) { mant <<= 1; exp--; }
                mant &= 0x03FF;
                uint e = exp + (127 - 15);
                f = sign | (e << 23) | (mant << 13);
            }
        }
        else if (exp == 0x1F)
        {
            // inf/NaN
            f = sign | 0x7F800000u | (mant << 13);
        }
        else
        {
            uint e = exp + (127 - 15);
            f = sign | (e << 23) | (mant << 13);
        }
        return UInt32BitsToSingleCompat(f);
    }
    [StructLayout(LayoutKind.Explicit)]
    struct UIntFloat
    {
        [FieldOffset(0)] public uint u;
        [FieldOffset(0)] public float f;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static uint SingleToUInt32BitsCompat(float f)
    {
        var x = new UIntFloat { f = f };
        return x.u;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static float UInt32BitsToSingleCompat(uint u)
    {
        var x = new UIntFloat { u = u };
        return x.f;
    }

    static long[] DefaultStrides(long[] shape)
    {
        var s = new long[shape.Length];
        long acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            s[i] = acc;
            acc *= shape[i];
        }
        return s;   // C-order: last dim 1, then *= size
    }
    sealed class OrtPinned : IDisposable
    {
        public GCHandle Handle; // pin したときだけ IsAllocated
        public void Dispose() { if (Handle.IsAllocated) Handle.Free(); }
    }

    static OrtValue CreateOrtTensorFP16(ushort[] buffer, long[] shape, out OrtPinned pin)
    {
        pin = new OrtPinned();
        var memInfo = OrtMemoryInfo.DefaultInstance;
        var ortType = typeof(OrtValue);

        // (A) IntPtr + bytes 版: CreateTensorValueFromMemory(mem, type, shape, IntPtr, long)
        var miPtr = ortType.GetMethod(
            "CreateTensorValueFromMemory",
            BindingFlags.Public | BindingFlags.Static,
            null,
            new[] { typeof(OrtMemoryInfo), typeof(TensorElementType), typeof(long[]), typeof(IntPtr), typeof(long) },
            null);
        if (miPtr != null)
        {
            pin.Handle = GCHandle.Alloc(buffer, GCHandleType.Pinned);
            IntPtr ptr = pin.Handle.AddrOfPinnedObject();
            long bytes = checked((long)buffer.LongLength * sizeof(ushort));
            return (OrtValue)miPtr.Invoke(null, new object[] { memInfo, TensorElementType.Float16, shape, ptr, bytes });
        }

        // (B) 配列 + strides 版: CreateTensorValueFromMemory(mem, type, shape, ushort[], long[])
        var miArrStrides = ortType.GetMethod(
            "CreateTensorValueFromMemory",
            BindingFlags.Public | BindingFlags.Static,
            null,
            new[] { typeof(OrtMemoryInfo), typeof(TensorElementType), typeof(long[]), typeof(ushort[]), typeof(long[]) },
            null);
        if (miArrStrides != null)
        {
            var strides = DefaultStrides(shape); // C-order
            return (OrtValue)miArrStrides.Invoke(null, new object[] { memInfo, TensorElementType.Float16, shape, buffer, strides });
        }

        // (C) 配列のみ 版: CreateTensorValueFromMemory(mem, type, shape, ushort[])
        var miArr = ortType.GetMethod(
            "CreateTensorValueFromMemory",
            BindingFlags.Public | BindingFlags.Static,
            null,
            new[] { typeof(OrtMemoryInfo), typeof(TensorElementType), typeof(long[]), typeof(ushort[]) },
            null);
        if (miArr != null)
            return (OrtValue)miArr.Invoke(null, new object[] { memInfo, TensorElementType.Float16, shape, buffer });

        throw new NotSupportedException("No matching OrtValue.CreateTensorValueFromMemory overload for this ORT build.");
    }
    static void MergeTileInterior(
        ReadOnlySpan<OrtFloat16> probF_all, int base1, int z0, int y0, int x0,
        int PD, int PH, int PW, int D, int H, int W,
        float[] hz, float[] hy, float[] hx, float[] score, float[] wmap,
        bool flipZ, bool flipY, bool flipX)
    {
        for (int zz = 0; zz < PD; zz++)
        {
            float wz = hz[zz];
            int row1_zz = base1 + zz * PH * PW;
            int gzAug = z0 + zz;
            int gz = MirrorIndex(gzAug, D, flipZ);
            int baseGz = gz * H * W;
            for (int yy = 0; yy < PH; yy++)
            {
                float wzy = wz * hy[yy];
                int baseOut1 = row1_zz + yy * PW;
                int gyAug = y0 + yy;
                int gy = MirrorIndex(gyAug, H, flipY);
                int baseGy = baseGz + gy * W;
                for (int xx = 0; xx < PW; xx++)
                {
                    float p1 = (float)probF_all[baseOut1 + xx];
                    float w  = wzy * hx[xx];
                    int gxAug = x0 + xx;
                    int gx = MirrorIndex(gxAug, W, flipX);
                    int gi   = baseGy + gx;
                    score[gi] += p1 * w;
                    wmap[gi]  += w;
                }
            }
        }
    }

    static void MergeTileEdge(
        ReadOnlySpan<OrtFloat16> probF_all, int base1, int z0, int y0, int x0,
        int PD, int PH, int PW, int D, int H, int W,
        float[] hz, float[] hy, float[] hx, float[] score, float[] wmap,
        bool flipZ, bool flipY, bool flipX)
    {
        for (int zz = 0; zz < PD; zz++)
        {
            int gzAug = z0 + zz; if (gzAug >= D) break;
            int gz = MirrorIndex(gzAug, D, flipZ);
            float wz = hz[zz];
            int row1_zz = base1 + zz * PH * PW;

            for (int yy = 0; yy < PH; yy++)
            {
                int gyAug = y0 + yy; if (gyAug >= H) break;
                int gy = MirrorIndex(gyAug, H, flipY);
                float wzy = wz * hy[yy];
                int baseOut1 = row1_zz + yy * PW;
                int baseG    = (gz * H + gy) * W;

                for (int xx = 0; xx < PW; xx++)
                {
                    int gxAug = x0 + xx; if (gxAug >= W) break;
                    int gx = MirrorIndex(gxAug, W, flipX);
                    float p1 = (float)probF_all[baseOut1 + xx];
                    float w  = wzy * hx[xx];
                    int gi   = baseG + gx;
                    score[gi] += p1 * w;
                    wmap[gi]  += w;
                }
            }
        }
    }

    // Float16 テンソル → float[] への “二重配列なし” 変換
    static float[] ToFloatArray(System.Buffers.ReadOnlySpanAction<Microsoft.ML.OnnxRuntime.Float16, object> _,
                                System.ReadOnlySpan<Microsoft.ML.OnnxRuntime.Float16> span)
    {
        var dst = new float[span.Length];
        for (int i = 0; i < span.Length; i++) dst[i] = (float)span[i];
        return dst;
    }

    public OnnxPredictorDML(string onnxPath, string preprocJsonPath = null)
    {
        Debug.Log($"[ORT] Managed: {typeof(InferenceSession).Assembly.FullName}");
        Debug.Log($"[ORT] EPs    : {string.Join(",", OrtEnv.Instance().GetAvailableProviders())}");
        var opt = new SessionOptions();
        opt.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL; 
        opt.EnableProfiling = true;                                         

        // DMLを明示（deviceIdは必要なら調整）
        opt.AppendExecutionProvider_DML(0);

        _sess = new InferenceSession(onnxPath, opt);
        _inName = _sess.InputMetadata.Keys.First();
        var outs = _sess.OutputMetadata.Keys.ToArray();
        _outName = outs.Contains(PreferredOutName) ? PreferredOutName : outs.First();

        bool IsFp16(object elem)
        {
            if (elem is TensorElementType te)
                return te == TensorElementType.Float16;
            if (elem is Type ty)
            {
                var n = ty.FullName ?? ty.Name;
                return n.IndexOf("Float16", StringComparison.OrdinalIgnoreCase) >= 0 ||
                    n.IndexOf("Half",    StringComparison.OrdinalIgnoreCase) >= 0;
            }
            var s = elem?.ToString() ?? "";
            return s.IndexOf("Float16", StringComparison.OrdinalIgnoreCase) >= 0 ||
                s.IndexOf("Half",    StringComparison.OrdinalIgnoreCase) >= 0;
        }
        var inMeta  = _sess.InputMetadata[_inName];
        var outMeta = _sess.OutputMetadata[_outName];
        if (!IsFp16(inMeta.ElementType) || !IsFp16(outMeta.ElementType))
            throw new NotSupportedException(
                $"Model IO must be Float16. input={inMeta.ElementType}, output={outMeta.ElementType}");

    
        string pp = preprocJsonPath ?? Path.Combine(Application.streamingAssetsPath, "preproc.json");
        _cfg = File.Exists(pp) ? UnetPreproc.LoadConfig(pp) : new UnetPreproc.Config();
        _ttaPasses = Mathf.Clamp(_cfg.tta_passes, 1, _ttaMirrors.Length);

        var avail = string.Join(",", OrtEnv.Instance().GetAvailableProviders());
        Debug.Log($"[ONNX] output='{_outName}', availableEPs=[{avail}] (requested=DmlExecutionProvider)");
    }


    public Mask4DB Run(Geometry geo, Action<float> reportProgress = null)
    {
        using var prof = ProfilerLite.New("Predictor");

        // ===== 1) 前処理 =====
        prof.Mark("preproc: FromGeometry");
        var vol0 = UnetPreproc.FromGeometry(geo);

        var ctRaw_beforeNorm = (float[])vol0.data.Clone();
        UnetPreproc.ApplyCtNormalization(vol0, _cfg.ct_norm);
        prof.Mark("preproc: norm");

        if (_cfg.crop_nonzero) { vol0 = UnetPreproc.CropNonzero(vol0, _cfg.crop_margin_vox); prof.Mark("preproc: crop"); }

        var vol = UnetPreproc.ResampleToSpacing(vol0, _cfg.target_spacing, _cfg.interp_order_xy, _cfg.interp_order_z);
        prof.Mark("preproc: resample");
        float padValue = FindMin(vol.data);

        // 生HU（正規化前）を推論空間へリサンプルしておく（Vesselness/勾配用）
        var ctRaw_proc = new UnetPreproc.VolumeF
        {
            D = vol0.D, H = vol0.H, W = vol0.W,
            data = ctRaw_beforeNorm,
            spacing = (float[])vol0.spacing.Clone(),
            originVox = (int[])vol0.originVox.Clone()
        };
        ctRaw_proc = UnetPreproc.ResampleToSpacing(ctRaw_proc, _cfg.target_spacing, _cfg.interp_order_xy, _cfg.interp_order_z);

        // ===== 2) 推論（タイル合成：バッチ＋Hann） =====
        AxisSanityCheck(vol);
        int D = vol.D, H = vol.H, W = vol.W;
        var score = new float[D * H * W];
        var wmap  = new float[D * H * W];

        float overlap = _overlap;
        int PD = _patch[0], PH = _patch[1], PW = _patch[2];

        static float[] Hann1D(int N)
        {
            if (N <= 1) return new float[] { 1f };
            var a = new float[N];
            for (int n = 0; n < N; n++)
                a[n] = (float)(0.5 * (1 - Math.Cos(2 * Math.PI * n / (N - 1))));
            return a;
        }
        var hz = Hann1D(PD);
        var hy = Hann1D(PH);
        var hx = Hann1D(PW);

        int fallbackSd = Math.Max((int)(PD * (1f - overlap)), 1);
        int fallbackSh = Math.Max((int)(PH * (1f - overlap)), 1);
        int fallbackSw = Math.Max((int)(PW * (1f - overlap)), 1);

        var fallbackStarts = new List<(int z, int y, int x)>(Math.Max(1, (D / fallbackSd + 1) * (H / fallbackSh + 1) * (W / fallbackSw + 1)));
        for (int z0 = 0; z0 < D; z0 += fallbackSd)
            for (int y0 = 0; y0 < H; y0 += fallbackSh)
                for (int x0 = 0; x0 < W; x0 += fallbackSw)
                    fallbackStarts.Add((z0, y0, x0));

        var starts = fallbackStarts;
        int rawTiles = starts.Count;

        (int zMin, int zMax, int yMin, int yMax, int xMin, int xMax) EstimateBodyBounds(float[] data, int d, int h, int w, float gate)
        {
            int zzMin = d, zzMax = -1, yyMin = h, yyMax = -1, xxMin = w, xxMax = -1;
            for (int z = 0; z < d; z++)
            {
                int baseZ = z * h * w;
                for (int y = 0; y < h; y++)
                {
                    int baseIdx = baseZ + y * w;
                    for (int x = 0; x < w; x++)
                    {
                        float v = data[baseIdx + x];
                        if (v > gate)
                        {
                            if (z < zzMin) zzMin = z; if (z > zzMax) zzMax = z;
                            if (y < yyMin) yyMin = y; if (y > yyMax) yyMax = y;
                            if (x < xxMin) xxMin = x; if (x > xxMax) xxMax = x;
                        }
                    }
                }
            }
            if (zzMax < zzMin)
            {
                zzMin = 0; zzMax = d - 1;
                yyMin = 0; yyMax = h - 1;
                xxMin = 0; xxMax = w - 1;
            }
            return (zzMin, zzMax, yyMin, yyMax, xxMin, xxMax);
        }

        (int Min, int Max) ExpandBounds(int min, int max, int pad, int size)
        {
            if (min > max)
            {
                min = 0;
                max = size - 1;
            }
            min = Math.Max(0, min - pad);
            max = Math.Min(size - 1, max + pad);
            return (min, max);
        }

        int ComputeAdaptiveStep(int patch, int size, float baseOverlap, (int Min, int Max) roi)
        {
            int span = Math.Max(patch, roi.Max - roi.Min + 1);
            float fill = Mathf.Clamp01(span / Math.Max(1f, size));
            float dynOverlap = Mathf.Lerp(0.12f, baseOverlap, fill);
            float dynOverlapClamped = Mathf.Clamp(dynOverlap, 0.08f, baseOverlap);
            return Math.Max(1, (int)Math.Round(patch * (1f - dynOverlapClamped)));
        }

        List<int> BuildAxisStarts(int size, int patch, int step, (int Min, int Max) roi, int guard)
        {
            var list = new List<int>(Math.Max(1, size / Math.Max(1, step)));
            int last = Math.Max(0, size - patch);
            int startAxis = 0;
            float centerMin = roi.Min - guard;
            float centerMax = roi.Max + guard;
            while (true)
            {
                bool touchesEdge = startAxis == 0 || startAxis == last;
                float center = startAxis + 0.5f * patch;
                bool within = center >= centerMin && center <= centerMax;
                if (within || touchesEdge || list.Count == 0)
                {
                    if (list.Count == 0 || list[list.Count - 1] != startAxis)
                        list.Add(startAxis);
                }
                if (startAxis == last) break;
                int next = startAxis + step;
                startAxis = next > last ? last : next;
            }
            return list;
        }

        bool CenterWithin(int c, (int Min, int Max) roi, int guard) =>
            c >= (roi.Min - guard) && c <= (roi.Max + guard);

        bool TileCenterHasBody(float[] data, int d, int h, int w,
                               int cz, int cy, int cx,
                               int rz, int ry, int rx,
                               float highGate, float avgGate)
        {
            float sum = 0f;
            int count = 0;
            for (int z = Math.Max(0, cz - rz); z <= Math.Min(d - 1, cz + rz); z++)
            {
                int baseZ = z * h * w;
                for (int y = Math.Max(0, cy - ry); y <= Math.Min(h - 1, cy + ry); y++)
                {
                    int baseIdx = baseZ + y * w;
                    for (int x = Math.Max(0, cx - rx); x <= Math.Min(w - 1, cx + rx); x++)
                    {
                        float v = data[baseIdx + x];
                        if (v > highGate) return true;
                        sum += v;
                        count++;
                    }
                }
            }
            if (count == 0) return false;
            return (sum / Math.Max(1, count)) > avgGate;
        }

        if (_cfg.use_adaptive_tiling)
        {
            var roiRaw = EstimateBodyBounds(vol.data, D, H, W, -0.85f);
            var zRoi = ExpandBounds(roiRaw.zMin, roiRaw.zMax, Math.Max(2, PD / 6), D);
            var yRoi = ExpandBounds(roiRaw.yMin, roiRaw.yMax, Math.Max(2, PH / 6), H);
            var xRoi = ExpandBounds(roiRaw.xMin, roiRaw.xMax, Math.Max(2, PW / 6), W);

            int adaptiveSd = ComputeAdaptiveStep(PD, D, overlap, zRoi);
            int adaptiveSh = ComputeAdaptiveStep(PH, H, overlap, yRoi);
            int adaptiveSw = ComputeAdaptiveStep(PW, W, overlap, xRoi);

            int guardZ = Math.Max(4, PD / 8);
            int guardY = Math.Max(4, PH / 8);
            int guardX = Math.Max(4, PW / 8);

            var startZ = BuildAxisStarts(D, PD, adaptiveSd, zRoi, guardZ);
            var startY = BuildAxisStarts(H, PH, adaptiveSh, yRoi, guardY);
            var startX = BuildAxisStarts(W, PW, adaptiveSw, xRoi, guardX);

            var adaptiveAll = new List<(int z, int y, int x)>(Math.Max(1, startZ.Count * startY.Count * startX.Count));
            foreach (var z0 in startZ)
                foreach (var y0 in startY)
                    foreach (var x0 in startX)
                        adaptiveAll.Add((z0, y0, x0));

            int sampleRz = Math.Max(1, PD / 24);
            int sampleRy = Math.Max(1, PH / 24);
            int sampleRx = Math.Max(1, PW / 24);
            var adaptiveStarts = new List<(int z, int y, int x)>(adaptiveAll.Count);
            foreach (var tile in adaptiveAll)
            {
                var (z0, y0, x0) = tile;
                bool touchesEdge =
                    z0 == 0 || (z0 + PD) >= D ||
                    y0 == 0 || (y0 + PH) >= H ||
                    x0 == 0 || (x0 + PW) >= W;

                int cz = Math.Max(0, Math.Min(D - 1, z0 + PD / 2));
                int cy = Math.Max(0, Math.Min(H - 1, y0 + PH / 2));
                int cx = Math.Max(0, Math.Min(W - 1, x0 + PW / 2));

                bool centerInside =
                    CenterWithin(cz, zRoi, guardZ) &&
                    CenterWithin(cy, yRoi, guardY) &&
                    CenterWithin(cx, xRoi, guardX);

                bool keep = touchesEdge;
                if (!touchesEdge)
                {
                    if (!centerInside)
                        continue;
                    if (!TileCenterHasBody(vol.data, D, H, W, cz, cy, cx, sampleRz, sampleRy, sampleRx, -0.55f, -0.90f))
                        continue;
                    keep = true;
                }

                if (keep)
                    adaptiveStarts.Add(tile);
            }

            if (adaptiveStarts.Count > 0 && adaptiveStarts.Count <= rawTiles)
            {
                starts = adaptiveStarts;
                rawTiles = adaptiveAll.Count;
            }
        }

        int tiles = starts.Count;
        int culledTiles = Math.Max(0, rawTiles - tiles);
        Debug.Log($"[tiling] adaptive={_cfg.use_adaptive_tiling}, rawTiles={rawTiles}, activeTiles={tiles}");

        void RunMirrorPass(bool flipZ, bool flipY, bool flipX, float padValue)
        {
            const int BATCH = 6;
            int patchVolume = PD * PH * PW;

            var shapeInt = new[] { BATCH, 1, PD, PH, PW };
            var shapeLng = new long[] { BATCH, 1, PD, PH, PW };
            var inBufA = new OrtFloat16[BATCH * patchVolume];
            var inBufB = new OrtFloat16[BATCH * patchVolume];
            var tenA   = new DenseTensor<OrtFloat16>(inBufA, shapeInt);
            var tenB   = new DenseTensor<OrtFloat16>(inBufB, shapeInt);
            var novA   = NamedOnnxValue.CreateFromTensor(_inName, tenA);
            var novB   = NamedOnnxValue.CreateFromTensor(_inName, tenB);
            var inputs = new List<NamedOnnxValue>(1);
            var padHalf = new OrtFloat16(FloatToHalfBits(padValue));

            long prepTicksSum = 0, runTicksSum = 0;
            int  nBatchesExecuted = 0;
            double tickToMs = 1000.0 / System.Diagnostics.Stopwatch.Frequency;

            int PackBatch(OrtFloat16[] buf, int startTile)
            {
                int bEff = Math.Min(BATCH, tiles - startTile);
                for (int bi = 0; bi < bEff; bi++)
                {
                    var (z0, y0, x0) = starts[startTile + bi];
                    int baseBatch = bi * patchVolume;
                    for (int zz = 0; zz < PD; zz++)
                    {
                        int gzAug = z0 + zz;
                        bool inz = gzAug < D;
                        int gz = MirrorIndex(gzAug, D, flipZ);
                        for (int yy = 0; yy < PH; yy++)
                        {
                            int gyAug = y0 + yy;
                            bool iny = inz && gyAug < H;
                            int gy = MirrorIndex(gyAug, H, flipY);
                            int baseIn = baseBatch + (zz * PH + yy) * PW;
                            int baseG  = (gz * H + gy) * W;
                            for (int xx = 0; xx < PW; xx++)
                            {
                                int gxAug = x0 + xx;
                                int gx = MirrorIndex(gxAug, W, flipX);
                                float v = (iny && gxAug < W) ? vol.data[baseG + gx] : padValue;
                                buf[baseIn + xx] = new OrtFloat16(FloatToHalfBits(v));
                            }
                        }
                    }
                }
                int tailStart = bEff * patchVolume;
                if (tailStart < buf.Length)
                {
                    for (int i = tailStart; i < buf.Length; i++)
                        buf[i] = padHalf;
                }
                return bEff;
            }

            int tileStart = 0;
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            int bEffCur = PackBatch(inBufA, tileStart);
            long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
            prepTicksSum += (t1 - t0);
            tileStart += bEffCur;

            Task<int> prepNext = (tileStart < tiles)
                ? Task.Run(() => PackBatch(inBufB, tileStart))
                : null;

            bool useA = true;
            while (true)
            {
                inputs.Clear();
                inputs.Add(useA ? novA : novB);

                long t2 = System.Diagnostics.Stopwatch.GetTimestamp();
                using (var res = _sess.Run(inputs, new[] { _outName }))
                {
                    long t3 = System.Diagnostics.Stopwatch.GetTimestamp();
                    runTicksSum += (t3 - t2);

                    var tOut = res[0].AsTensor<OrtFloat16>();
                    ReadOnlySpan<OrtFloat16> probF_all =
                        tOut is DenseTensor<OrtFloat16> dense ? dense.Buffer.Span : tOut.ToArray();

                    for (int bi = 0; bi < bEffCur; bi++)
                    {
                        var (z0, y0, x0) = starts[(tileStart - bEffCur) + bi];
                        int base1 = bi * PD * PH * PW;

                        bool interior =
                            (z0 + PD) <= D &&
                            (y0 + PH) <= H &&
                            (x0 + PW) <= W;

                        if (interior)
                            MergeTileInterior(probF_all, base1, z0, y0, x0, PD, PH, PW, D, H, W, hz, hy, hx, score, wmap, flipZ, flipY, flipX);
                        else
                            MergeTileEdge(probF_all, base1, z0, y0, x0, PD, PH, PW, D, H, W, hz, hy, hx, score, wmap, flipZ, flipY, flipX);
                    }
                }
                nBatchesExecuted++;

                if (prepNext == null) break;

                bEffCur = prepNext.Result;
                tileStart += bEffCur;
                useA = !useA;

                if (tileStart < tiles)
                {
                    if (useA)
                        prepNext = Task.Run(() => PackBatch(inBufB, tileStart));
                    else
                        prepNext = Task.Run(() => PackBatch(inBufA, tileStart));
                }
                else
                {
                    prepNext = null;
                }
            }

            (novA as IDisposable)?.Dispose();
            (novB as IDisposable)?.Dispose();

            if (tiles > 0 && nBatchesExecuted > 0)
            {
                double prepAvgMs  = (prepTicksSum * tickToMs) / Math.Max(1, nBatchesExecuted);
                double runAvgMs   = (runTicksSum  * tickToMs) / Math.Max(1, nBatchesExecuted);
                double runTotalMs =  runTicksSum  * tickToMs;
                string tag = $"{(flipZ ? 'Z' : '-')}{(flipY ? 'Y' : '-')}{(flipX ? 'X' : '-')}";

                Debug.Log($"[Predictor][TTA:{tag}] tiles={tiles} (raw {rawTiles}, culled {culledTiles}), batch={BATCH}, nBatches={nBatchesExecuted}, " +
                        $"avg patch-prep/batch={prepAvgMs:F1} ms, avg onnx-run/batch={runAvgMs:F1} ms, " +
                        $"onnx-run total={runTotalMs:F1} ms");
            }
        }

        foreach (var mirror in SelectTtaMirrors(_ttaPasses))
        {
            RunMirrorPass(mirror.flipZ, mirror.flipY, mirror.flipX, padValue);
        }
        // 合成平均 → 0..1 クリップ（既存と同じ）
        var prob = new float[D * H * W];
        for (int iPix = 0; iPix < prob.Length; iPix++)
        {
            float v = (wmap[iPix] > 0f) ? (score[iPix] / wmap[iPix]) : 0f;
            if (float.IsNaN(v) || float.IsInfinity(v)) v = 0f;
            prob[iPix] = Math.Clamp(v, 0f, 1f);
        }
        var pst = Stats(prob);
        Debug.Log($"[prob01] min={pst.min:F3}, max={pst.max:F3}, mean={pst.mean:F3}");
// ===== 3) 後処理 =====

        // まず「確率」を原画像グリッドへ戻す（trilinear）
        int D0 = vol0.D, H0 = vol0.H, W0 = vol0.W;
        var prob_orig = ResampleProcToOrig_Trilinear(
            prob, D, H, W, vol.spacing,    // proc space (ZYX spacing)
            D0, H0, W0, vol0.spacing,      // original space (ZYX spacing)
            vol.originVox                  // crop開始座標（z,y,x）
        );

        // CT 生HU は“原画像のまま”整形（-1200..3071 に丸め、shortへ）
        short[] ctHU_orig = null;
        if (ctRaw_beforeNorm != null && ctRaw_beforeNorm.Length == D0 * H0 * W0)
        {
            ctHU_orig = new short[D0 * H0 * W0];
            for (int i = 0; i < ctHU_orig.Length; i++)
            {
                float v = ctRaw_beforeNorm[i];
                if (v < -1200f) v = -1200f;
                if (v > 3071f)  v = 3071f;
                ctHU_orig[i] = (short)Math.Round(v);
            }
        }

        // 原画像の spacing(mm) を渡す（ZYX→XYZ へ並べ替え）
        var spmm_orig = EnsureMmXYZFromZYX(vol0.spacing);
        UnityEngine.Debug.Log($"[spacingMm:orig] {spmm_orig[0]:F4}, {spmm_orig[1]:F4}, {spmm_orig[2]:F4} (mm)");

        // 原画像で後処理
        var pp = Postproc.PostprocFull.Params.Default;
        var swPost = System.Diagnostics.Stopwatch.StartNew();
        var post = Postproc.PostprocFull.Run(prob_orig, D0, H0, W0, spmm_orig, ctHU_orig, pp);
        swPost.Stop();
        UnityEngine.Debug.Log($"[Predictor] PostprocFull.Run (orig-grid) = {swPost.Elapsed.TotalSeconds:F2}s");

        // 以降は、もう原画像グリッドで完成しているので“復元”不要
        var out4D = new byte[1, geo.Slices][,]; // geo.Slices==D0 を想定
        for (int z = 0; z < D0; z++)
        {
            var sl = new byte[H0, W0];
            for (int y = 0; y < H0; y++)
                for (int x = 0; x < W0; x++)
                    sl[y, x] = post.FinalMask[(z * H0 + y) * W0 + x] != 0 ? (byte)255 : (byte)0;
            out4D[0, z] = sl;
        }

        var profilePath = _sess.EndProfiling();
        Debug.Log($"[ONNX] profile saved: {profilePath}");
        return new Mask4DB(geo, out4D);
    }

    int AutoTuneBatch(
        InferenceSession sess, string inName, string outName,
        UnetPreproc.VolumeF vol, List<(int z,int y,int x)> starts,
        int PD, int PH, int PW, float[] hz, float[] hy, float[] hx)
    {
        if (starts.Count == 0) return 4; // 念のため

        double bestMs = double.MaxValue;
        int bestB = 4;
        float padValue = FindMin(vol.data);

        foreach (int B in _batchCandidates)
        {
            // 入力テンソルを準備（自前配列で再利用）
            var inBuf = new float[B * 1 * PD * PH * PW];
            var xTensor = new DenseTensor<float>(inBuf, new[] { B, 1, PD, PH, PW });
            var feed = new List<NamedOnnxValue>(1);

            // 先頭から _tuneBatchesToTry バッチだけ試す（足りなければ途中で打ち切り）
            int tiles = Math.Min(starts.Count, B * _tuneBatchesToTry);
            if (tiles < B) { bestB = Math.Min(bestB, tiles == 0 ? 4 : tiles); break; }

            var sw = System.Diagnostics.Stopwatch.StartNew();
            bool ok = true;

            for (int baseIdx = 0; baseIdx < tiles; baseIdx += B)
            {
                for (int fillIdx = 0; fillIdx < inBuf.Length; fillIdx++)
                    inBuf[fillIdx] = padValue;

                // 詰め込み（境界外はゼロ）
                for (int bi = 0; bi < B; bi++)
                {
                    var (z0, y0, x0) = starts[baseIdx + bi];
                    for (int zz = 0; zz < PD; zz++)
                    {
                        int gz = z0 + zz; bool inz = gz < vol.D;
                        for (int yy = 0; yy < PH; yy++)
                        {
                            int gy = y0 + yy; bool iny = inz && gy < vol.H;
                            int baseIn = ((((bi * 1) + 0) * PD + zz) * PH + yy) * PW;
                            int baseG  = (gz * vol.H + gy) * vol.W;
                            for (int xx = 0; xx < PW; xx++)
                            {
                                int gx = x0 + xx;
                                inBuf[baseIn + xx] = (iny && gx < vol.W) ? vol.data[baseG + gx] : padValue;
                            }
                        }
                    }
                }

                // 推論（OOMや実行例外は候補失格として扱う）
                feed.Clear();
                feed.Add(NamedOnnxValue.CreateFromTensor(inName, xTensor));
                try
                {
                    using var res = sess.Run(feed, new[] { outName });
                    // 出力は読み捨て（速度だけ測る）
                    _ = res[0].AsTensor<float>().Dimensions;
                }
                catch
                {
                    ok = false; break; // B が大きすぎる等
                }
            }

            sw.Stop();
            if (!ok) continue; // この候補は無視

            double avgPerBatchMs = sw.Elapsed.TotalMilliseconds / Math.Max(1, tiles / B);
            if (avgPerBatchMs < bestMs) { bestMs = avgPerBatchMs; bestB = B; }
        }

        return bestB;
    }
    static float[] EnsureMm(float[] sp)
    {
        if (sp == null || sp.Length < 3) throw new ArgumentException("spacing must be length-3");
        float avg = (sp[0] + sp[1] + sp[2]) / 3f;
        float[] outv = (avg <= 0.02f)
            ? new float[] { sp[0] * 1000f, sp[1] * 1000f, sp[2] * 1000f }
            : new float[] { sp[0], sp[1], sp[2] };
        for (int i = 0; i < 3; i++)
            if (outv[i] <= 0f || outv[i] > 10f)
                throw new InvalidOperationException($"spacingMm[{i}]={outv[i]:F6} out of expected range (0,10] mm");
        return outv;
    }

    static (float min, float max, float mean) Stats(ReadOnlySpan<float> a)
    {
        double s = 0;
        float min = float.PositiveInfinity, max = float.NegativeInfinity;
        for (int i = 0; i < a.Length; i++)
        {
            float v = a[i];
            if (v < min) min = v;
            if (v > max) max = v;
            s += v;
        }
        return (min, max, (float)(s / Math.Max(1, a.Length)));
    }

    static float FindMin(ReadOnlySpan<float> data)
    {
        float min = float.PositiveInfinity;
        for (int i = 0; i < data.Length; i++)
            if (data[i] < min) min = data[i];
        return float.IsPositiveInfinity(min) ? 0f : min;
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    static int Lin(int z, int y, int x, int H, int W) => (z * H + y) * W + x;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int MirrorIndex(int idx, int size, bool flip) => flip ? (size - 1 - idx) : idx;

    void AxisSanityCheck(UnetPreproc.VolumeF vol)
    {
        int D = vol.D, H = vol.H, W = vol.W;
        var P = new (int z, int y, int x)[] { (0, 0, 0), (D / 2, H / 2, W / 2), (Math.Max(0, D - 1), Math.Max(0, H - 1), Math.Max(0, W - 1)) };
        float[] truth = new float[P.Length];
        for (int k = 0; k < P.Length; k++) truth[k] = vol.data[Lin(P[k].z, P[k].y, P[k].x, H, W)];
        var outBuf = new float[D * H * W];
        int sd = Math.Max((int)(_patch[0] * (1 - _overlap)), 1);
        int sh = Math.Max((int)(_patch[1] * (1 - _overlap)), 1);
        int sw = Math.Max((int)(_patch[2] * (1 - _overlap)), 1);
        int PD = _patch[0], PH = _patch[1], PW = _patch[2];

        var patch = new float[PD * PH * PW];
        for (int z0 = 0; z0 < D; z0 += sd)
            for (int y0 = 0; y0 < H; y0 += sh)
                for (int x0 = 0; x0 < W; x0 += sw)
                {
                    for (int zz = 0; zz < PD; zz++)
                        for (int yy = 0; yy < PH; yy++)
                            for (int xx = 0; xx < PW; xx++)
                            {
                                int gz = z0 + zz, gy = y0 + yy, gx = x0 + xx;
                                float v = (gz < D && gy < H && gx < W) ? vol.data[Lin(gz, gy, gx, H, W)] : 0f;
                                patch[(zz * PH + yy) * PW + xx] = v;
                            }
                    for (int zz = 0; zz < PD; zz++)
                        for (int yy = 0; yy < PH; yy++)
                            for (int xx = 0; xx < PW; xx++)
                            {
                                int gz = z0 + zz, gy = y0 + yy, gx = x0 + xx;
                                if (gz >= D || gy >= H || gx >= W) continue;
                                outBuf[Lin(gz, gy, gx, H, W)] = patch[(zz * PH + yy) * PW + xx];
                            }
                }
        for (int k = 0; k < P.Length; k++)
        {
            float got = outBuf[Lin(P[k].z, P[k].y, P[k].x, H, W)];
            if (Math.Abs(got - truth[k]) > 1e-6f)
                throw new InvalidOperationException(
                    $"Axis mismatch at ({P[k].z},{P[k].y},{P[k].x}): expect {truth[k]}, got {got}");
        }
        Debug.Log("[Axis] sanity check passed: (D,H,W)=(Z,Y,X) and Lin(z,y,x) consistent.");
    }

    static float[] EnsureMmXYZFromZYX(float[] spZYX)
    {
        if (spZYX == null || spZYX.Length < 3) throw new ArgumentException("spacing must be length-3");
        // Z,Y,X -> X,Y,Z に並べ替え
        float[] spXYZ = new float[] { spZYX[2], spZYX[1], spZYX[0] };
        // 単位が mm でない場合（m など）に備えて mm 正規化
        float avg = (Math.Abs(spXYZ[0]) + Math.Abs(spXYZ[1]) + Math.Abs(spXYZ[2])) / 3f;
        if (avg <= 0.02f) // 2cm 未満なら m→mm の可能性
        {
            spXYZ[0] *= 1000f; spXYZ[1] *= 1000f; spXYZ[2] *= 1000f;
        }
        return spXYZ;
    }

        // ZYX→XYZ の mm spacing へ並べ替え
        static float[] SpXYZ(float[] spZYX) => new float[] { spZYX[2], spZYX[1], spZYX[0] };

        // prob[proc] を原画像グリッドへ trilinear 逆写像（crop の originVox を考慮）
        static float[] ResampleProcToOrig_Trilinear(
            float[] src, int Ds, int Hs, int Ws, float[] spS_ZYX,
            int D0, int H0, int W0, float[] sp0_ZYX, int[] originVox /* z,y,x */)
        {
            var spS = SpXYZ(spS_ZYX);     // [sx,sy,sz] in mm
            var sp0 = SpXYZ(sp0_ZYX);
            int oz = originVox[0], oy = originVox[1], ox = originVox[2];

            float[] dst = new float[D0 * H0 * W0];

            float Sample(int z, int y, int x) {
                z = Math.Clamp(z, 0, Ds - 1);
                y = Math.Clamp(y, 0, Hs - 1);
                x = Math.Clamp(x, 0, Ws - 1);
                return src[(z * Hs + y) * Ws + x];
            }

            for (int z0 = 0; z0 < D0; z0++)
            {
                // 原画像ボクセル中心の物理座標（“crop原点”基準）
                float z_mm = (z0 - oz) * sp0[2];
                float zs = z_mm / Math.Max(1e-6f, spS[2]);
                int z = (int)Math.Floor(zs); float tz = zs - z;

                for (int y0 = 0; y0 < H0; y0++)
                {
                    float y_mm = (y0 - oy) * sp0[1];
                    float ys = y_mm / Math.Max(1e-6f, spS[1]);
                    int y = (int)Math.Floor(ys); float ty = ys - y;

                    for (int x0 = 0; x0 < W0; x0++)
                    {
                        float x_mm = (x0 - ox) * sp0[0];
                        float xs = x_mm / Math.Max(1e-6f, spS[0]);
                        int x = (int)Math.Floor(xs); float tx = xs - x;

                        // 範囲外は 0（背景）に
                        if (x < -1 || y < -1 || z < -1 || x >= Ws || y >= Hs || z >= Ds) {
                            dst[(z0 * H0 + y0) * W0 + x0] = 0f; continue;
                        }

                        float c000 = Sample(z,   y,   x  );
                        float c100 = Sample(z+1, y,   x  );
                        float c010 = Sample(z,   y+1, x  );
                        float c110 = Sample(z+1, y+1, x  );
                        float c001 = Sample(z,   y,   x+1);
                        float c101 = Sample(z+1, y,   x+1);
                        float c011 = Sample(z,   y+1, x+1);
                        float c111 = Sample(z+1, y+1, x+1);

                        float c00 = c000 * (1 - tx) + c001 * tx;
                        float c01 = c010 * (1 - tx) + c011 * tx;
                        float c10 = c100 * (1 - tx) + c101 * tx;
                        float c11 = c110 * (1 - tx) + c111 * tx;
                        float c0 = c00 * (1 - ty) + c01 * ty;
                        float c1 = c10 * (1 - ty) + c11 * ty;

                        dst[(z0 * H0 + y0) * W0 + x0] = c0 * (1 - tz) + c1 * tz;
                    }
                }
            }
            return dst;
        }

    public void Dispose() => _sess?.Dispose();
}

