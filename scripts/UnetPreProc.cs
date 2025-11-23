using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Collections.Generic;
using System.Collections.Concurrent;
using System.Threading.Tasks;
using UnityEngine;
using iTSurgery.CardioFlowDesignFramework.Matrix;
using Newtonsoft.Json;

public class UnetPreproc
{
    [Serializable]
    public class CtNormCfg
    {
        public bool use_dataset_stats = true;
        public float percentile_00_5 = -167f;
        public float percentile_99_5 = 723f;
        public float mean = 147.46f;
        public float std = 178.36f;
        public float clipMinFallback = -1024f;  // 念のため
        public float clipMaxFallback = 3071f;
    }

    [Serializable]
    public class Config
    {
        public float[] target_spacing = new float[] { 0.5f, 0.35f, 0.35f }; // [D,H,W]
        public int interp_order_xy = 3;    // 3≈cubic
        public int interp_order_z = 1;    // linear (match nnUNet default)
        public CtNormCfg ct_norm = new CtNormCfg();
        public bool crop_nonzero = true;
        public int crop_margin_vox = 3;
        public bool use_adaptive_tiling = false;
        public int tta_passes = 1; // 1,3,8 supported
    }

    public struct VolumeF
    {
        public int D, H, W;
        public float[] data;         // length=D*H*W
        public float[] spacing;      // [sd, sh, sw] mm
        public int[] originVox;      // 逆写像用（デクロップの開始座標）
    }

    public static Config LoadConfig(string path)
    {
        var json = File.ReadAllText(path, Encoding.UTF8);
        return JsonConvert.DeserializeObject<Config>(json);
    }

    // === 0) Geometry -> VolumeF (float) ===
    public static VolumeF FromGeometry(Geometry geo)
    {
        int D = geo.Slices, H = geo.Rows, W = geo.Columns;
        var v = new VolumeF { D = D, H = H, W = W, data = new float[D * H * W], spacing = new float[3], originVox = new[] { 0, 0, 0 } };

        v.spacing[0] = geo.VoxelSizeM[0] * 1000f;
        v.spacing[1] = geo.VoxelSizeM[1] * 1000f;
        v.spacing[2] = geo.VoxelSizeM[2] * 1000f;

        for (int z = 0; z < D; z++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    v.data[(z * H + y) * W + x] = geo.Matrix[0, z][y, x];
        return v;
    }

    // === 1) Intensity: clip -> zscore ===
    public static void ApplyCtNormalization(VolumeF vol, CtNormCfg cfg)
    {
        float lo = cfg.percentile_00_5, hi = cfg.percentile_99_5;
        if (!cfg.use_dataset_stats)
        {
            var tmp = new float[vol.data.Length];
            Array.Copy(vol.data, tmp, tmp.Length);
            Array.Sort(tmp);
            int n = tmp.Length;
            int iLo = Math.Clamp((int)(0.005f * (n - 1)), 0, n - 1);
            int iHi = Math.Clamp((int)(0.995f * (n - 1)), 0, n - 1);
            lo = float.IsFinite(tmp[iLo]) ? tmp[iLo] : cfg.clipMinFallback;
            hi = float.IsFinite(tmp[iHi]) ? tmp[iHi] : cfg.clipMaxFallback;
        }
        if (hi <= lo) { lo = cfg.clipMinFallback; hi = cfg.clipMaxFallback; }

        // クリップ
        for (int i = 0; i < vol.data.Length; i++)
        {
            float v = vol.data[i];
            if (v < lo) v = lo; else if (v > hi) v = hi;
            vol.data[i] = v;
        }

        // z-score
        float mean, std;
        if (cfg.use_dataset_stats)
        {
            mean = cfg.mean; std = Math.Max(1e-6f, cfg.std);
        }
        else
        {
            double mu = 0; foreach (var v in vol.data) mu += v; mu /= vol.data.Length;
            double va = 0; foreach (var v in vol.data) { var d = v - mu; va += d * d; }
            va /= vol.data.Length;
            mean = (float)mu; std = (float)Math.Sqrt(va + 1e-8);
        }
        for (int i = 0; i < vol.data.Length; i++) vol.data[i] = (vol.data[i] - mean) / std;
    }

    // === 2) Crop to nonzero (optional) ===
    public static VolumeF CropNonzero(VolumeF vol, int margin = 2)
    {
        int D = vol.D, H = vol.H, W = vol.W;
        int zmin = D, zmax = -1, ymin = H, ymax = -1, xmin = W, xmax = -1;
        // “非ゼロ”の近似：クリップ前のCTだと空気は~0に近いので、ここでは閾値 |v|>1e-6 を非ゼロとする
        for (int z = 0; z < D; z++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                {
                    float v = vol.data[(z * H + y) * W + x];
                    if (MathF.Abs(v) > 1e-6f)
                    {
                        if (z < zmin) zmin = z; if (z > zmax) zmax = z;
                        if (y < ymin) ymin = y; if (y > ymax) ymax = y;
                        if (x < xmin) xmin = x; if (x > xmax) xmax = x;
                    }
                }
        if (zmax < zmin || ymax < ymin || xmax < xmin)
            return vol; // すべてゼロなら何もしない

        zmin = Math.Max(0, zmin - margin); zmax = Math.Min(D - 1, zmax + margin);
        ymin = Math.Max(0, ymin - margin); ymax = Math.Min(H - 1, ymax + margin);
        xmin = Math.Max(0, xmin - margin); xmax = Math.Min(W - 1, xmax + margin);

        int nD = zmax - zmin + 1, nH = ymax - ymin + 1, nW = xmax - xmin + 1;
        var outv = new VolumeF { D = nD, H = nH, W = nW, data = new float[nD * nH * nW], spacing = (float[])vol.spacing.Clone(), originVox = new int[] { zmin, ymin, xmin } };
        for (int z = 0; z < nD; z++)
            for (int y = 0; y < nH; y++)
                for (int x = 0; x < nW; x++)
                {
                    outv.data[(z * nH + y) * nW + x] = vol.data[((z + zmin) * H + (y + ymin)) * W + (x + xmin)];
                }
        return outv;
    }

    // === 3) Resample to target spacing (order_xy=3 相当 / order_z=0) ===

    public static VolumeF ResampleToSpacing(VolumeF src, float[] targetSpacing, int orderXY = 3, int orderZ = 0)
    {
        int nD = Math.Max(1, Mathf.RoundToInt(src.D * (src.spacing[0] / targetSpacing[0])));
        int nH = Math.Max(1, Mathf.RoundToInt(src.H * (src.spacing[1] / targetSpacing[1])));
        int nW = Math.Max(1, Mathf.RoundToInt(src.W * (src.spacing[2] / targetSpacing[2])));

        var dst = new VolumeF
        {
            D = nD,
            H = nH,
            W = nW,
            data = new float[nD * nH * nW],
            spacing = (float[])targetSpacing.Clone(),
            originVox = (int[])src.originVox.Clone()
        };

        float scaleZ = targetSpacing[0] / src.spacing[0];
        float scaleY = targetSpacing[1] / src.spacing[1];
        float scaleX = targetSpacing[2] / src.spacing[2];
        bool linearZ = orderZ > 0;

        int[] zIndex = linearZ ? null : new int[nD];
        int[] zFloor = linearZ ? new int[nD] : null;
        int[] zCeil  = linearZ ? new int[nD] : null;
        float[] zLerp = linearZ ? new float[nD] : null;

        if (!linearZ)
        {
            for (int z = 0; z < nD; z++)
            {
                float zf = (z + 0.5f) * scaleZ - 0.5f;
                zIndex[z] = Math.Clamp(Mathf.RoundToInt(zf), 0, src.D - 1);
            }
        }
        else
        {
            for (int z = 0; z < nD; z++)
            {
                float zf = (z + 0.5f) * scaleZ - 0.5f;
                int zFloorIdx = (int)MathF.Floor(zf);
                if (zFloorIdx < 0) zFloorIdx = 0;
                int zCeilIdx = zFloorIdx + 1;
                if (zCeilIdx >= src.D) zCeilIdx = src.D - 1;
                zFloor[z] = zFloorIdx;
                zCeil[z] = zCeilIdx;
                zLerp[z] = Mathf.Clamp01(zf - zFloorIdx);
            }
        }

        var yFloor = new int[nH];
        var yCeil = new int[nH];
        var yLerp = new float[nH];
        for (int y = 0; y < nH; y++)
        {
            float yf = (y + 0.5f) * scaleY - 0.5f;
            int yFloorIdx = (int)MathF.Floor(yf);
            if (yFloorIdx < 0) yFloorIdx = 0;
            int yCeilIdx = yFloorIdx + 1;
            if (yCeilIdx >= src.H) yCeilIdx = src.H - 1;
            yFloor[y] = yFloorIdx;
            yCeil[y] = yCeilIdx;
            yLerp[y] = Mathf.Clamp01(yf - yFloorIdx);
        }

        var xFloor = new int[nW];
        var xCeil = new int[nW];
        var xLerp = new float[nW];
        for (int x = 0; x < nW; x++)
        {
            float xf = (x + 0.5f) * scaleX - 0.5f;
            int xFloorIdx = (int)MathF.Floor(xf);
            if (xFloorIdx < 0) xFloorIdx = 0;
            int xCeilIdx = xFloorIdx + 1;
            if (xCeilIdx >= src.W) xCeilIdx = src.W - 1;
            xFloor[x] = xFloorIdx;
            xCeil[x] = xCeilIdx;
            xLerp[x] = Mathf.Clamp01(xf - xFloorIdx);
        }

        var zPartition = System.Collections.Concurrent.Partitioner.Create(0, nD);
        Parallel.ForEach(zPartition, range =>
        {
            for (int z = range.Item1; z < range.Item2; z++)
            {
                int dstZBase = z * nH * nW;

                if (!linearZ)
                {
                    int z0 = zIndex[z];
                    int srcPlane = z0 * src.H * src.W;

                    for (int y = 0; y < nH; y++)
                    {
                        int y0Floor = yFloor[y];
                        int y0Ceil = yCeil[y];
                        float ty = yLerp[y];
                        int dstBase = dstZBase + y * nW;

                        int srcRow0 = srcPlane + y0Floor * src.W;
                        int srcRow1 = srcPlane + y0Ceil * src.W;

                        for (int x = 0; x < nW; x++)
                        {
                            int x0Floor = xFloor[x];
                            int x0Ceil = xCeil[x];
                            float tx = xLerp[x];

                            float v00 = src.data[srcRow0 + x0Floor];
                            float v01 = src.data[srcRow0 + x0Ceil];
                            float v10 = src.data[srcRow1 + x0Floor];
                            float v11 = src.data[srcRow1 + x0Ceil];
                            float vy0 = v00 + (v01 - v00) * tx;
                            float vy1 = v10 + (v11 - v10) * tx;
                            dst.data[dstBase + x] = vy0 + (vy1 - vy0) * ty;
                        }
                    }
                }
                else
                {
                    int zFloorIdx = zFloor[z];
                    int zCeilIdx = zCeil[z];
                    float tz = zLerp[z];
                    int srcPlaneFloor = zFloorIdx * src.H * src.W;
                    int srcPlaneCeil = zCeilIdx * src.H * src.W;

                    for (int y = 0; y < nH; y++)
                    {
                        int y0Floor = yFloor[y];
                        int y0Ceil = yCeil[y];
                        float ty = yLerp[y];
                        int dstBase = dstZBase + y * nW;

                        int srcRowFF = srcPlaneFloor + y0Floor * src.W;
                        int srcRowFC = srcPlaneFloor + y0Ceil * src.W;
                        int srcRowCF = srcPlaneCeil + y0Floor * src.W;
                        int srcRowCC = srcPlaneCeil + y0Ceil * src.W;

                        for (int x = 0; x < nW; x++)
                        {
                            int x0Floor = xFloor[x];
                            int x0Ceil = xCeil[x];
                            float tx = xLerp[x];

                            float v00f = src.data[srcRowFF + x0Floor];
                            float v01f = src.data[srcRowFF + x0Ceil];
                            float v10f = src.data[srcRowFC + x0Floor];
                            float v11f = src.data[srcRowFC + x0Ceil];
                            float vy0f = v00f + (v01f - v00f) * tx;
                            float vy1f = v10f + (v11f - v10f) * tx;
                            float vzFloor = vy0f + (vy1f - vy0f) * ty;

                            float v00c = src.data[srcRowCF + x0Floor];
                            float v01c = src.data[srcRowCF + x0Ceil];
                            float v10c = src.data[srcRowCC + x0Floor];
                            float v11c = src.data[srcRowCC + x0Ceil];
                            float vy0c = v00c + (v01c - v00c) * tx;
                            float vy1c = v10c + (v11c - v10c) * tx;
                            float vzCeil = vy0c + (vy1c - vy0c) * ty;

                            dst.data[dstBase + x] = vzFloor + (vzCeil - vzFloor) * tz;
                        }
                    }
                }
            }
        });

        return dst;
    }

    // === 4) 逆変換（リサンプル戻し → デクロップ） ===
    public static byte[][,] ResizeMaskBackToOriginal(byte[][,] maskResampled, VolumeF procVol, Geometry origGeo)
    {
        // procVol は “推論に入れた体積（クロップ＋リサンプル後）”
        int dD = maskResampled.GetLength(0);
        int dH = maskResampled[0].GetLength(0);
        int dW = maskResampled[0].GetLength(1);

        int oD = origGeo.Slices, oH = origGeo.Rows, oW = origGeo.Columns;
        var outMask = new byte[oD][,];
        for (int z = 0; z < oD; z++) outMask[z] = new byte[oH, oW];

        // まず“処理前解像度（クロップ空間）”に最近傍で戻す
        // 逆方向：dst(=処理空間) → src(=クロップ空間)
        // ここでは簡易に、orig spacing と procVol.spacing の比で最近傍に写す
        float rz = (float)procVol.D / dD;
        float ry = (float)procVol.H / dH;
        float rx = (float)procVol.W / dW;

        for (int z = 0; z < dD; z++)
            for (int y = 0; y < dH; y++)
                for (int x = 0; x < dW; x++)
                {
                    int cz = Math.Clamp((int)MathF.Round(z * rz), 0, procVol.D - 1);
                    int cy = Math.Clamp((int)MathF.Round(y * ry), 0, procVol.H - 1);
                    int cx = Math.Clamp((int)MathF.Round(x * rx), 0, procVol.W - 1);
                    byte v = maskResampled[z][y, x];

                    // デクロップ：原点へ返す
                    int oz = procVol.originVox[0] + cz;
                    int oy = procVol.originVox[1] + cy;
                    int ox = procVol.originVox[2] + cx;
                    if (0 <= oz && oz < oD && 0 <= oy && oy < oH && 0 <= ox && ox < oW)
                        outMask[oz][oy, ox] = v;
                }
        return outMask;
    }

    public static byte[][,] RestoreMaskToOriginalNearest(
    byte[][,] maskResampled,   // 推論が出したマスク（リサンプル後の格子: [rD][rH,rW]）
    VolumeF resampledVol,      // ↑の体積（spacing=target, originVox=クロップ原点）
    VolumeF croppedVol,        // クロップ直後（リサンプル前）の体積（spacing=元のCTのまま, originVox保持）
    Geometry origGeo           // 最終的に戻したい“元ジオメトリ”のサイズ参照
)
    {
        int rD = maskResampled.GetLength(0);
        int rH = maskResampled[0].GetLength(0);
        int rW = maskResampled[0].GetLength(1);

        // 1) まず “クロップ空間（リサンプル前）”のサイズのマスクを作る
        int cD = croppedVol.D, cH = croppedVol.H, cW = croppedVol.W;
        var maskCropped = new byte[cD][,];
        for (int z = 0; z < cD; z++) maskCropped[z] = new byte[cH, cW];

        // 逆写像：cropped座標 (cz,cy,cx) → resampled座標 (rz,ry,rx)
        // 公式：dst→src をやった ResampleToSpacing の逆で、
        //   r = round((c + 0.5) * (cropped_spacing / resampled_spacing) - 0.5)
        float sz = croppedVol.spacing[0] / resampledVol.spacing[0];
        float sy = croppedVol.spacing[1] / resampledVol.spacing[1];
        float sx = croppedVol.spacing[2] / resampledVol.spacing[2];

        for (int cz = 0; cz < cD; cz++)
            for (int cy = 0; cy < cH; cy++)
                for (int cx = 0; cx < cW; cx++)
                {
                    int rz = Math.Clamp((int)MathF.Round((cz + 0.5f) * sz - 0.5f), 0, rD - 1);
                    int ry = Math.Clamp((int)MathF.Round((cy + 0.5f) * sy - 0.5f), 0, rH - 1);
                    int rx = Math.Clamp((int)MathF.Round((cx + 0.5f) * sx - 0.5f), 0, rW - 1);
                    maskCropped[cz][cy, cx] = maskResampled[rz][ry, rx];
                }

        // 2) デクロップして元のフルサイズへ戻す
        int oD = origGeo.Slices, oH = origGeo.Rows, oW = origGeo.Columns;
        var outMask = new byte[oD][,];
        for (int z = 0; z < oD; z++) outMask[z] = new byte[oH, oW];

        int z0 = croppedVol.originVox[0];
        int y0 = croppedVol.originVox[1];
        int x0 = croppedVol.originVox[2];

        for (int cz = 0; cz < cD; cz++)
            for (int cy = 0; cy < cH; cy++)
                for (int cx = 0; cx < cW; cx++)
                {
                    int oz = z0 + cz, oy = y0 + cy, ox = x0 + cx;
                    if (0 <= oz && oz < oD && 0 <= oy && oy < oH && 0 <= ox && ox < oW)
                        outMask[oz][oy, ox] = maskCropped[cz][cy, cx];
                }
        return outMask;
    }

}

