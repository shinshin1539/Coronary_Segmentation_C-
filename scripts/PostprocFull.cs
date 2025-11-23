// Assets/Scripts/iTSurgManagers/Processors/PostprocFull.cs
using System;
using System.Linq;
using System.Collections.Generic;
using Postproc.GraphCut;
using System.Threading.Tasks; 
using System.Buffers;
using System.Diagnostics;
using System.Collections.Concurrent; 
namespace Postproc
{
    public static class PostprocFull
    {
        public sealed class Params
        {
            public int DilateVoxMask = 4, DilateVoxSkel = 1, FgErodeVox = 2, BgShellVox = 2;
            public float BgShellMm = 1.5f;

            public int Neighborhood = 6;
            public float KDiag = 0.6f, SigmaX = 0.9f, SigmaI = 35.0f;

            public float AlphaDir = 0.4f, AlphaV = 0.3f, AlphaE = 0.4f;
            public int LocalNormWin = 7; public float VClipQ = 0.95f;

            public float LLoopMm = 3.0f, RThinMm = 0.8f, LSpurMm = 4.0f;
            public float DiagPenalty = 1.0f, AnglePenalty = 0.5f;
            public int GraphSmoothIters = 2;
            public float AllowBridgeExtraVox = 1.5f;
            public int PostSmoothRadiusVox = 1;
            public int KeepTopK = 2;

            public float Temp = 0.9f;   
            public float Lambda = 7.0f; 

            public float T_Hi = 0.55f;
            public float T_Lo = 0.15f;

            public float MinRadiusMm = 0.8f;
            public float SpurMinLenMm = 6.0f;

            public static Params Default => new Params();
        }

        public sealed class Result
        {
            public byte[] FinalMask;     // D*H*W (0/1)
            public ushort[] BranchLabel; // D*H*W (0=BG)
            public int D, H, W;
        }

        public static Result Run(
            float[] prob, int D, int H, int W,
            float[] spacingMm, short[]? ctHU,
            Params p)
        {
            var totalSw = Stopwatch.StartNew();
            var stageSw = Stopwatch.StartNew();
            var stageStats = new List<string>(12);

            void LogStage(string name)
            {
                double ms = stageSw.Elapsed.TotalMilliseconds;
                stageStats.Add($"{name}:{ms:F1}ms");
                UnityEngine.Debug.Log($"[Postproc] {name}: {ms:F1} ms");
                stageSw.Restart();
            }

            // 1) Hysteresis (6-neigh)
            var m0 = Hysteresis(prob, D, H, W, p.T_Hi, p.T_Lo);
            LogStage("Hysteresis");

            // 2) skeleton (morphological skeleton)
            var skel_raw = Skeletonize_ITKLike(m0, D, H, W);
            var g0 = BuildGraphFromSkeleton(skel_raw, D, H, W, spacingMm);
            g0 = KeepTopKGraphComponents(g0); 
            var skel = GraphToMask(g0, D*H*W);
            var graphSkel = g0;
            LogStage("Skeleton"); 

            // 3) ROI + hard seeds
            var roi = BuildRoi_PythonStyle(
                m0, skel, D, H, W,
                p.DilateVoxMask, p.DilateVoxSkel, p.FgErodeVox,
                p.BgShellVox, p.BgShellMm, spacingMm);
            LogStage("ROI");

            // 4) features (Frangi + gradient + local norm)
            var feat = ComputeFeatures(ctHU, D, H, W, spacingMm,
                                       p.LocalNormWin, p.SigmaI, p.VClipQ, roi.MaskNode);
            LogStage("Features");

            // 5) ROI gate (prob/edge/vesselness) before0.15f/0.1f/0.05f
            ApplyRoiGates(ref roi, m0, prob, feat.ENorm, feat.VNorm,
                          probGate: 0.10f, edgeGate: 0.07f, vGate: 0.03f);
            LogStage("ROI Gate");

            // 6) unary (temp)
            var unary = BuildUnary(prob, roi, D, H, W, p.Temp);
            ApplySignedDistancePriors(ref unary, roi, m0, D, H, W, spacingMm,
                                      priorScaleMm: p.BgShellMm, betaOut: 1.0f, betaIn: 0.3f);
            LogStage("Unary");

            // 7) pairwise 
            var dirField  = MakeDirFieldNearestPhys(graphSkel, D, H, W, spacingMm, bandRadiusVox: 3);
            var (U, V, Ww) = BuildPairwise_Py(roi, feat, dirField, D, H, W, spacingMm,
                                              p.Neighborhood, p.KDiag, p.Lambda, p.SigmaX, p.SigmaI,
                                              p.AlphaDir, p.AlphaE, p.AlphaV);
            LogStage("Pairwise");

            double meanUnary = 0; for (int i = 0; i < unary.N; i++) meanUnary += 0.5 * (unary.CapS[i] + unary.CapT[i]);
            meanUnary /= Math.Max(1, unary.N);
            double meanPair = Ww.Length > 0 ? Ww.Average(w => (double)w) : 0;
            UnityEngine.Debug.Log($"[DBG] meanUnary={meanUnary:F1}, meanPair={meanPair:F1}, ratio={meanPair/Math.Max(1e-9, meanUnary):F2}");

            var labels = SolveGraphCut(unary, U, V, Ww);
            // polarity check by hard seeds
            int fgPinned = 0, fgAs1 = 0, bgPinned = 0, bgAs1 = 0;
            for (int n = 0; n < unary.N; n++)
            {
                int gi = roi.GIndex[n];
                if (roi.Hard[gi] > 0) { fgPinned++; if (labels[n] == 1) fgAs1++; }
                else if (roi.Hard[gi] < 0) { bgPinned++; if (labels[n] == 1) bgAs1++; }
            }
            bool oneIsFG = (fgPinned > 0) ? (fgAs1 * 2 >= fgPinned) : (bgPinned > 0 ? !(bgAs1 * 2 >= bgPinned) : true);
            if (!oneIsFG) { for (int i = 0; i < labels.Length; i++) labels[i] ^= 1; }

            var bin = LabelsToMask(labels, roi, D, H, W);
            for (int i = 0; i < bin.Length; i++) if (roi.NodeId[i] < 0) bin[i] = 0;
            LogStage("GraphCut");

            var skelBridge = DilateMask(skel, D, H, W, 1);
            for (int i = 0; i < bin.Length; i++)
            {//
                if (roi.NodeId[i] >= 0 && skelBridge[i] != 0)
                    bin[i] = 1;
            }

            // 9) keep top-2 components (volume)
            KeepOnlyComponentsTouchingAnchor(ref bin, m0, skel, D, H, W);
            RemoveSmallComponents(ref bin, D, H, W, 50);
            KeepTopKComponents(ref bin, D, H, W, p.KeepTopK); 
            
            // 10) post clean 
            var binClean =  bin;
            LogStage("Labeling");

            var graphFinal = FilterGraphByMask(graphSkel, binClean);
            if (graphFinal.Nodes.Count == 0)
            {
                var skelFinal = Skeletonize_ITKLike(binClean, D, H, W);
                graphFinal = BuildGraphFromSkeleton(skelFinal, D, H, W, spacingMm);
            }
            graphFinal = KeepTopKGraphComponents(graphFinal);
            var protect2 = LmtProtect(graphFinal, binClean, D, H, W, spacingMm);
            var cleaned2 = CleanAndContract(graphFinal, binClean, D, H, W, spacingMm,
                                            p.LLoopMm, p.MinRadiusMm, p.SpurMinLenMm, protect2);
            var branch = AssignBranchLabels(binClean, cleaned2, D, H, W, spacingMm);
            LogStage("Post Clean");

            totalSw.Stop();
            UnityEngine.Debug.Log($"[Postproc] Total: {totalSw.Elapsed.TotalMilliseconds:F1} ms ({string.Join(" | ", stageStats)})");
            return new Result { FinalMask = binClean, BranchLabel = branch, D = D, H = H, W = W };
        }
        private static int Lin(int z, int y, int x, int H, int W) => (z * H + y) * W + x;

        private static IEnumerable<(int z, int y, int x)> Neigh6(int z, int y, int x, int D, int H, int W)
        {
            if (z > 0) yield return (z - 1, y, x);
            if (z + 1 < D) yield return (z + 1, y, x);
            if (y > 0) yield return (z, y - 1, x);
            if (y + 1 < H) yield return (z, y + 1, x);
            if (x > 0) yield return (z, y, x - 1);
            if (x + 1 < W) yield return (z, y, x + 1);
        }

        private static byte[] GraphToMask(Graph g, int N)
        {
            var m = new byte[N];
            foreach (var i in g.Nodes) m[i] = 1;
            return m;
        }

        private static Graph FilterGraphByMask(Graph g, byte[] mask)
        {
            var filtered = new Graph();
            if (g == null || g.Nodes == null || g.Nodes.Count == 0) return filtered;

            var keep = new HashSet<int>();
            foreach (var node in g.Nodes)
            {
                if (node >= 0 && node < mask.Length && mask[node] != 0)
                    keep.Add(node);
            }
            if (keep.Count == 0) return filtered;

            var nodes = new List<int>(keep.Count);
            foreach (var node in keep) nodes.Add(node);
            filtered.Nodes = nodes;

            foreach (var node in nodes)
            {
                if (!g.Adj.TryGetValue(node, out var adj))
                {
                    filtered.Adj[node] = new List<int>();
                    continue;
                }
                var list = new List<int>();
                foreach (var nb in adj)
                {
                    if (keep.Contains(nb)) list.Add(nb);
                }
                filtered.Adj[node] = list;
            }
            return filtered;
        }

        private readonly struct Bounds3D
        {
            public readonly int Z0, Z1, Y0, Y1, X0, X1;
            public readonly bool HasMask;

            public Bounds3D(int z0, int z1, int y0, int y1, int x0, int x1, bool hasMask)
            {
                Z0 = z0; Z1 = z1;
                Y0 = y0; Y1 = y1;
                X0 = x0; X1 = x1;
                HasMask = hasMask;
            }

            public static Bounds3D Full(int D, int H, int W) => new Bounds3D(0, D - 1, 0, H - 1, 0, W - 1, hasMask: false);
        }

        private static (int d, int h, int w) BoundsShape(Bounds3D b)
        {
            int d = Math.Max(0, b.Z1 - b.Z0 + 1);
            int h = Math.Max(0, b.Y1 - b.Y0 + 1);
            int w = Math.Max(0, b.X1 - b.X0 + 1);
            return (d, h, w);
        }

        private static bool CoversAll(Bounds3D b, int D, int H, int W) =>
            !b.HasMask ||
            (b.Z0 == 0 && b.Z1 == D - 1 &&
             b.Y0 == 0 && b.Y1 == H - 1 &&
             b.X0 == 0 && b.X1 == W - 1);

        private static Bounds3D ComputeMaskBounds(byte[] mask, int D, int H, int W, int pad)
        {
            if (mask == null || mask.Length == 0) return Bounds3D.Full(D, H, W);

            int z0 = D, y0 = H, x0 = W;
            int z1 = -1, y1 = -1, x1 = -1;
            bool any = false;
            int HW = H * W;

            for (int idx = 0; idx < mask.Length; idx++)
            {
                if (mask[idx] == 0) continue;
                any = true;
                int z = idx / HW;
                int y = (idx - z * HW) / W;
                int x = idx % W;
                if (z < z0) z0 = z;
                if (z > z1) z1 = z;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
            }

            if (!any) return Bounds3D.Full(D, H, W);

            if (pad > 0)
            {
                z0 = Math.Max(0, z0 - pad); z1 = Math.Min(D - 1, z1 + pad);
                y0 = Math.Max(0, y0 - pad); y1 = Math.Min(H - 1, y1 + pad);
                x0 = Math.Max(0, x0 - pad); x1 = Math.Min(W - 1, x1 + pad);
            }

            return new Bounds3D(z0, z1, y0, y1, x0, x1, hasMask: true);
        }

        private static Bounds3D ExpandBounds(Bounds3D bounds, int pad, int D, int H, int W)
        {
            if (!bounds.HasMask || pad <= 0) return bounds;
            int z0 = Math.Max(0, bounds.Z0 - pad);
            int y0 = Math.Max(0, bounds.Y0 - pad);
            int x0 = Math.Max(0, bounds.X0 - pad);
            int z1 = Math.Min(D - 1, bounds.Z1 + pad);
            int y1 = Math.Min(H - 1, bounds.Y1 + pad);
            int x1 = Math.Min(W - 1, bounds.X1 + pad);
            return new Bounds3D(z0, z1, y0, y1, x0, x1, hasMask: true);
        }

        private static void CopyToSubvolume<T>(T[] src, int D, int H, int W, Bounds3D bounds, T[] dst)
        {
            if (dst == null) throw new ArgumentNullException(nameof(dst));
            var (sd, sh, sw) = BoundsShape(bounds);
            int expected = sd * sh * sw;
            if (expected == 0) return;
            if (dst.Length < expected) throw new ArgumentException("Destination buffer too small", nameof(dst));

            int HW = H * W;
            int di = 0;
            for (int z = bounds.Z0; z <= bounds.Z1; z++)
            {
                int baseZ = z * HW;
                for (int y = bounds.Y0; y <= bounds.Y1; y++)
                {
                    int srcIdx = baseZ + y * W + bounds.X0;
                    Array.Copy(src, srcIdx, dst, di, sw);
                    di += sw;
                }
            }
        }

        private static void ScatterSubvolume<T>(T[] src, Bounds3D bounds, int D, int H, int W, T[] dst)
        {
            if (src == null) throw new ArgumentNullException(nameof(src));
            if (dst == null) throw new ArgumentNullException(nameof(dst));
            var (sd, sh, sw) = BoundsShape(bounds);
            int expected = sd * sh * sw;
            if (expected == 0) return;
            if (src.Length < expected) throw new ArgumentException("Source buffer too small", nameof(src));

            int HW = H * W;
            int si = 0;
            for (int z = bounds.Z0; z <= bounds.Z1; z++)
            {
                int baseZ = z * HW;
                for (int y = bounds.Y0; y <= bounds.Y1; y++)
                {
                    int dstIdx = baseZ + y * W + bounds.X0;
                    Array.Copy(src, si, dst, dstIdx, sw);
                    si += sw;
                }
            }
        }


        // ----------------- Hysteresis -----------------
        private static byte[] Hysteresis(float[] P, int D, int H, int W, float thi, float tlo)
        {
            var strong = new byte[P.Length];
            var weak = new byte[P.Length];
            for (int i = 0; i < P.Length; i++)
            {
                float p = P[i];
                if (p >= thi) strong[i] = 1;
                else if (p >= tlo) weak[i] = 1;
            }
            var outm = new byte[P.Length];
            var q = new Queue<int>();
            for (int i = 0; i < strong.Length; i++) if (strong[i] != 0) { outm[i] = 1; q.Enqueue(i); }
            while (q.Count > 0)
            {
                int i = q.Dequeue();
                int z = i / (H * W); int y = (i - z * H * W) / W; int x = i % W;
                foreach (var (nz, ny, nx) in Neigh6(z, y, x, D, H, W))
                {
                    int j = Lin(nz, ny, nx, H, W);
                    if (outm[j] == 0 && weak[j] != 0) { outm[j] = 1; q.Enqueue(j); }
                }
            }
            return outm;
        }

        private readonly struct Offset3 { public readonly int Dz, Dy, Dx; public Offset3(int dz, int dy, int dx) { Dz = dz; Dy = dy; Dx = dx; } }
        private static readonly System.Collections.Generic.Dictionary<int, Offset3[]> BallOffsetsCache = new System.Collections.Generic.Dictionary<int, Offset3[]>();

        private static Offset3[] GetBallOffsets(int radius)
        {
            if (radius <= 0) return System.Array.Empty<Offset3>();
            lock (BallOffsetsCache)
            {
                if (!BallOffsetsCache.TryGetValue(radius, out var offsets))
                {
                    var list = new System.Collections.Generic.List<Offset3>();
                    int r2 = radius * radius;
                    for (int dz = -radius; dz <= radius; dz++)
                        for (int dy = -radius; dy <= radius; dy++)
                            for (int dx = -radius; dx <= radius; dx++)
                                if (dz * dz + dy * dy + dx * dx <= r2)
                                    list.Add(new Offset3(dz, dy, dx));
                    offsets = list.ToArray();
                    BallOffsetsCache[radius] = offsets;
                }
                return offsets;
            }
        }

        private static void Dilate6(byte[] bin, int D, int H, int W, int radius)
        {
            if (radius <= 0) return;
            var offsets = GetBallOffsets(radius);
            if (offsets.Length == 0) return;

            var src = (byte[])bin.Clone();
            System.Threading.Tasks.Parallel.For(0, D, z =>
            {
                int zHW = z * H * W;
                for (int y = 0; y < H; y++)
                {
                    int baseIdx = zHW + y * W;
                    for (int x = 0; x < W; x++)
                    {
                        int idx = baseIdx + x;
                        if (src[idx] != 0)
                        {
                            bin[idx] = 1;
                            continue;
                        }

                        byte val = 0;
                        foreach (var off in offsets)
                        {
                            int nz = z + off.Dz;
                            int ny = y + off.Dy;
                            int nx = x + off.Dx;
                            if (nz < 0 || nz >= D || ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
                            int nIdx = (nz * H + ny) * W + nx;
                            if (src[nIdx] != 0) { val = 1; break; }
                        }
                        bin[idx] = val;
                    }
                }
            });
        }

        private static void Erode6(byte[] bin, int D, int H, int W, int radius)
        {
            if (radius <= 0) return;
            var offsets = GetBallOffsets(radius);
            if (offsets.Length == 0) return;

            var src = (byte[])bin.Clone();
            System.Threading.Tasks.Parallel.For(0, D, z =>
            {
                int zHW = z * H * W;
                for (int y = 0; y < H; y++)
                {
                    int baseIdx = zHW + y * W;
                    for (int x = 0; x < W; x++)
                    {
                        int idx = baseIdx + x;
                        if (src[idx] == 0)
                        {
                            bin[idx] = 0;
                            continue;
                        }
                        byte keep = 1;
                        foreach (var off in offsets)
                        {
                            int nz = z + off.Dz;
                            int ny = y + off.Dy;
                            int nx = x + off.Dx;
                            if (nz < 0 || nz >= D || ny < 0 || ny >= H || nx < 0 || nx >= W) { keep = 0; break; }
                            int nIdx = (nz * H + ny) * W + nx;
                            if (src[nIdx] == 0) { keep = 0; break; }
                        }
                        bin[idx] = keep;
                    }
                }
            });
        }

        // ----------------- ROI/Seeds -----------------
        private sealed class Roi
        {
            public int[] NodeId;   // -1: outside ROI, 0..N-1: node id
            public int[] GIndex;   // node -> global index
            public int N;
            public sbyte[] Hard;   // -1: BG hard, 0: none, +1: FG hard
            public byte[] MaskNode; // ROI in global indexing (0/1)
            public float[]? DistInside; // distance to BG for FG voxels
            public float[]? DistOutside; // distance to FG for BG voxels
        }

        private static Roi BuildRoi_PythonStyle(
            byte[] m0, byte[] skel, int D, int H, int W,
            int dilateVoxMask, int dilateVoxSkel, int fgErodeVox,
            int bgShellVox, float bgShellMm, float[] spMm)
        {
            int N = D * H * W;

            byte[] roi;
            byte[] fg;
            byte[] bg;
            float[] d_in;
            float[] d_out;

            (roi, fg, bg, d_in, d_out) = BuildRoiMasksCore(
                m0, skel, D, H, W,
                dilateVoxMask, dilateVoxSkel, fgErodeVox,
                bgShellVox, bgShellMm, spMm);

            var fgDil1 = (byte[])fg.Clone(); Dilate6(fgDil1, D, H, W, 1);
            for (int i = 0; i < N; i++)
            {
                if (fgDil1[i] != 0 && bg[i] != 0) bg[i] = 0;
                if (bg[i] != 0 && fg[i] != 0) fg[i] = 0;
            }

            var nodeId = new int[N]; Array.Fill(nodeId, -1);
            int nid = 0; for (int i = 0; i < N; i++) if (roi[i] != 0) nodeId[i] = nid++;
            var hard = new sbyte[N];
            for (int i = 0; i < N; i++)
            {
                if (fg[i] != 0) hard[i] = +1;
                else if (bg[i] != 0) hard[i] = -1;
                else hard[i] = 0;
            }
            var gIndex = new int[nid];
            for (int gi = 0; gi < N; gi++) { int k = nodeId[gi]; if (k >= 0) gIndex[k] = gi; }

            return new Roi
            {
                NodeId = nodeId,
                GIndex = gIndex,
                N = nid,
                Hard = hard,
                MaskNode = roi,
                DistInside = d_in,
                DistOutside = d_out
            };
        }

        private static (byte[] roi, byte[] fg, byte[] bg, float[] distInside, float[] distOutside) BuildRoiMasksCore(
            byte[] m0, byte[] skel, int D, int H, int W,
            int dilateVoxMask, int dilateVoxSkel, int fgErodeVox,
            int bgShellVox, float bgShellMm, float[] spMm)
        {
            int N = D * H * W;

            var roi = (byte[])m0.Clone();
            if (dilateVoxMask > 0) Dilate6(roi, D, H, W, dilateVoxMask);

            var skelBand = (byte[])skel.Clone();
            if (dilateVoxSkel > 0) Dilate6(skelBand, D, H, W, dilateVoxSkel);

            var fgCore = (byte[])m0.Clone();
            if (fgErodeVox > 0) Erode6(fgCore, D, H, W, fgErodeVox);

            var d_in = EDTInside(m0, D, H, W, spMm);
            var fg = new byte[N];
            for (int i = 0; i < N; i++) fg[i] = (byte)(((fgCore[i] != 0) || (skelBand[i] != 0 && roi[i] != 0)) ? 1 : 0);

            var inv = new byte[N]; for (int i = 0; i < N; i++) inv[i] = (byte)(m0[i] == 0 ? 1 : 0);
            var d_out = EDTInside(inv, D, H, W, spMm);
            var bg = new byte[N];
            float shell = Math.Max(bgShellMm, Math.Min(spMm[0], Math.Min(spMm[1], spMm[2])) * 0.99f);
            for (int i = 0; i < N; i++)
                if (roi[i] != 0 && m0[i] == 0 && d_out[i] <= shell) bg[i] = 1;

            bool bgHasAny = false;
            for (int i = 0; i < N; i++) { if (bg[i] != 0) { bgHasAny = true; break; } }
            if (!bgHasAny)
            {
                var a = (byte[])m0.Clone(); Dilate6(a, D, H, W, dilateVoxMask);
                var b = (byte[])m0.Clone(); Dilate6(b, D, H, W, dilateVoxMask + Math.Max(bgShellVox, 1));
                for (int i = 0; i < N; i++) bg[i] = (byte)((roi[i] != 0 && b[i] != 0 && a[i] == 0) ? 1 : 0);
            }

            return (roi, fg, bg, d_in, d_out);
        }

        private static (byte[] roi, byte[] fg, byte[] bg, float[] distInside, float[] distOutside) BuildRoiMasksSubvolume(
            byte[] m0, byte[] skel, int D, int H, int W,
            int dilateVoxMask, int dilateVoxSkel, int fgErodeVox,
            int bgShellVox, float bgShellMm, float[] spMm,
            Bounds3D bounds)
        {
            if (!bounds.HasMask || CoversAll(bounds, D, H, W))
                return BuildRoiMasksCore(m0, skel, D, H, W, dilateVoxMask, dilateVoxSkel, fgErodeVox, bgShellVox, bgShellMm, spMm);

            var (subD, subH, subW) = BoundsShape(bounds);
            if (subD <= 0 || subH <= 0 || subW <= 0)
                return BuildRoiMasksCore(m0, skel, D, H, W, dilateVoxMask, dilateVoxSkel, fgErodeVox, bgShellVox, bgShellMm, spMm);

            int subN = subD * subH * subW;
            var poolByte = ArrayPool<byte>.Shared;
            byte[] subMask = poolByte.Rent(subN);
            byte[] subSkel = poolByte.Rent(subN);
            try
            {
                CopyToSubvolume(m0, D, H, W, bounds, subMask);
                CopyToSubvolume(skel, D, H, W, bounds, subSkel);

                var (roiSub, fgSub, bgSub, dInSub, dOutSub) = BuildRoiMasksCore(
                    subMask, subSkel, subD, subH, subW,
                    dilateVoxMask, dilateVoxSkel, fgErodeVox,
                    bgShellVox, bgShellMm, spMm);

                var roiFull = new byte[D * H * W];
                var fgFull = new byte[D * H * W];
                var bgFull = new byte[D * H * W];
                var dInFull = new float[D * H * W];
                var dOutFull = new float[D * H * W];
                ScatterSubvolume(roiSub, bounds, D, H, W, roiFull);
                ScatterSubvolume(fgSub, bounds, D, H, W, fgFull);
                ScatterSubvolume(bgSub, bounds, D, H, W, bgFull);
                ScatterSubvolume(dInSub, bounds, D, H, W, dInFull);
                ScatterSubvolume(dOutSub, bounds, D, H, W, dOutFull);

                return (roiFull, fgFull, bgFull, dInFull, dOutFull);
            }
            finally
            {
                poolByte.Return(subMask, false);
                poolByte.Return(subSkel, false);
            }
        }
       
        private static float[] EDTInside(byte[] binary, int D, int H, int W, float[] sp)
        {
            int N = D * H * W;
            var f = new float[N];
            const float INF = 1e20f;
            Parallel.For(0, N, i => f[i] = (binary[i] == 0) ? 0f : INF);

            static void edt1d(float[] src, float[] dst, int n, float w2)
            {
                var v = new int[n];
                var z = new float[n + 1];
                int k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
                for (int q = 1; q < n; q++)
                {
                    float s;
                    while (true)
                    {
                        int vk = v[k];
                        float num = (src[q] + (q * q) * w2) - (src[vk] + (vk * vk) * w2);
                        s = num / (2f * (q - vk) * w2);
                        if (s > z[k]) break;
                        k--; if (k < 0) { k = 0; v[0] = q; z[0] = -INF; z[1] = INF; break; }
                    }
                    if (s <= z[k]) continue;
                    k++; v[k] = q; z[k] = s; z[k + 1] = INF;
                }
                int kk = 0;
                for (int q = 0; q < n; q++)
                {
                    while (z[kk + 1] < q) kk++;
                    int w = v[kk];
                    float dw = q - w;
                    dst[q] = (dw * dw) * w2 + src[w];
                }
            }

            var g = new float[N];
            var h = new float[N];
            var out2 = new float[N];

            float sx2 = sp[0] * sp[0], sy2 = sp[1] * sp[1], sz2 = sp[2] * sp[2];

        Parallel.For(0, D * H, ly =>
        {
            int z = ly / H, y = ly % H;
            int baseIdx = (z * H + y) * W;

            var pool = ArrayPool<float>.Shared;
            float[] src = pool.Rent(W);
            float[] dst = pool.Rent(W);
            try
            {
                for (int x = 0; x < W; x++) src[x] = f[baseIdx + x];  
                edt1d(src, dst, W, sx2);
                for (int x = 0; x < W; x++) g[baseIdx + x] = dst[x];  
            }
            finally { pool.Return(src, false); pool.Return(dst, false); }
        });

        Parallel.For(0, D * W, lz =>
        {
            int z = lz / W, x = lz % W;

            var pool = ArrayPool<float>.Shared;
            float[] src = pool.Rent(H);
            float[] dst = pool.Rent(H);
            try
            {
                for (int y = 0; y < H; y++) src[y] = g[(z * H + y) * W + x];
                edt1d(src, dst, H, sy2);
                for (int y = 0; y < H; y++) h[(z * H + y) * W + x] = dst[y];
            }
            finally { pool.Return(src, false); pool.Return(dst, false); }
        });

        Parallel.For(0, H * W, lx => 
        {
            int y = lx / W, x = lx % W;

            var pool = ArrayPool<float>.Shared;
            float[] src = pool.Rent(D);
            float[] dst = pool.Rent(D);
            try
            {
                for (int z = 0; z < D; z++) src[z] = h[(z * H + y) * W + x];
                edt1d(src, dst, D, sz2);
                for (int z = 0; z < D; z++) out2[(z * H + y) * W + x] = dst[z];
            }
            finally { pool.Return(src, false); pool.Return(dst, false); }
        });
        Parallel.For(0, N, i => out2[i] = (float)Math.Sqrt(Math.Max(0, out2[i])));
        return out2;
        }


        // ----------------- Features -----------------
        private sealed class Features { public float[] INorm; public float[] ENorm; public float[] VNorm; public float[] Gx, Gy, Gz; }

        private static Features ComputeFeatures(short[] ctHU, int D, int H, int W, float[] sp, int win, float sigmaI, float vClipQ, byte[] roimask)
        {
            _ = sigmaI; // reserved for future intensity gates
            int N = D * H * W;
            var featureSw = Stopwatch.StartNew();
            void LogFeatures(string name)
            {
                UnityEngine.Debug.Log($"[Features] {name}: {featureSw.ElapsedMilliseconds} ms");
                featureSw.Restart();
            }

            var I = new float[N];
            double sum = 0, sumSq = 0;
            object sumLock = new object();
            int sliceArea = H * W;

            if (ctHU != null)
            {
                int chunk = Math.Max(1, D / Math.Max(1, Environment.ProcessorCount * 4));
                var slicePartition = Partitioner.Create(0, D, chunk);
                Parallel.ForEach(slicePartition,
                    () => new double[2],
                    (range, state, local) =>
                    {
                        for (int z = range.Item1; z < range.Item2; z++)
                        {
                            int offset = z * sliceArea;
                            int end = offset + sliceArea;
                            for (int idx = offset; idx < end; idx++)
                            {
                                float v = ctHU[idx];
                                if (v < -200f) v = -200f;
                                else if (v > 800f) v = 800f;
                                I[idx] = v;
                                local[0] += v;
                                local[1] += (double)v * v;
                            }
                        }
                        return local;
                    },
                    local =>
                    {
                        lock (sumLock)
                        {
                            sum += local[0];
                            sumSq += local[1];
                        }
                    });
            }
            else
            {
                Array.Clear(I, 0, N);
            }

            double mean = sum / Math.Max(1, N);
            double variance = Math.Max(0.0, sumSq / Math.Max(1, N) - mean * mean);
            double std = Math.Sqrt(variance);
            if (std < 1e-6) std = 1.0;

            var zscorePartition = Partitioner.Create(0, D, Math.Max(1, D / Math.Max(1, Environment.ProcessorCount * 4)));
            Parallel.ForEach(zscorePartition, range =>
            {
                for (int z = range.Item1; z < range.Item2; z++)
                {
                    int offset = z * sliceArea;
                    int end = offset + sliceArea;
                    for (int idx = offset; idx < end; idx++)
                        I[idx] = (float)((I[idx] - mean) / std);
                }
            });
            LogFeatures("HU prep");

            var maskBounds = ComputeMaskBounds(roimask, D, H, W, pad: 2);

            var normBounds = ExpandBounds(maskBounds, Math.Max(1, win / 2) + 1, D, H, W);
            var INorm = new float[N];
            LocalNormIntoBuffer(I, INorm, D, H, W, win, normBounds);
            LogFeatures("LocalNorm");

            float[] sigmas = new float[] { 0.6f, 0.9f, 1.2f, 1.6f };
            int frangiPad = (int)Math.Ceiling(sigmas.Max() * 3f) + 2;
            var frangiBounds = ExpandBounds(maskBounds, frangiPad, D, H, W);
            var (frangiD, frangiH, frangiW) = BoundsShape(frangiBounds);
            byte[]? frangiMask = null;
            if (roimask != null && roimask.Length == N && frangiD > 0 && frangiH > 0 && frangiW > 0)
            {
                frangiMask = new byte[frangiD * frangiH * frangiW];
                CopyToSubvolume(roimask, D, H, W, frangiBounds, frangiMask);
            }

            int[] bestIdx;
            float[] V;
            float[] gx, gy, gz, gm;
            int frangiCount = Math.Max(0, frangiD * frangiH * frangiW);
            if (frangiCount <= 0)
            {
                gx = new float[N];
                gy = new float[N];
                gz = new float[N];
                gm = new float[N];
                V = ComputeVesselnessFrangiMultiScale_WithIndex(
                    INorm, D, H, W, sp, sigmas, vClipQ, beta: 0.5f, c: 15f,
                    frangiBounds, out bestIdx, gx, gy, gz, gm, frangiMask);
            }
            else
            {
                var gxLocal = new float[frangiCount];
                var gyLocal = new float[frangiCount];
                var gzLocal = new float[frangiCount];
                var gmLocal = new float[frangiCount];

                V = ComputeVesselnessFrangiMultiScale_WithIndex(
                    INorm, D, H, W, sp, sigmas, vClipQ, beta: 0.5f, c: 15f,
                    frangiBounds, out bestIdx, gxLocal, gyLocal, gzLocal, gmLocal, frangiMask);

                gx = new float[N];
                gy = new float[N];
                gz = new float[N];
                gm = new float[N];
                ScatterSubvolume(gxLocal, frangiBounds, D, H, W, gx);
                ScatterSubvolume(gyLocal, frangiBounds, D, H, W, gy);
                ScatterSubvolume(gzLocal, frangiBounds, D, H, W, gz);
                ScatterSubvolume(gmLocal, frangiBounds, D, H, W, gm);
            }
            LogFeatures("Frangi");

            var ENorm = new float[N];
            var maxBounds = ExpandBounds(maskBounds, Math.Max(1, win / 2) + 1, D, H, W);
            bool maxIsFull = !maxBounds.HasMask ||
                              (maxBounds.Z0 == 0 && maxBounds.Z1 == D - 1 &&
                               maxBounds.Y0 == 0 && maxBounds.Y1 == H - 1 &&
                               maxBounds.X0 == 0 && maxBounds.X1 == W - 1);
            NormalizeLocalMaxIntoBuffer(gm, ENorm, D, H, W, win, maxIsFull ? null : maxBounds);
            float vthr = QuantileMasked(V, roimask, vClipQ);
            Parallel.For(0, N, i => { if (V[i] > vthr) V[i] = vthr; });
            var VNorm = new float[N];
            NormalizeLocalMaxIntoBuffer(V, VNorm, D, H, W, win, maxIsFull ? null : maxBounds);
            LogFeatures("Local max");

            return new Features { INorm = INorm, ENorm = ENorm, VNorm = VNorm, Gx = gx, Gy = gy, Gz = gz };
        }
        private static void ZScore(float[] a)
        {
            double m = 0; for (int i = 0; i < a.Length; i++) m += a[i]; m /= Math.Max(1, a.Length);
            double v = 0; for (int i = 0; i < a.Length; i++) { double d = a[i] - m; v += d * d; }
            v = Math.Sqrt(v / Math.Max(1, a.Length));
            if (v < 1e-6) v = 1;
            for (int i = 0; i < a.Length; i++) a[i] = (float)((a[i] - m) / v);
        }

        private static void LocalNormIntoBuffer(float[] src, float[] dest, int D, int H, int W, int win, Bounds3D? bounds = null)
        {
            if (dest.Length < src.Length) throw new ArgumentException("Destination buffer too small", nameof(dest));
            Array.Clear(dest, 0, dest.Length);
            if (win <= 1 || src.Length == 0)
            {
                Array.Copy(src, dest, Math.Min(src.Length, dest.Length));
                return;
            }

            if (bounds.HasValue && bounds.Value.HasMask && !CoversAll(bounds.Value, D, H, W))
            {
                var b = bounds.Value;
                var (subD, subH, subW) = BoundsShape(b);
                if (subD <= 0 || subH <= 0 || subW <= 0) return;
                int subCount = subD * subH * subW;
                var pool = ArrayPool<float>.Shared;
                float[] subSrc = pool.Rent(subCount);
                float[] subDst = pool.Rent(subCount);
                try
                {
                    CopyToSubvolume(src, D, H, W, b, subSrc);
                    LocalNormFullInto(subSrc, subDst, subD, subH, subW, win);
                    ScatterSubvolume(subDst, b, D, H, W, dest);
                }
                finally
                {
                    pool.Return(subSrc, false);
                    pool.Return(subDst, false);
                }
                return;
            }

            LocalNormFullInto(src, dest, D, H, W, win);
        }

        private static void LocalNormFullInto(float[] src, float[] dest, int D, int H, int W, int win)
        {
            int N = src.Length;
            if (win <= 1 || N == 0)
            {
                Array.Copy(src, dest, Math.Min(src.Length, dest.Length));
                return;
            }

            int r = Math.Max(1, win / 2);

            var poolFloat = ArrayPool<float>.Shared;
            var poolDouble = ArrayPool<double>.Shared;
            float[] sq = poolFloat.Rent(N);
            double[] S1 = poolDouble.Rent(N);
            double[] S2 = poolDouble.Rent(N);
            try
            {
                for (int i = 0; i < N; i++) sq[i] = src[i] * src[i];
                Integral3D(src, S1, D, H, W);
                Integral3D(sq, S2, D, H, W);

                Parallel.For(0, D, z =>
                {
                    int zHW = z * H * W;
                    int z0 = Math.Max(0, z - r);
                    int z1 = Math.Min(D - 1, z + r);
                    int Lz = z1 - z0 + 1;

                    for (int y = 0; y < H; y++)
                    {
                        int zyW = zHW + y * W;
                        int y0 = Math.Max(0, y - r);
                        int y1 = Math.Min(H - 1, y + r);
                        int Ly = y1 - y0 + 1;

                        for (int x = 0; x < W; x++)
                        {
                            int i = zyW + x;
                            int x0 = Math.Max(0, x - r);
                            int x1 = Math.Min(W - 1, x + r);
                            int Lx = x1 - x0 + 1;

                            int cnt = Lx * Ly * Lz;
                            double sum = SumBox(S1, D, H, W, z0, y0, x0, z1, y1, x1);
                            double sum2 = SumBox(S2, D, H, W, z0, y0, x0, z1, y1, x1);

                            double mean = sum / Math.Max(1, cnt);
                            double mean2 = sum2 / Math.Max(1, cnt);
                            double var = Math.Max(0.0, mean2 - mean * mean);
                            double std = Math.Sqrt(var);
                            if (std < 1e-6) std = 1.0;

                            dest[i] = (float)((src[i] - mean) / std);
                        }
                    }
                });
            }
            finally
            {
                poolFloat.Return(sq, false);
                poolDouble.Return(S1, false);
                poolDouble.Return(S2, false);
            }
        }
        private static float[] BoxFilter(float[] a, int D, int H, int W, int win)
        {
            int r = Math.Max(1, win / 2);
            var t1 = Box1D(a,  D, H, W, r, axis: 2);
            var t2 = Box1D(t1, D, H, W, r, axis: 1);
            var t3 = Box1D(t2, D, H, W, r, axis: 0);
            return t3;  
        }

        private static float[] Box1D(float[] a, int D, int H, int W, int r, int axis)
        {
            var outv = new float[a.Length];

            if (axis == 2) 
            {
                int lines = D * H;
                Parallel.For(0, lines, ly =>
                {
                    int z = ly / H, y = ly % H;
                    int baseIdx = (z * H + y) * W;
                    double acc = 0; int cnt = 0;
                    for (int x = 0; x < W; x++)
                    {
                        int x0 = Math.Max(0, x - r), x1 = Math.Min(W - 1, x + r);
                        if (x == 0)
                        {
                            acc = 0; cnt = x1 - x0 + 1;
                            for (int xx = x0; xx <= x1; xx++) acc += a[baseIdx + xx];
                        }
                        else
                        {
                            int prev0 = Math.Max(0, x - 1 - r);
                            int prev1 = Math.Min(W - 1, x - 1 + r);
                            if (x1 > prev1) { acc += a[baseIdx + x1]; cnt++; }
                            if (x0 > prev0) { acc -= a[baseIdx + prev0]; cnt--; }
                        }
                        outv[baseIdx + x] = (float)(acc / Math.Max(1, cnt));
                    }
                });
            }
            else if (axis == 1) 
            {
                int lines = D * W;
                Parallel.For(0, lines, lz =>
                {
                    int z = lz / W, x = lz % W;
                    double acc = 0; int cnt = 0;
                    for (int y = 0; y < H; y++)
                    {
                        int y0 = Math.Max(0, y - r), y1 = Math.Min(H - 1, y + r);
                        if (y == 0)
                        {
                            acc = 0; cnt = y1 - y0 + 1;
                            for (int yy = y0; yy <= y1; yy++) acc += a[(z * H + yy) * W + x];
                        }
                        else
                        {
                            int prev0 = Math.Max(0, y - 1 - r);
                            int prev1 = Math.Min(H - 1, y - 1 + r);
                            if (y1 > prev1) { acc += a[(z * H + y1) * W + x]; cnt++; }
                            if (y0 > prev0) { acc -= a[(z * H + prev0) * W + x]; cnt--; }
                        }
                        outv[(z * H + y) * W + x] = (float)(acc / Math.Max(1, cnt));
                    }
                });
            }
            else
            {
                int lines = H * W;
                Parallel.For(0, lines, lx =>
                {
                    int y = lx / W, x = lx % W;
                    double acc = 0; int cnt = 0;
                    for (int z = 0; z < D; z++)
                    {
                        int z0 = Math.Max(0, z - r), z1 = Math.Min(D - 1, z + r);
                        if (z == 0)
                        {
                            acc = 0; cnt = z1 - z0 + 1;
                            for (int zz = z0; zz <= z1; zz++) acc += a[(zz * H + y) * W + x];
                        }
                        else
                        {
                            int prev0 = Math.Max(0, z - 1 - r);
                            int prev1 = Math.Min(D - 1, z - 1 + r);
                            if (z1 > prev1) { acc += a[(z1 * H + y) * W + x]; cnt++; }
                            if (z0 > prev0) { acc -= a[(prev0 * H + y) * W + x]; cnt--; }
                        }
                        outv[(z * H + y) * W + x] = (float)(acc / Math.Max(1, cnt));
                    }
                });
            }
            return outv;
        }
        private static void Integral3D(float[] a, double[] S, int D, int H, int W)
        {
            if (S.Length < a.Length) throw new ArgumentException("Integral buffer too small", nameof(S));
            Array.Clear(S, 0, a.Length);
            for (int z = 0; z < D; z++)
            {
                int zHW = z * H * W;
                for (int y = 0; y < H; y++)
                {
                    double rowAcc = 0.0;
                    int zyW = zHW + y * W;
                    for (int x = 0; x < W; x++)
                    {
                        rowAcc += a[zyW + x];
                        double above = (y > 0) ? S[zyW + x - W] : 0.0;
                        double front = (z > 0) ? S[zyW + x - H * W] : 0.0;
                        double diag  = (z > 0 && y > 0) ? S[zyW + x - H * W - W] : 0.0;
                        S[zyW + x] = rowAcc + above + front - diag;
                    }
                }
            }
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        private static double SumBox(double[] S, int D, int H, int W, int z0, int y0, int x0, int z1, int y1, int x1)
        {
            if (z0 < 0) z0 = 0; if (y0 < 0) y0 = 0; if (x0 < 0) x0 = 0;
            if (z1 >= D) z1 = D - 1; if (y1 >= H) y1 = H - 1; if (x1 >= W) x1 = W - 1;
            if (z0 > z1 || y0 > y1 || x0 > x1) return 0.0;

            int idx(int zz, int yy, int xx) => (zz * H + yy) * W + xx;

            double A = S[idx(z1, y1, x1)];
            double B = (x0 > 0) ? S[idx(z1, y1, x0 - 1)] : 0.0;
            double C = (y0 > 0) ? S[idx(z1, y0 - 1, x1)] : 0.0;
            double Dm= (z0 > 0) ? S[idx(z0 - 1, y1, x1)] : 0.0;
            double E = (x0 > 0 && y0 > 0) ? S[idx(z1, y0 - 1, x0 - 1)] : 0.0;
            double F = (x0 > 0 && z0 > 0) ? S[idx(z0 - 1, y1, x0 - 1)] : 0.0;
            double G = (y0 > 0 && z0 > 0) ? S[idx(z0 - 1, y0 - 1, x1)] : 0.0;
            double Hh= (x0 > 0 && y0 > 0 && z0 > 0) ? S[idx(z0 - 1, y0 - 1, x0 - 1)] : 0.0;

            return A - B - C - Dm + E + F + G - Hh;
        }
        private static float[] Gaussian3D(float[] a, int D, int H, int W, float sigmaVox)
        {
            var k = MakeGaussKernel1D(sigmaVox);

            int N = a.Length;
            var pool = ArrayPool<float>.Shared;
            float[] t1 = pool.Rent(N);
            float[] t2 = pool.Rent(N);
            var outv = new float[N];
            try
            {
                Gaussian3D_InPlace(a, D, H, W, k, t1, t2, outv);
                return outv;
            }
            finally
            {
                pool.Return(t1, clearArray: false);
                pool.Return(t2, clearArray: false);
            }
        }
        private static void Gaussian3D_InPlace(
            float[] src, int D, int H, int W, float[] kernel, float[] tmp1, float[] tmp2, float[] dst)
        {
            Convolve1D_InPlace(src, tmp1, D, H, W, kernel, axis: 2);
            Convolve1D_InPlace(tmp1, tmp2, D, H, W, kernel, axis: 1);
            Convolve1D_InPlace(tmp2, dst, D, H, W, kernel, axis: 0);
        }
        private static float[] MakeGaussKernel1D(float sigma)
        {
            int r = Math.Max(1, (int)Math.Ceiling(3 * sigma));
            var k = new float[2 * r + 1];
            double s2 = 2 * sigma * sigma;
            double sum = 0;
            for (int i = -r; i <= r; i++)
            {
                double v = Math.Exp(-(i * i) / s2);
                k[i + r] = (float)v; sum += v;
            }
            for (int i = 0; i < k.Length; i++) k[i] = (float)(k[i] / sum);
            return k;
        }
        private static float[] Convolve1D(float[] a, int D, int H, int W, float[] k, int axis)
        {
            var outv = new float[a.Length];
            int r = (k.Length - 1) / 2;

            if (axis == 2) // x
            {
                int lines = D * H;
                Parallel.For(0, lines, ly =>
                {
                    int z = ly / H, y = ly % H;
                    int baseIdx = (z * H + y) * W;
                    for (int x = 0; x < W; x++)
                    {
                        double s = 0;
                        for (int i = -r; i <= r; i++)
                        {
                            int xx = Math.Clamp(x + i, 0, W - 1);
                            s += a[baseIdx + xx] * k[i + r];
                        }
                        outv[baseIdx + x] = (float)s;
                    }
                });
            }
            else if (axis == 1) // y
            {
                int lines = D * W;
                Parallel.For(0, lines, lz =>
                {
                    int z = lz / W, x = lz % W;
                    for (int y = 0; y < H; y++)
                    {
                        double s = 0;
                        for (int i = -r; i <= r; i++)
                        {
                            int yy = Math.Clamp(y + i, 0, H - 1);
                            s += a[(z * H + yy) * W + x] * k[i + r];
                        }
                        outv[(z * H + y) * W + x] = (float)s;
                    }
                });
            }
            else // z
            {
                int lines = H * W;
                Parallel.For(0, lines, lx =>
                {
                    int y = lx / W, x = lx % W;
                    for (int z = 0; z < D; z++)
                    {
                        double s = 0;
                        for (int i = -r; i <= r; i++)
                        {
                            int zz = Math.Clamp(z + i, 0, D - 1);
                            s += a[(zz * H + y) * W + x] * k[i + r];
                        }
                        outv[(z * H + y) * W + x] = (float)s;
                    }
                });
            }
            return outv;
        }

        private static void Convolve1D_InPlace(float[] src, float[] dst, int D, int H, int W, float[] k, int axis)
        {
            int r = (k.Length - 1) / 2;
            if (axis == 2) // x
            {
                int lines = D * H;
                System.Threading.Tasks.Parallel.For(0, lines, ly =>
                {
                    int z = ly / H, y = ly % H;
                    int baseIdx = (z * H + y) * W;
                    for (int x = 0; x < W; x++)
                    {
                        double s = 0;
                        for (int i = -r; i <= r; i++)
                        {
                            int xx = Math.Clamp(x + i, 0, W - 1);
                            s += src[baseIdx + xx] * k[i + r];
                        }
                        dst[baseIdx + x] = (float)s;
                    }
                });
            }
            else if (axis == 1) // y
            {
                int lines = D * W;
                System.Threading.Tasks.Parallel.For(0, lines, lz =>
                {
                    int z = lz / W, x = lz % W;
                    for (int y = 0; y < H; y++)
                    {
                        double s = 0;
                        for (int i = -r; i <= r; i++)
                        {
                            int yy = Math.Clamp(y + i, 0, H - 1);
                            s += src[(z * H + yy) * W + x] * k[i + r];
                        }
                        dst[(z * H + y) * W + x] = (float)s;
                    }
                });
            }
            else // z
            {
                int lines = H * W;
                System.Threading.Tasks.Parallel.For(0, lines, lx =>
                {
                    int y = lx / W, x = lx % W;
                    for (int z = 0; z < D; z++)
                    {
                        double s = 0;
                        for (int i = -r; i <= r; i++)
                        {
                            int zz = Math.Clamp(z + i, 0, D - 1);
                            s += src[(zz * H + y) * W + x] * k[i + r];
                        }
                        dst[(z * H + y) * W + x] = (float)s;
                    }
                });
            }
        }
        private static (float[] gx, float[] gy, float[] gz, float[] gm) GradVec(float[] a, int D, int H, int W, float[] sp)
        {
            var gx = new float[a.Length]; var gy = new float[a.Length]; var gz = new float[a.Length]; var gm = new float[a.Length];

            Parallel.For(0, D, z =>
            {
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                    {
                        int i = (z * H + y) * W + x;
                        float xm1 = a[(z * H + y) * W + Math.Max(0, x - 1)];
                        float xp1 = a[(z * H + y) * W + Math.Min(W - 1, x + 1)];
                        float ym1 = a[(z * H + Math.Max(0, y - 1)) * W + x];
                        float yp1 = a[(z * H + Math.Min(H - 1, y + 1)) * W + x];
                        float zm1 = a[(Math.Max(0, z - 1) * H + y) * W + x];
                        float zp1 = a[(Math.Min(D - 1, z + 1) * H + y) * W + x];
                        float gxx = (xp1 - xm1) / Math.Max(1e-6f, 2 * sp[0]);
                        float gyy = (yp1 - ym1) / Math.Max(1e-6f, 2 * sp[1]);
                        float gzz = (zp1 - zm1) / Math.Max(1e-6f, 2 * sp[2]);
                        gx[i] = gxx; gy[i] = gyy; gz[i] = gzz;
                        float m = (float)Math.Sqrt(gxx * gxx + gyy * gyy + gzz * gzz);
                        gm[i] = m;
                        if (m > 1e-6f) { gx[i] /= m; gy[i] /= m; gz[i] /= m; }
                    }
            });
            return (gx, gy, gz, gm);
        }

        private static float[] ClipQuantile(float[] a, double q)
        {
            int n = a.Length;
            var pool = ArrayPool<float>.Shared;
            float[] outv = new float[n];
            float[] tmp = pool.Rent(n);
            try
            {
                Array.Copy(a, tmp, n);
                Array.Sort(tmp, 0, n);
                int k = (int)Math.Floor(Math.Max(0, Math.Min(n - 1, q * (n - 1))));
                float vq = tmp[k];

                for (int i = 0; i < n; i++) outv[i] = (a[i] > vq) ? vq : a[i];
                return outv;
            }
            finally { pool.Return(tmp, clearArray: false); }
        }

        private static void LocalMaxFilter(float[] src, float[] dst, int D, int H, int W, int win)
        {
            if (dst.Length < src.Length) throw new ArgumentException("Destination buffer too small", nameof(dst));
            if (win <= 1)
            {
                Array.Copy(src, dst, Math.Min(src.Length, dst.Length));
                return;
            }
            int r = Math.Max(1, win / 2);
            int N = src.Length;

            var pool = ArrayPool<float>.Shared;
            float[] tmp1 = pool.Rent(N);
            float[] tmp2 = pool.Rent(N);

            try
            {
                int linesX = D * H;
                Parallel.For(0, linesX,
                    () => new SlidingMaxWork(),
                    (lineIdx, state, work) =>
                    {
                        int z = lineIdx / H;
                        int y = lineIdx % H;
                        int start = (z * H + y) * W;
                        ApplySlidingMax1D(src, tmp1, start, W, 1, r, work);
                        return work;
                    },
                    work => work.Dispose());

                int linesY = D * W;
                Parallel.For(0, linesY,
                    () => new SlidingMaxWork(),
                    (lineIdx, state, work) =>
                    {
                        int z = lineIdx / W;
                        int x = lineIdx % W;
                        int start = z * H * W + x;
                        ApplySlidingMax1D(tmp1, tmp2, start, H, W, r, work);
                        return work;
                    },
                    work => work.Dispose());

                int linesZ = H * W;
                Parallel.For(0, linesZ,
                    () => new SlidingMaxWork(),
                    (lineIdx, state, work) =>
                    {
                        int y = lineIdx / W;
                        int x = lineIdx % W;
                        int start = y * W + x;
                        ApplySlidingMax1D(tmp2, dst, start, D, H * W, r, work);
                        return work;
                    },
                    work => work.Dispose());
            }
            finally
            {
                pool.Return(tmp1, false);
                pool.Return(tmp2, false);
            }
        }

        private sealed class SlidingMaxWork : IDisposable
        {
            private int[] _deque = Array.Empty<int>();

            public int[] RentDeque(int length)
            {
                if (_deque.Length < length)
                {
                    if (_deque.Length > 0) ArrayPool<int>.Shared.Return(_deque, false);
                    _deque = ArrayPool<int>.Shared.Rent(length);
                }
                return _deque;
            }

            public void Dispose()
            {
                if (_deque.Length > 0)
                {
                    ArrayPool<int>.Shared.Return(_deque, false);
                    _deque = Array.Empty<int>();
                }
            }
        }

        private static void ApplySlidingMax1D(
            float[] src, float[] dst, int start, int length, int stride, int radius, SlidingMaxWork work)
        {
            if (length <= 0)
                return;

            if (radius <= 0)
            {
                for (int i = 0; i < length; i++) dst[start + i * stride] = src[start + i * stride];
                return;
            }

            int window = Math.Min(length, radius * 2 + 1);
            if (window >= length)
            {
                for (int i = 0; i < length; i++)
                {
                    int s = Math.Max(0, i - radius);
                    int e = Math.Min(length - 1, i + radius);
                    dst[start + i * stride] = MaxRange(src, start, stride, s, e);
                }
                return;
            }

            int[] deque = work.RentDeque(length);
            int head = 0, tail = 0;

            for (int i = 0; i < radius; i++)
            {
                int e = Math.Min(length - 1, i + radius);
                dst[start + i * stride] = MaxRange(src, start, stride, 0, e);
            }

            int interiorStart = radius;
            int interiorEnd = length - radius - 1;
            int leftBound = 0;
            int rightBound = window - 1;

            for (int idx = leftBound; idx <= rightBound; idx++)
            {
                float val = src[start + idx * stride];
                while (tail > head)
                {
                    int lastIdx = deque[tail - 1];
                    if (src[start + lastIdx * stride] >= val) break;
                    tail--;
                }
                deque[tail++] = idx;
            }

            for (int center = interiorStart; center <= interiorEnd; center++)
            {
                dst[start + center * stride] = src[start + deque[head] * stride];

                if (center == interiorEnd)
                    break;

                leftBound++;
                rightBound++;

                while (head < tail && deque[head] < leftBound) head++;

                float newVal = src[start + rightBound * stride];
                while (tail > head)
                {
                    int lastIdx = deque[tail - 1];
                    if (src[start + lastIdx * stride] >= newVal) break;
                    tail--;
                }
                deque[tail++] = rightBound;
            }

            for (int i = length - radius; i < length; i++)
            {
                int s = Math.Max(0, i - radius);
                dst[start + i * stride] = MaxRange(src, start, stride, s, length - 1);
            }
        }

        private static float MaxRange(float[] src, int start, int stride, int from, int to)
        {
            float max = float.MinValue;
            int idx = start + from * stride;
            for (int i = from; i <= to; i++, idx += stride)
            {
                float v = src[idx];
                if (v > max) max = v;
            }
            return max;
        }
        private static float[] ComputeVesselnessFrangiMultiScale(float[] img, int D, int H, int W, float[] sp,
                                                                float[] sigmas, float qClip, float beta, float c)
        {
            int[] dummy;
            return ComputeVesselnessFrangiMultiScale_WithIndex(
                img, D, H, W, sp, sigmas, qClip, beta, c,
                Bounds3D.Full(D, H, W), out dummy, null, null, null, null, null);
        }
        static float[] ComputeVesselnessFrangiMultiScale_WithIndex(
            float[] img, int D, int H, int W, float[] sp,
            float[] sigmas, float qClip, float beta, float c,
            Bounds3D bounds,
            out int[] bestIdx,
            float[]? gradX, float[]? gradY, float[]? gradZ, float[]? gradMag,
            byte[]? roiMaskLocal = null)
        {
            int total = img.Length;
            var roiBounds = bounds.HasMask ? bounds : Bounds3D.Full(D, H, W);
            var (bd, bh, bw) = BoundsShape(roiBounds);
            int roiCount = bd * bh * bw;
            if (roiCount <= 0)
            {
                bestIdx = new int[total];
                return new float[total];
            }

            var bestLocal = new float[roiCount];
            var bestIdxLocal = new int[roiCount];

            var roiSrc = new float[roiCount];
            CopyToSubvolume(img, D, H, W, roiBounds, roiSrc);

            float[]? Hxx = null, Hyy = null, Hzz = null, Hxy = null, Hxz = null, Hyz = null;
            bool writeGrad = gradX != null && gradY != null && gradZ != null && gradMag != null;
            bool gradLocal = writeGrad && gradX!.Length == roiCount;
            bool maskProvided = roiMaskLocal != null && roiMaskLocal.Length >= roiCount;
            var gradXArr = gradX;
            var gradYArr = gradY;
            var gradZArr = gradZ;
            var gradMagArr = gradMag;

            ProfilerLite.Prof? frangiProf = null;
            if (ProfilerLite.Enable) frangiProf = ProfilerLite.New("FrangiMS");

            var pool = ArrayPool<float>.Shared;
            float[] gaussian = pool.Rent(roiCount);
            float[] gaussTmp1 = pool.Rent(roiCount);
            float[] gaussTmp2 = pool.Rent(roiCount);
            float[] hessianScratch = pool.Rent(roiCount);
            var kernelCache = new Dictionary<float, float[]>(sigmas.Length);

            int planeStride = bh * bw;
            int rowStride = bw;
            int chunkSize = Math.Max(1, Math.Min(roiCount, Math.Max(rowStride * 8, planeStride)));
            var partitioner = Partitioner.Create(0, roiCount, chunkSize);

            try
            {
                frangiProf?.Mark("CopyToSubvolume");
                for (int k = 0; k < sigmas.Length; k++)
                {
                    float s = sigmas[k];
                    if (!kernelCache.TryGetValue(s, out var kernel))
                    {
                        kernel = MakeGaussKernel1D(s);
                        kernelCache[s] = kernel;
                    }

                    string sigmaTag = $"σ={s:F2}";
                    Gaussian3D_InPlace(roiSrc, bd, bh, bw, kernel, gaussTmp1, gaussTmp2, gaussian);
                    frangiProf?.Mark($"{sigmaTag} gaussian");
                    HessianComponentsFromSmoothed(
                        gaussian, bd, bh, bw, sp,
                        ref Hxx, ref Hyy, ref Hzz, ref Hxy, ref Hxz, ref Hyz,
                        hessianScratch);
                    frangiProf?.Mark($"{sigmaTag} hessian");

                    Parallel.ForEach(partitioner, range =>
                    {
                        for (int localIdx = range.Item1; localIdx < range.Item2; localIdx++)
                        {
                            if (maskProvided && roiMaskLocal![localIdx] == 0)
                                continue;

                            double a11 = Hxx![localIdx], a22 = Hyy![localIdx], a33 = Hzz![localIdx];
                            double a12 = Hxy![localIdx], a13 = Hxz![localIdx], a23 = Hyz![localIdx];

                            double I1 = a11 + a22 + a33;
                            double I2 = a11 * a22 + a22 * a33 + a33 * a11 - a12 * a12 - a13 * a13 - a23 * a23;
                            double A = Math.Abs(I1) + 1e-6;
                            double Ra = Math.Abs(I2) / (A * A);
                            double S2 = I1 * I1 - 3 * I2; if (S2 < 0) S2 = 0;
                            double S = Math.Sqrt(S2);
                            double V = Math.Exp(-(Ra * Ra) / (2 * beta * beta)) * (1 - Math.Exp(-(S * S) / (2 * c * c)));

                            if (V <= bestLocal[localIdx])
                                continue;

                            bestLocal[localIdx] = (float)V;
                            bestIdxLocal[localIdx] = k;

                            if (!writeGrad)
                                continue;

                            int lz = localIdx / planeStride;
                            int rem = localIdx - lz * planeStride;
                            int ly = rem / rowStride;
                            int lx = rem - ly * rowStride;

                            int gradIndex;
                            if (gradLocal)
                            {
                                gradIndex = localIdx;
                            }
                            else
                            {
                                int globalZ = roiBounds.Z0 + lz;
                                int globalY = roiBounds.Y0 + ly;
                                int globalX = roiBounds.X0 + lx;
                                gradIndex = (globalZ * H + globalY) * W + globalX;
                            }

                            int lzOffset = lz * planeStride;
                            int rowOffset = lzOffset + ly * rowStride;

                            int xm = (lx > 0) ? lx - 1 : lx;
                            int xp = (lx < rowStride - 1) ? lx + 1 : lx;
                            int ym = (ly > 0) ? ly - 1 : ly;
                            int yp = (ly < bh - 1) ? ly + 1 : ly;
                            int zm = (lz > 0) ? lz - 1 : lz;
                            int zp = (lz < bd - 1) ? lz + 1 : lz;

                            float xm1 = gaussian[rowOffset + xm];
                            float xp1 = gaussian[rowOffset + xp];
                            float ym1 = gaussian[lzOffset + ym * rowStride + lx];
                            float yp1 = gaussian[lzOffset + yp * rowStride + lx];
                            float zm1 = gaussian[(zm * bh + ly) * rowStride + lx];
                            float zp1 = gaussian[(zp * bh + ly) * rowStride + lx];

                            float gxVal = (xp1 - xm1) / Math.Max(1e-6f, 2 * sp[0]);
                            float gyVal = (yp1 - ym1) / Math.Max(1e-6f, 2 * sp[1]);
                            float gzVal = (zp1 - zm1) / Math.Max(1e-6f, 2 * sp[2]);
                            float mag = (float)Math.Sqrt(gxVal * gxVal + gyVal * gyVal + gzVal * gzVal);

                            gradXArr![gradIndex] = gxVal;
                            gradYArr![gradIndex] = gyVal;
                            gradZArr![gradIndex] = gzVal;
                            gradMagArr![gradIndex] = mag;

                            if (!gradLocal && mag > 1e-6f)
                            {
                                gradXArr[gradIndex] /= mag;
                                gradYArr[gradIndex] /= mag;
                                gradZArr[gradIndex] /= mag;
                            }
                        }
                    });
                    frangiProf?.Mark($"{sigmaTag} voxels");
                }
            }
            finally
            {
                frangiProf?.Dispose();
                pool.Return(gaussian, clearArray: false);
                pool.Return(gaussTmp1, clearArray: false);
                pool.Return(gaussTmp2, clearArray: false);
                pool.Return(hessianScratch, clearArray: false);
            }

            var clippedLocal = ClipQuantile(bestLocal, qClip);

            if (!bounds.HasMask)
            {
                bestIdx = bestIdxLocal;
                return clippedLocal;
            }

            var bestGlobal = new float[total];
            ScatterSubvolume(clippedLocal, roiBounds, D, H, W, bestGlobal);

            var bestIdxGlobal = new int[total];
            ScatterSubvolume(bestIdxLocal, roiBounds, D, H, W, bestIdxGlobal);
            bestIdx = bestIdxGlobal;

            return bestGlobal;
        }
        private static float[] Hessian(float[] img, int D, int H, int W, float[] sp, float sigma, int axisA, int axisB)
        {
            var g = Gaussian3D(img, D, H, W, sigma);
            float h = (axisA == 0 ? sp[2] : axisA == 1 ? sp[1] : sp[0]);
            if (axisA == axisB)
            {
                return SecondDiff(g, D, H, W, sp, axisA);
            }
            else
            {

                var dg = FirstDiff(g, D, H, W, sp, axisB);
                return FirstDiff(dg, D, H, W, sp, axisA);
            }
        }
        static void HessianComponentsFromSmoothed(
            float[] g, int D, int H, int W, float[] sp,
            ref float[] Hxx, ref float[] Hyy, ref float[] Hzz,
            ref float[] Hxy, ref float[] Hxz, ref float[] Hyz,
            float[]? scratch = null)
        {
            int N = g.Length;

            if (Hxx == null || Hxx.Length != N) Hxx = new float[N];
            if (Hyy == null || Hyy.Length != N) Hyy = new float[N];
            if (Hzz == null || Hzz.Length != N) Hzz = new float[N];
            if (Hxy == null || Hxy.Length != N) Hxy = new float[N];
            if (Hxz == null || Hxz.Length != N) Hxz = new float[N];
            if (Hyz == null || Hyz.Length != N) Hyz = new float[N];

            SecondDiff_InPlace(g, Hxx, D, H, W, sp, /*axis=*/2);
            SecondDiff_InPlace(g, Hyy, D, H, W, sp, /*axis=*/1);
            SecondDiff_InPlace(g, Hzz, D, H, W, sp, /*axis=*/0);

            var pool = ArrayPool<float>.Shared;
            bool gradXFromScratch = scratch != null && scratch.Length >= N;
            float[] gradX = gradXFromScratch ? scratch! : pool.Rent(N);
            float[] gradY = pool.Rent(N);
            float[] gradZ = pool.Rent(N);
            try
            {
                FirstDiff_InPlace(g, gradX, D, H, W, sp, /*axis=*/2);
                FirstDiff_InPlace(g, gradY, D, H, W, sp, /*axis=*/1);
                FirstDiff_InPlace(g, gradZ, D, H, W, sp, /*axis=*/0);

                // Hxy
                FirstDiff_InPlace(gradY, Hxy, D, H, W, sp, /*axis=*/2);

                // Hxz
                FirstDiff_InPlace(gradZ, Hxz, D, H, W, sp, /*axis=*/2);

                // Hyz
                FirstDiff_InPlace(gradZ, Hyz, D, H, W, sp, /*axis=*/1);
            }
            finally
            {
                if (!gradXFromScratch)
                    pool.Return(gradX, clearArray: false);
                pool.Return(gradY, clearArray: false);
                pool.Return(gradZ, clearArray: false);
            }
        }

        private static void FirstDiff_InPlace(float[] a, float[] dst, int D, int H, int W, float[] sp, int axis)
        {
            if (axis == 2) // x
            {
                double inv = 1.0 / Math.Max(1e-6f, 2 * sp[0]);
                int lines = D * H;
                Parallel.For(0, lines, line =>
                {
                    int z = line / H;
                    int y = line % H;
                    int baseIdx = (z * H + y) * W;
                    for (int x = 0; x < W; x++)
                    {
                        int xm1 = Math.Max(0, x - 1);
                        int xp1 = Math.Min(W - 1, x + 1);
                        dst[baseIdx + x] = (float)((a[baseIdx + xp1] - a[baseIdx + xm1]) * inv);
                    }
                });
            }
            else if (axis == 1) // y
            {
                double inv = 1.0 / Math.Max(1e-6f, 2 * sp[1]);
                int lines = D * W;
                Parallel.For(0, lines, line =>
                {
                    int z = line / W;
                    int x = line % W;
                    int zOffset = z * H * W;
                    for (int y = 0; y < H; y++)
                    {
                        int ym1 = Math.Max(0, y - 1);
                        int yp1 = Math.Min(H - 1, y + 1);
                        dst[zOffset + y * W + x] = (float)((a[zOffset + yp1 * W + x] - a[zOffset + ym1 * W + x]) * inv);
                    }
                });
            }
            else // z
            {
                double inv = 1.0 / Math.Max(1e-6f, 2 * sp[2]);
                int lines = H * W;
                Parallel.For(0, lines, line =>
                {
                    int y = line / W;
                    int x = line % W;
                    for (int z = 0; z < D; z++)
                    {
                        int zm1 = Math.Max(0, z - 1);
                        int zp1 = Math.Min(D - 1, z + 1);
                        dst[(z * H + y) * W + x] = (float)((a[(zp1 * H + y) * W + x] - a[(zm1 * H + y) * W + x]) * inv);
                    }
                });
            }
        }

        private static void SecondDiff_InPlace(float[] a, float[] dst, int D, int H, int W, float[] sp, int axis)
        {
            if (axis == 2) // x
            {
                double scale = 1.0 / (Math.Max(1e-6f, sp[0]) * Math.Max(1e-6f, sp[0]));
                int lines = D * H;
                Parallel.For(0, lines, line =>
                {
                    int z = line / H;
                    int y = line % H;
                    int baseIdx = (z * H + y) * W;
                    for (int x = 0; x < W; x++)
                    {
                        float c = a[baseIdx + x];
                        float xm1 = a[baseIdx + Math.Max(0, x - 1)];
                        float xp1 = a[baseIdx + Math.Min(W - 1, x + 1)];
                        dst[baseIdx + x] = (float)((xp1 - 2 * c + xm1) * scale);
                    }
                });
            }
            else if (axis == 1) // y
            {
                double scale = 1.0 / (Math.Max(1e-6f, sp[1]) * Math.Max(1e-6f, sp[1]));
                int lines = D * W;
                Parallel.For(0, lines, line =>
                {
                    int z = line / W;
                    int x = line % W;
                    int zOffset = z * H * W;
                    for (int y = 0; y < H; y++)
                    {
                        int idx = zOffset + y * W + x;
                        float c = a[idx];
                        float ym1 = a[zOffset + Math.Max(0, y - 1) * W + x];
                        float yp1 = a[zOffset + Math.Min(H - 1, y + 1) * W + x];
                        dst[idx] = (float)((yp1 - 2 * c + ym1) * scale);
                    }
                });
            }
            else // z
            {
                double scale = 1.0 / (Math.Max(1e-6f, sp[2]) * Math.Max(1e-6f, sp[2]));
                int lines = H * W;
                Parallel.For(0, lines, line =>
                {
                    int y = line / W;
                    int x = line % W;
                    for (int z = 0; z < D; z++)
                    {
                        int idx = (z * H + y) * W + x;
                        float c = a[idx];
                        float zm1 = a[(Math.Max(0, z - 1) * H + y) * W + x];
                        float zp1 = a[(Math.Min(D - 1, z + 1) * H + y) * W + x];
                        dst[idx] = (float)((zp1 - 2 * c + zm1) * scale);
                    }
                });
            }
        }

        private static float[] FirstDiff(float[] a, int D, int H, int W, float[] sp, int axis)
        {
            var outv = new float[a.Length];
            FirstDiff_InPlace(a, outv, D, H, W, sp, axis);
            return outv;
        }
        private static float[] SecondDiff(float[] a, int D, int H, int W, float[] sp, int axis)
        {
            var outv = new float[a.Length];
            SecondDiff_InPlace(a, outv, D, H, W, sp, axis);
            return outv;
        }

        // ----------------- GraphCut -----------------
        private sealed class Unary
        {
            public int[] CapS;
            public int[] CapT;
            public sbyte[] Hard;
            public int N => CapS?.Length ?? 0;
        }

        private static Unary BuildUnary(float[] prob, Roi roi, int D, int H, int W, float temp)
        {
            const float eps = 1e-6f;
            int N = roi.N;
            var capS = new int[N];
            var capT = new int[N];
            var hardLocal = new sbyte[N];

            for (int n = 0; n < N; n++)
            {
                int gi = roi.GIndex[n];
                float p = Math.Clamp(prob[gi], eps, 1f - eps);
                if (Math.Abs(temp - 1f) > 1e-6f) p = (float)Math.Pow(p, 1.0f / temp); // T=0.8
                float Dfg = -MathF.Log(p);
                float Dbg = -MathF.Log(1f - p);
                capS[n] = (int)Math.Round(Dfg * 1000.0);
                capT[n] = (int)Math.Round(Dbg * 1000.0);
                hardLocal[n] = roi.Hard[gi];
            }
            return new Unary { CapS = capS, CapT = capT, Hard = hardLocal };
        }

        private static (int[] U, int[] V, int[] Ww) BuildPairwise_Py(
            Roi roi, Features feat, (float[] tx, float[] ty, float[] tz) dir,
            int D, int H, int W, float[] sp,
            int neighborhood, float k_diag, float lambda,
            float sigma_x, float sigma_I, float alpha_dir, float alpha_E, float alpha_V)
        {
            int plane = H * W;
            float sx = sp[0], sy = sp[1], sz = sp[2];
            var nb = NeighborhoodOffsets(neighborhood);
            var offsets = BuildOffsetInfo(nb, plane, W, sx, sy, sz);
            float invTwoSigmaXSq = 1f / Math.Max(1e-6f, 2f * sigma_x * sigma_x);
            float invTwoSigmaISq = 1f / Math.Max(1e-6f, 2f * sigma_I * sigma_I);

            var partitions = Partitioner.Create(0, roi.N, Math.Max(1, roi.N / Math.Max(1, Environment.ProcessorCount * 4)));
            var bag = new ConcurrentBag<EdgeBuffer>();

            Parallel.ForEach(partitions, range =>
            {
                int chunk = Math.Max(1, range.Item2 - range.Item1);
                var local = new EdgeBuffer(Math.Max(64, chunk * offsets.Length));
                for (int idx = range.Item1; idx < range.Item2; idx++)
                {
                    int gi = roi.GIndex[idx];
                    int z = gi / plane;
                    int y = (gi - z * plane) / W;
                    int x = gi % W;

                    foreach (var off in offsets)
                    {
                        int nz = z + off.dz, ny = y + off.dy, nx = x + off.dx;
                        if (nz < 0 || ny < 0 || nx < 0 || nz >= D || ny >= H || nx >= W)
                            continue;

                        int gj = gi + off.delta;
                        int b = roi.NodeId[gj];
                        if (b < 0 || b <= idx) continue;

                        float gsp = MathF.Exp(-off.dist2 * invTwoSigmaXSq);

                        double dI = feat.INorm[gi] - feat.INorm[gj];
                        double gI = Math.Exp(-(dI * dI) * invTwoSigmaISq);

                        float dot0 = MathF.Abs(off.ux * feat.Gx[gi] + off.uy * feat.Gy[gi] + off.uz * feat.Gz[gi]);
                        float dot1 = MathF.Abs(off.ux * feat.Gx[gj] + off.uy * feat.Gy[gj] + off.uz * feat.Gz[gj]);
                        float cross = 0.5f * (dot0 + dot1);

                        float Em = 0.5f * (feat.ENorm[gi] + feat.ENorm[gj]);
                        const float POW = 1.5f;
                        double phiE = Math.Exp(-alpha_E * Em * Math.Pow(cross, POW));

                        double dirDot = Math.Abs(off.ux * dir.tx[gi] + off.uy * dir.ty[gi] + off.uz * dir.tz[gi]);
                        double phiD = 1.0 + alpha_dir * dirDot;

                        double vmean = (feat.VNorm != null) ? 0.5 * (feat.VNorm[gi] + feat.VNorm[gj]) : 0.0;
                        double phiV = 1.0 + alpha_V * vmean;

                        float baseW = off.manhattan == 2 ? k_diag : 1f;
                        float wf = (float)(baseW * gsp * gI * phiE * phiD * phiV);
                        if (wf <= 0f) wf = 1e-6f;

                        local.Add(idx, b, wf);
                    }
                }
                if (local.Count > 0) bag.Add(local);
            });

            var buffers = bag.ToArray();
            int totalEdges = 0;
            for (int i = 0; i < buffers.Length; i++) totalEdges += buffers[i].Count;
            if (totalEdges == 0) return (Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());

            var U = new int[totalEdges];
            var V = new int[totalEdges];
            var Wf = new float[totalEdges];
            int cursor = 0;
            foreach (var buf in buffers)
            {
                buf.CopyTo(U, V, Wf, ref cursor);
            }

            float capWF = ClipWeightsInPlace(Wf, 0.95);
            if (capWF > 0)
            {
                for (int i = 0; i < Wf.Length; i++)
                    if (Wf[i] > capWF) Wf[i] = capWF;
            }

            double sum = 0;
            for (int i = 0; i < Wf.Length; i++) sum += Wf[i];
            double mean = sum / Math.Max(1, Wf.Length);
            if (mean < 1e-8) mean = 1e-8;
            for (int i = 0; i < Wf.Length; i++) Wf[i] = (float)(Wf[i] / mean);

            const double SCALE_PAIR = 7000.0;
            var Ww = new int[Wf.Length];
            for (int i = 0; i < Wf.Length; i++)
            {
                double v = lambda * SCALE_PAIR * Wf[i];
                if (v < 1.0) v = 1.0;
                if (v > int.MaxValue) v = int.MaxValue;
                Ww[i] = (int)Math.Round(v);
            }

            return (U, V, Ww);
        }

        private sealed class EdgeBuffer
        {
            public readonly List<int> U;
            public readonly List<int> V;
            public readonly List<float> W;

            public int Count => W.Count;

            public EdgeBuffer(int capacity)
            {
                U = new List<int>(capacity);
                V = new List<int>(capacity);
                W = new List<float>(capacity);
            }

            public void Add(int u, int v, float w)
            {
                U.Add(u);
                V.Add(v);
                W.Add(w);
            }

            public void CopyTo(int[] uDest, int[] vDest, float[] wDest, ref int cursor)
            {
                U.CopyTo(uDest, cursor);
                V.CopyTo(vDest, cursor);
                W.CopyTo(wDest, cursor);
                cursor += W.Count;
            }
        }

        private readonly struct OffsetInfo
        {
            public readonly int dz, dy, dx;
            public readonly int delta;
            public readonly int manhattan;
            public readonly float dist2;
            public readonly float ux, uy, uz;

            public OffsetInfo(int dz, int dy, int dx, int delta, int manhattan, float dist2, float ux, float uy, float uz)
            {
                this.dz = dz;
                this.dy = dy;
                this.dx = dx;
                this.delta = delta;
                this.manhattan = manhattan;
                this.dist2 = dist2;
                this.ux = ux;
                this.uy = uy;
                this.uz = uz;
            }
        }

        private static OffsetInfo[] BuildOffsetInfo(Nb[] offsets, int plane, int width, float sx, float sy, float sz)
        {
            var infos = new OffsetInfo[offsets.Length];
            for (int i = 0; i < offsets.Length; i++)
            {
                var nb = offsets[i];
                float dxMm = nb.dx * sx;
                float dyMm = nb.dy * sy;
                float dzMm = nb.dz * sz;
                float dist2 = dxMm * dxMm + dyMm * dyMm + dzMm * dzMm;
                float norm = MathF.Sqrt(Math.Max(dist2, 1e-12f));
                float ux = dxMm / norm;
                float uy = dyMm / norm;
                float uz = dzMm / norm;
                int delta = nb.dz * plane + nb.dy * width + nb.dx;
                int manhattan = Math.Abs(nb.dx) + Math.Abs(nb.dy) + Math.Abs(nb.dz);
                infos[i] = new OffsetInfo(nb.dz, nb.dy, nb.dx, delta, manhattan, dist2, ux, uy, uz);
            }
            return infos;
        }

        private static float ClipWeightsInPlace(float[] weights, double q)
        {
            if (weights.Length == 0) return 0f;
            int k = (int)Math.Floor(Math.Max(0, Math.Min(weights.Length - 1, q * (weights.Length - 1))));
            var tmp = (float[])weights.Clone();
            return QuickSelect(tmp, 0, tmp.Length - 1, k);
        }

        private static float QuickSelect(float[] arr, int left, int right, int k)
        {
            while (true)
            {
                if (left == right) return arr[left];
                int pivotIndex = Partition(arr, left, right, (left + right) >> 1);
                if (k == pivotIndex) return arr[k];
                if (k < pivotIndex) right = pivotIndex - 1;
                else left = pivotIndex + 1;
            }
        }

        private static int Partition(float[] arr, int left, int right, int pivotIndex)
        {
            float pivotValue = arr[pivotIndex];
            (arr[pivotIndex], arr[right]) = (arr[right], arr[pivotIndex]);
            int storeIndex = left;
            for (int i = left; i < right; i++)
            {
                if (arr[i] < pivotValue)
                {
                    (arr[storeIndex], arr[i]) = (arr[i], arr[storeIndex]);
                    storeIndex++;
                }
            }
            (arr[right], arr[storeIndex]) = (arr[storeIndex], arr[right]);
            return storeIndex;
        }

        private readonly struct Nb { public readonly int dz, dy, dx; public readonly double dist; public Nb(int dz, int dy, int dx, double dist) { this.dz = dz; this.dy = dy; this.dx = dx; this.dist = dist; } }
        private static Nb[] NeighborhoodOffsets(int k)
        {
            var list = new List<Nb>(26);
            for (int dz = -1; dz <= 1; dz++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        int man = Math.Abs(dx) + Math.Abs(dy) + Math.Abs(dz);
                        if (k == 6 && man != 1) continue;
                        if (k == 18 && man == 3) continue;
                        double dist = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                        bool keep = (dx > 0) || (dx == 0 && dy > 0) || (dx == 0 && dy == 0 && dz > 0);
                        if (keep) list.Add(new Nb(dz, dy, dx, dist));
                    }
            return list.ToArray();
        }

        private static void ApplySignedDistancePriors(ref Unary u, Roi roi, byte[] m0, int D, int H, int W, float[] spMm,
            float priorScaleMm = 1.5f, float betaOut = 1.0f, float betaIn = 0.3f)
        {
            var d_in = roi.DistInside ?? EDTInside(m0, D, H, W, spMm);
            var d_out = roi.DistOutside;
            if (d_out == null)
            {
                var inv = new byte[m0.Length];
                for (int i = 0; i < inv.Length; i++) inv[i] = (byte)(m0[i] == 0 ? 1 : 0);
                d_out = EDTInside(inv, D, H, W, spMm);
                roi.DistOutside = d_out;
            }

            const double SCALE = 1000.0;
            double s = Math.Max(priorScaleMm, 1e-6);

            for (int idx = 0; idx < roi.NodeId.Length; idx++)
            {
                int nid = roi.NodeId[idx];
                if (nid < 0) continue;

                double sdist = (m0[idx] == 0) ? d_out[idx] : -d_in[idx];
                int addFg = (int)Math.Round(betaOut * Math.Max(0.0, sdist) / s * SCALE);
                int addBg = (int)Math.Round(betaIn * Math.Max(0.0, -sdist) / s * SCALE);

                long es = (long)u.CapS[nid] + addFg; if (es > int.MaxValue) es = int.MaxValue;
                long et = (long)u.CapT[nid] + addBg; if (et > int.MaxValue) et = int.MaxValue;
                u.CapS[nid] = (int)Math.Max(0, es);
                u.CapT[nid] = (int)Math.Max(0, et);
            }
        }

        private static byte[] SolveGraphCut(Unary u, int[] U, int[] V, int[] W)
        {
            var labels = new byte[u.N];
            using var g = new MaxflowBK.Graph(u.N, U.Length);
            for (int i = 0; i < u.N; i++)
            {
                int s = u.CapS[i], t = u.CapT[i];
                if (u.Hard != null)
                {
                    if (u.Hard[i] > 0) { s = int.MaxValue / 4; t = 0; }
                    else if (u.Hard[i] < 0) { s = 0; t = int.MaxValue / 4; }
                }
                g.AddTWeights(i, s, t);
            }
            for (int e = 0; e < U.Length; e++) g.AddEdge(U[e], V[e], W[e]);
            _ = g.Solve(labels);
            return labels;
        }

        private static byte[] LabelsToMask(byte[] labels, Roi roi, int D, int H, int W)
        {
            var bin = new byte[D * H * W];
            for (int idx = 0; idx < roi.NodeId.Length; idx++)
            {
                int nid = roi.NodeId[idx];
                if (nid >= 0) bin[idx] = labels[nid];
            }
            return bin;
        }

        // ----------------- Graph -----------------
        private static byte[] Skeletonize(byte[] bin, int D, int H, int W)
        {
            var work = (byte[])bin.Clone();
            var skel = new byte[bin.Length];
            bool any = true;
            while (any)
            {
                any = false;
                // erosion
                var er = (byte[])work.Clone();
                Erode6(er, D, H, W, 1);
                // opening
                var op = (byte[])er.Clone();
                Dilate6(op, D, H, W, 1);
                // diff
                for (int i = 0; i < work.Length; i++)
                {
                    byte diff = (byte)((er[i] != 0 && op[i] == 0) ? 1 : 0);
                    if (diff != 0) { skel[i] = 1; any = true; }
                }
                work = er;
                bool anyFG = false;
                for (int i = 0; i < work.Length; i++) { if (work[i] != 0) { anyFG = true; break; } }
                if (!anyFG) break;
            }
            return skel;
        }

        private sealed class Graph
        {
            public List<int> Nodes = new List<int>();        // global indices
            public Dictionary<int, List<int>> Adj = new Dictionary<int, List<int>>();
        }

        private static Graph BuildGraphFromSkeleton(byte[] skel, int D, int H, int W, float[] sp)
        {
            var g = new Graph();
            if (skel == null || skel.Length == 0) return g;

            int N = skel.Length;
            var bounds = ComputeMaskBounds(skel, D, H, W, pad: 0);
            if (!bounds.HasMask) return g;

            var nodes = new List<int>();
            for (int z = bounds.Z0; z <= bounds.Z1; z++)
            {
                int zHW = z * H * W;
                for (int y = bounds.Y0; y <= bounds.Y1; y++)
                {
                    int baseIdx = zHW + y * W + bounds.X0;
                    for (int x = bounds.X0; x <= bounds.X1; x++, baseIdx++)
                    {
                        if (baseIdx < 0 || baseIdx >= N) continue;
                        if (skel[baseIdx] != 0) nodes.Add(baseIdx);
                    }
                }
            }

            if (nodes.Count == 0) return g;

            g.Nodes = nodes;
            var nodeArray = nodes.ToArray();
            var adjacency = new List<int>[nodeArray.Length];

            Parallel.For(0, nodeArray.Length, idx =>
            {
                int i = nodeArray[idx];
                int z = i / (H * W);
                int y = (i - z * H * W) / W;
                int x = i % W;
                var local = new List<int>(6);
                foreach (var (nz, ny, nx) in Neigh6(z, y, x, D, H, W))
                {
                    int j = Lin(nz, ny, nx, H, W);
                    if (j != i && j >= 0 && j < N && skel[j] != 0)
                        local.Add(j);
                }
                adjacency[idx] = local;
            });

            for (int idx = 0; idx < nodeArray.Length; idx++)
            {
                g.Adj[nodeArray[idx]] = adjacency[idx];
            }
            return g;
        }
        private static (float[] tx, float[] ty, float[] tz) MakeDirField(Graph g, int D, int H, int W, int dilate = 2)
        {
            var tx = new float[D * H * W];
            var ty = new float[D * H * W];
            var tz = new float[D * H * W];
            foreach (var i in g.Nodes)
            {
                int z = i / (H * W); int y = (i - z * H * W) / W; int x = i % W;
                float vx = 0, vy = 0, vz = 0;
                foreach (var j in g.Adj[i])
                {
                    int zj = j / (H * W); int yj = (j - zj * H * W) / W; int xj = j % W;
                    vx += (xj - x); vy += (yj - y); vz += (zj - z);
                }
                float n = (float)Math.Sqrt(vx * vx + vy * vy + vz * vz);
                if (n > 1e-6f) { tx[i] = vx / n; ty[i] = vy / n; tz[i] = vz / n; }
            }
            if (dilate > 0)
            {
                var Txx = (float[])tx.Clone(); var Tyy = (float[])ty.Clone(); var Tzz = (float[])tz.Clone();
                for (int it = 0; it < dilate; it++)
                {
                    for (int z = 0; z < D; z++)
                        for (int y = 0; y < H; y++)
                            for (int x = 0; x < W; x++)
                            {
                                int i = (z * H + y) * W + x;
                                if (tx[i] == 0 && ty[i] == 0 && tz[i] == 0)
                                {
                                    float ax = 0, ay = 0, az = 0; int cnt = 0;
                                    foreach (var (nz, ny, nx) in Neigh6(z, y, x, D, H, W))
                                    {
                                        int j = Lin(nz, ny, nx, H, W);
                                        if (Txx[j] != 0 || Tyy[j] != 0 || Tzz[j] != 0) { ax += Txx[j]; ay += Tyy[j]; az += Tzz[j]; cnt++; }
                                    }
                                    if (cnt > 0)
                                    {
                                        float n = (float)Math.Sqrt(ax * ax + ay * ay + az * az);
                                        if (n > 1e-6f) { tx[i] = ax / n; ty[i] = ay / n; tz[i] = az / n; }
                                    }
                                }
                            }
                    Array.Copy(tx, Txx, tx.Length);
                    Array.Copy(ty, Tyy, ty.Length);
                    Array.Copy(tz, Tzz, tz.Length);
                }
            }
            return (tx, ty, tz);
        }

        private static void KeepTopKComponents(ref byte[] bin, int D, int H, int W, int K)
        {
            int N = bin.Length;
            var vis = new byte[N];
            var comps = new List<(int root, int size, List<int> vox)>();
            for (int i = 0; i < N; i++)
            {
                if (bin[i] == 0 || vis[i] != 0) continue;
                var q = new Queue<int>(); q.Enqueue(i); vis[i] = 1;
                var vox = new List<int>() { i }; int size = 1;
                while (q.Count > 0)
                {
                    int u = q.Dequeue();
                    int z = u / (H * W); int y = (u - z * H * W) / W; int x = u % W;
                    foreach (var (nz, ny, nx) in Neigh6(z, y, x, D, H, W))
                    {
                        int v = Lin(nz, ny, nx, H, W);
                        if (v >= 0 && v < N && bin[v] != 0 && vis[v] == 0) { vis[v] = 1; q.Enqueue(v); vox.Add(v); size++; }
                    }
                }
                comps.Add((i, size, vox));
            }
            comps.Sort((a, b) => b.size.CompareTo(a.size));
            var keep = new HashSet<int>();
            for (int i = 0; i < Math.Min(K, comps.Count); i++)
                foreach (var v in comps[i].vox) keep.Add(v);
            for (int i = 0; i < N; i++) if (!keep.Contains(i)) bin[i] = 0;
        }

        private static Graph KeepTopKGraphComponents(Graph g)
        {
            var vis = new HashSet<int>();
            var comps = new List<List<int>>();
            foreach (var s in g.Nodes)
            {
                if (vis.Contains(s)) continue;
                var q = new Queue<int>(); q.Enqueue(s); vis.Add(s);
                var vox = new List<int>() { s };
                while (q.Count > 0)
                {
                    var u = q.Dequeue();
                    foreach (var v in g.Adj[u])
                        if (!vis.Contains(v)) { vis.Add(v); q.Enqueue(v); vox.Add(v); }
                }
                comps.Add(vox);
            }
            if (comps.Count == 0) return g;
            comps.Sort((a, b) => b.Count.CompareTo(a.Count));
            var keep = new HashSet<int>(comps[0]);
            var g2 = new Graph();
            foreach (var i in keep) { g2.Nodes.Add(i); g2.Adj[i] = new List<int>(); }
            foreach (var i in keep) foreach (var j in g.Adj[i]) if (keep.Contains(j)) g2.Adj[i].Add(j);
            return g2;
        }

        // ---- ROI gate---
        private static void ApplyRoiGates(ref Roi roi, byte[] m0, float[] prob, float[] ENorm, float[] VNorm,
                                        float probGate, float edgeGate, float vGate)
        {
            int N = roi.NodeId.Length;
            var roiMask = new byte[N];
            for (int i = 0; i < N; i++) roiMask[i] = (byte)(roi.NodeId[i] >= 0 ? 1 : 0);

            var outside = new byte[N];
            for (int i = 0; i < N; i++) outside[i] = (byte)((roiMask[i] == 1 && m0[i] == 0) ? 1 : 0);

            var newMask = new byte[N];
            for (int i = 0; i < N; i++)
            {
                bool inM0 = (roiMask[i] == 1 && m0[i] == 1);
                bool isHardBG = roi.Hard != null && roi.Hard[i] < 0;
                bool pass = (prob[i] > probGate) || (ENorm[i] > edgeGate) || (VNorm[i] > vGate) || isHardBG;
                bool ext = (outside[i] == 1) && pass;
                newMask[i] = (byte)((inM0 || ext) ? 1 : 0);
            }
            RebuildNodeId(ref roi, newMask);
        }

        private static void RebuildNodeId(ref Roi roi, byte[] mask)
        {
            int n = mask.Length;
            var id = new int[n]; Array.Fill(id, -1);
            int nid = 0;
            for (int i = 0; i < n; i++) if (mask[i] != 0) id[i] = nid++;

            roi.NodeId = id;
            roi.N = nid;
            roi.GIndex = new int[nid];
            for (int gi = 0; gi < n; gi++) { int k = id[gi]; if (k >= 0) roi.GIndex[k] = gi; }

            roi.MaskNode = new byte[n];
            for (int i = 0; i < n; i++) roi.MaskNode[i] = mask[i];
        }

        private static void NormalizeLocalMaxIntoBuffer(float[] src, float[] dest, int D, int H, int W, int win, Bounds3D? bounds = null)
        {
            if (dest.Length < src.Length) throw new ArgumentException("Destination buffer too small", nameof(dest));
            Array.Clear(dest, 0, dest.Length);
            if (bounds.HasValue && bounds.Value.HasMask && !CoversAll(bounds.Value, D, H, W))
            {
                var b = bounds.Value;
                var (subD, subH, subW) = BoundsShape(b);
                if (subD <= 0 || subH <= 0 || subW <= 0) return;
                int subCount = subD * subH * subW;
                var pool = ArrayPool<float>.Shared;
                float[] subSrc = pool.Rent(subCount);
                float[] subDst = pool.Rent(subCount);
                try
                {
                    CopyToSubvolume(src, D, H, W, b, subSrc);
                    NormalizeLocalMaxFull(subSrc, subDst, subD, subH, subW, win);
                    ScatterSubvolume(subDst, b, D, H, W, dest);
                }
                finally
                {
                    pool.Return(subSrc, false);
                    pool.Return(subDst, false);
                }
                return;
            }

            NormalizeLocalMaxFull(src, dest, D, H, W, win);
        }

        private static void NormalizeLocalMaxFull(float[] src, float[] dest, int D, int H, int W, int win)
        {
            int N = src.Length;
            if (win <= 1 || N == 0)
            {
                for (int i = 0; i < N; i++)
                {
                    float denom = src[i] + 1e-6f;
                    dest[i] = Math.Clamp(src[i] / denom, 0f, 1f);
                }
                return;
            }

            var pool = ArrayPool<float>.Shared;
            float[] loc = pool.Rent(N);
            try
            {
                LocalMaxFilter(src, loc, D, H, W, win);
                Parallel.For(0, N, i =>
                {
                    dest[i] = Math.Clamp(src[i] / (loc[i] + 1e-6f), 0f, 1f);
                });
            }
            finally
            {
                pool.Return(loc, false);
            }
        }

        static float QuantileMasked(float[] a, byte[] mask, double q)
        {
            int n = a.Length;
            int m = 0;
            if (mask != null) { for (int i = 0; i < n; i++) if (mask[i] != 0) m++; } else { m = n; }

            if (m <= 0) 
            {
                var poolAll = ArrayPool<float>.Shared;
                float[] tmpAll = poolAll.Rent(n);
                try
                {
                    Array.Copy(a, tmpAll, n);
                    Array.Sort(tmpAll, 0, n);
                    int kAll = (int)Math.Floor(Math.Max(0, Math.Min(n - 1, q * (n - 1))));
                    return tmpAll[kAll];
                }
                finally { poolAll.Return(tmpAll, false); }
            }

            var pool = ArrayPool<float>.Shared;
            float[] tmp = pool.Rent(m);
            try
            {
                int t = 0;
                for (int i = 0; i < n; i++) if (mask[i] != 0) tmp[t++] = a[i];
                Array.Sort(tmp, 0, m);
                int k = (int)Math.Floor(Math.Max(0, Math.Min(m - 1, q * (m - 1))));
                return tmp[k];
            }
            finally { pool.Return(tmp, false); }
        }


        private static byte[] DilateMask(byte[] m, int D, int H, int W, int r) {
            var a = (byte[])m.Clone();
            Dilate6(a, D, H, W, Math.Max(0, r));
            return a;
        }

        private static (float[] tx, float[] ty, float[] tz) MakeDirFieldMasked(
            Graph g, int D, int H, int W, byte[] assignMask)
        {
            var (tx, ty, tz) = MakeDirField(g, D, H, W, dilate: 0);
            int N = D * H * W;
            for (int i = 0; i < N; i++) {
                if (assignMask[i] == 0) { tx[i] = 0; ty[i] = 0; tz[i] = 0; }
            }
            return (tx, ty, tz);
        }

        private static void KeepOnlyComponentsTouchingAnchor(ref byte[] bin, byte[] M0, byte[] skel, int D, int H, int W)
        {
            var anchor = (byte[])M0.Clone();
            var skelDil = (byte[])skel.Clone(); Dilate6(skelDil, D, H, W, 1);
            for (int i = 0; i < anchor.Length; i++) anchor[i] = (byte)((anchor[i] != 0 || skelDil[i] != 0) ? 1 : 0);

            int N = bin.Length;
            var vis = new byte[N];
            var keep = new HashSet<int>();
            for (int i = 0; i < N; i++) {
                if (bin[i] == 0 || vis[i] != 0) continue;
                var q = new Queue<int>(); var vox = new List<int>(); bool touch = false;
                q.Enqueue(i); vis[i] = 1; vox.Add(i); if (anchor[i] != 0) touch = true;
                while (q.Count > 0) {
                    int u = q.Dequeue();
                    int z = u / (H * W); int y = (u - z * H * W) / W; int x = u % W;
                    foreach (var (nz, ny, nx) in Neigh6(z, y, x, D, H, W)) {
                        int v = (nz * H + ny) * W + nx;
                        if (v>=0 && v<N && bin[v]!=0 && vis[v]==0) {
                            vis[v]=1; q.Enqueue(v); vox.Add(v); if (anchor[v]!=0) touch=true;
                        }
                    }
                }
                if (touch) foreach (var v in vox) keep.Add(v);
            }
            for (int i = 0; i < N; i++) bin[i] = (byte)(keep.Contains(i) ? 1 : 0);
        }

        private static void RemoveSmallComponents(ref byte[] bin, int D, int H, int W, int minVox = 50)
        {
            int N = bin.Length;
            var vis = new byte[N];
            var drop = new List<int>();
            for (int i = 0; i < N; i++)
            {
                if (bin[i] == 0 || vis[i] != 0) continue;
                var q = new Queue<int>(); q.Enqueue(i); vis[i] = 1;
                var vox = new List<int> { i };
                while (q.Count > 0)
                {
                    int u = q.Dequeue();
                    int z = u / (H * W); int y = (u - z * H * W) / W; int x = u % W;
                    foreach (var (nz, ny, nx) in Neigh6(z, y, x, D, H, W))
                    {
                        int v = (nz * H + ny) * W + nx;
                        if (v >= 0 && v < N && bin[v] != 0 && vis[v] == 0) { vis[v] = 1; q.Enqueue(v); vox.Add(v); }
                    }
                }
                if (vox.Count < Math.Max(1, minVox)) drop.AddRange(vox);
            }
            foreach (var v in drop) bin[v] = 0;
        }

        private static (float[] tx, float[] ty, float[] tz) MakeDirFieldPhysMasked(
            Graph g, int D, int H, int W, float[] spXYZ, byte[] assignMask)
        {
            var tx = new float[D * H * W];
            var ty = new float[D * H * W];
            var tz = new float[D * H * W];

            float sx = spXYZ[0], sy = spXYZ[1], sz = spXYZ[2];

            foreach (var i in g.Nodes)
            {
                int z = i / (H * W); int y = (i - z * H * W) / W; int x = i % W;
                double vx = 0, vy = 0, vz = 0;
                foreach (var j in g.Adj[i])
                {
                    int zj = j / (H * W); int yj = (j - zj * H * W) / W; int xj = j % W;
                    vx += (xj - x) * sx;
                    vy += (yj - y) * sy;
                    vz += (zj - z) * sz;
                }
                double n = Math.Sqrt(vx * vx + vy * vy + vz * vz);
                if (n > 1e-9) { tx[i] = (float)(vx / n); ty[i] = (float)(vy / n); tz[i] = (float)(vz / n); }
            }

            // assignMask
            int N = D * H * W;
            for (int i = 0; i < N; i++)
                if (assignMask[i] == 0) { tx[i] = 0; ty[i] = 0; tz[i] = 0; }

            return (tx, ty, tz);
        }

        private static byte[] PostClean(byte[] bin, int D, int H, int W, float[] sp,
                                        float minRadiusMm, int smoothRadiusVox)
        {
            int N = bin.Length;
            if (smoothRadiusVox <= 0 || N == 0) return bin;

            int target = 0; for (int i = 0; i < N; i++) if (bin[i] != 0) target++;
            if (target == 0 || target == N) return bin; 

            var f = new float[N];
            for (int i = 0; i < N; i++) f[i] = (bin[i] != 0) ? 1f : 0f;
            var s = Gaussian3D(f, D, H, W, Math.Max(0.5f, smoothRadiusVox)); // separable

            var idx = new int[N]; for (int i = 0; i < N; i++) idx[i] = i;
            Array.Sort(idx, (a, b) => s[b].CompareTo(s[a]));
            var outBin = new byte[N];
            int keep = Math.Min(target, N);
            for (int k = 0; k < keep; k++) outBin[idx[k]] = 1;

            return outBin;
        }

        private static (float[] tx, float[] ty, float[] tz) MakeDirFieldNearestPhys(
            Graph g, int D, int H, int W, float[] spXYZ, int bandRadiusVox)
        {
            int N = D * H * W;
            float sx = spXYZ[0], sy = spXYZ[1], sz = spXYZ[2];

            var skelIdx = g.Nodes.ToArray();
            int M = skelIdx.Length;
            if (M == 0) return (new float[N], new float[N], new float[N]);

            var P = new (float x, float y, float z)[M];
            var T = new (float x, float y, float z)[M];

            for (int k = 0; k < M; k++)
            {
                int i = skelIdx[k];
                int z = i / (H * W);
                int y = (i - z * H * W) / W;
                int x = i % W;

                float px = x * sx, py = y * sy, pz = z * sz;
                P[k] = (px, py, pz);

                double vx = 0, vy = 0, vz = 0;
                foreach (var j in g.Adj[i])
                {
                    int zj = j / (H * W);
                    int yj = (j - zj * H * W) / W;
                    int xj = j % W;
                    vx += (xj - x) * sx;
                    vy += (yj - y) * sy;
                    vz += (zj - z) * sz;
                }
                double n = Math.Sqrt(vx * vx + vy * vy + vz * vz);
                if (n > 1e-12) T[k] = ((float)(vx / n), (float)(vy / n), (float)(vz / n));
                else           T[k] = (0f, 0f, 0f);
            }

            var skelMask = new byte[N];
            for (int k = 0; k < M; k++) skelMask[skelIdx[k]] = 1;
            if (bandRadiusVox > 0) Dilate6(skelMask, D, H, W, bandRadiusVox);

                        var tx = new float[N]; var ty = new float[N]; var tz = new float[N];
            var grid = new SpatialHash3D(cell: Math.Max(Math.Max(sx, sy), sz) * 2.0f); 
            for (int k = 0; k < M; k++) grid.Insert(P[k].x, P[k].y, P[k].z, k);

            var band = new List<int>();
            for (int idx = 0; idx < N; idx++) if (skelMask[idx] != 0) band.Add(idx);
            var bandIdx = band.ToArray();
            var work = Partitioner.Create(0, bandIdx.Length, Math.Max(1, bandIdx.Length / Math.Max(1, Environment.ProcessorCount * 4)));
            Parallel.ForEach(work, range =>
            {
                for (int bi = range.Item1; bi < range.Item2; bi++)
                {
                    int idx = bandIdx[bi];
                    int z = idx / (H * W);
                    int y = (idx - z * H * W) / W;
                    int x = idx % W;
                    float qx = x * sx, qy = y * sy, qz = z * sz;
                    int nn = grid.Nearest(qx, qy, qz, P, sx, sy, sz);
                    if (nn >= 0)
                    {
                        tx[idx] = T[nn].x;
                        ty[idx] = T[nn].y;
                        tz[idx] = T[nn].z;
                    }
                }
            });
            return (tx, ty, tz);
        }

        private sealed class SpatialHash3D
        {
            private readonly float cell;
            private readonly Dictionary<(int ix,int iy,int iz), List<int>> buckets = new();

            public SpatialHash3D(float cell) { this.cell = Math.Max(1e-6f, cell); }

            private (int,int,int) Key(float x, float y, float z)
            {
                int ix = (int)Math.Floor(x / cell);
                int iy = (int)Math.Floor(y / cell);
                int iz = (int)Math.Floor(z / cell);
                return (ix, iy, iz);
            }

            public void Insert(float x, float y, float z, int id)
            {
                var k = Key(x, y, z);
                if (!buckets.TryGetValue(k, out var list)) { list = new List<int>(); buckets[k] = list; }
                list.Add(id);
            }

            public int Nearest(float qx, float qy, float qz, (float x,float y,float z)[] P, float sx, float sy, float sz)
            {
                var k0 = Key(qx, qy, qz);
                const int RMAX = 6;
                int bestId = -1; double bestD2 = double.PositiveInfinity;

                for (int r = 0; r <= RMAX; r++)
                {
                    bool hit = false;
                    for (int dz = -r; dz <= r; dz++)
                    for (int dy = -r; dy <= r; dy++)
                    for (int dx = -r; dx <= r; dx++)
                    {
                        var k = (k0.Item1 + dx, k0.Item2 + dy, k0.Item3 + dz);
                        if (!buckets.TryGetValue(k, out var list)) continue;
                        foreach (var id in list)
                        {
                            var p = P[id];
                            double dxp = (qx - p.x), dyp = (qy - p.y), dzp = (qz - p.z);
                            double d2 = dxp * dxp + dyp * dyp + dzp * dzp;
                            if (d2 < bestD2) { bestD2 = d2; bestId = id; hit = true; }
                        }
                    }
                    if (hit) return bestId;
                }
                for (int id = 0; id < P.Length; id++)
                {
                    var p = P[id];
                    double dxp = (qx - p.x), dyp = (qy - p.y), dzp = (qz - p.z);
                    double d2 = dxp * dxp + dyp * dyp + dzp * dzp;
                    if (d2 < bestD2) { bestD2 = d2; bestId = id; }
                }
                return bestId;
            }
        }

        // ==== ITK BinaryThinningImageFilter3D
        private static byte[] Skeletonize_ITKLike(byte[] bin0, int D, int H, int W)
        {
            var bin = (byte[])bin0.Clone();
            int N = bin.Length;
            if (N == 0) return bin;

            static IEnumerable<(int dz,int dy,int dx)> Neigh6Dirs()
            {
                yield return ( 0, 0,-1);
                yield return ( 0, 0, 1);
                yield return ( 0,-1, 0);
                yield return ( 0, 1, 0);
                yield return (-1, 0, 0);
                yield return ( 1, 0, 0);
            }
            var N6 = Neigh6Dirs().ToArray();

            static IEnumerable<(int dz,int dy,int dx)> Neigh26Dirs()
            {
                for (int dz=-1; dz<=1; dz++)
                    for (int dy=-1; dy<=1; dy++)
                        for (int dx=-1; dx<=1; dx++)
                        {
                            if (dx==0 && dy==0 && dz==0) continue;
                            yield return (dz,dy,dx);
                        }
            }
            var N26 = Neigh26Dirs().ToArray();

            int LinLocal(int z,int y,int x) => (z*H + y)*W + x;

            bool IsEndPoint(int z,int y,int x)
            {
                int deg = 0;
                foreach (var (dz,dy,dx) in N6)
                {
                    int zz=z+dz, yy=y+dy, xx=x+dx;
                    if (zz<0||yy<0||xx<0||zz>=D||yy>=H||xx>=W) continue;
                    if (bin[LinLocal(zz,yy,xx)]!=0) deg++;
                    if (deg>=2) break;
                }
                return deg<=1;
            }

            bool IsSimplePoint(int z,int y,int x)
            {
                int fgComp = 0;
                var vis = new bool[27]; // 3x3x3 
                int CenterIdx(int zz,int yy,int xx) => ((zz-(z-1))*3 + (yy-(y-1)))*3 + (xx-(x-1));

                bool IsLocalFG(int zz,int yy,int xx) =>
                    !(zz==z && yy==y && xx==x) &&
                    zz>=z-1 && zz<=z+1 && yy>=y-1 && yy<=y+1 && xx>=x-1 && xx<=x+1 &&
                    zz>=0 && yy>=0 && xx>=0 && zz<D && yy<H && xx<W &&
                    bin[LinLocal(zz,yy,xx)]!=0;

                void DFS_FG6(int sz,int sy,int sx)
                {
                    var st = new Stack<(int,int,int)>();
                    st.Push((sz,sy,sx)); vis[CenterIdx(sz,sy,sx)] = true;
                    while (st.Count>0)
                    {
                        var (cz,cy,cx)=st.Pop();
                        foreach (var (dz,dy,dx) in N6)
                        {
                            int nz=cz+dz, ny=cy+dy, nx=cx+dx;
                            if (!IsLocalFG(nz,ny,nx)) continue;
                            int id=CenterIdx(nz,ny,nx);
                            if (vis[id]) continue;
                            vis[id]=true; st.Push((nz,ny,nx));
                        }
                    }
                }

                Array.Fill(vis,false);
                for (int zz=z-1; zz<=z+1; zz++)
                for (int yy=y-1; yy<=y+1; yy++)
                for (int xx=x-1; xx<=x+1; xx++)
                {
                    if (!IsLocalFG(zz,yy,xx)) continue;
                    int id = CenterIdx(zz,yy,xx);
                    if (vis[id]) continue;
                    fgComp++;
                    if (fgComp>1) break;
                    DFS_FG6(zz,yy,xx);
                }
                if (fgComp>1) return false;

                bool IsLocalBG(int zz,int yy,int xx)
                {
                    if (!(zz>=z-1 && zz<=z+1 && yy>=y-1 && yy<=y+1 && xx>=x-1 && xx<=x+1)) return false;
                    if (zz<0||yy<0||xx<0||zz>=D||yy>=H||xx>=W) return false;
                    if (zz==z && yy==y && xx==x) return true;
                    return bin[LinLocal(zz,yy,xx)]==0;
                }

                int bgComp = 0;
                Array.Fill(vis,false);
                void DFS_BG26(int sz,int sy,int sx)
                {
                    var st = new Stack<(int,int,int)>();
                    st.Push((sz,sy,sx)); vis[CenterIdx(sz,sy,sx)]=true;
                    while (st.Count>0)
                    {
                        var (cz,cy,cx)=st.Pop();
                        foreach (var (dz,dy,dx) in N26)
                        {
                            int nz=cz+dz, ny=cy+dy, nx=cx+dx;
                            if (!IsLocalBG(nz,ny,nx)) continue;
                            int id=CenterIdx(nz,ny,nx);
                            if (vis[id]) continue;
                            vis[id]=true; st.Push((nz,ny,nx));
                        }
                    }
                }

                for (int zz=z-1; zz<=z+1; zz++)
                for (int yy=y-1; yy<=y+1; yy++)
                for (int xx=x-1; xx<=x+1; xx++)
                {
                    if (!IsLocalBG(zz,yy,xx)) continue;
                    int id = CenterIdx(zz,yy,xx);
                    if (vis[id]) continue;
                    bgComp++;
                    if (bgComp>1) break;
                    DFS_BG26(zz,yy,xx);
                }
                if (bgComp>1) return false; 
                return true;
            }

            var subdirs = new (int dz,int dy,int dx,string name)[] {
                ( 0, 0, 1,"+X"), ( 0, 0,-1,"-X"),
                ( 0, 1, 0,"+Y"), ( 0,-1, 0,"-Y"),
                ( 1, 0, 0,"+Z"), (-1, 0, 0,"-Z"),
            };

            bool IsBorderInDir(int z,int y,int x, int dz,int dy,int dx)
            {
                int zz=z+dz, yy=y+dy, xx=x+dx;
                if (zz<0||yy<0||xx<0||zz>=D||yy>=H||xx>=W) return true;
                return bin[LinLocal(zz,yy,xx)]==0;
            }

            var slicePartitioner = Partitioner.Create(0, D, Math.Max(1, D / Math.Max(1, Environment.ProcessorCount * 2)));
            object deleteLock = new object();


            bool anyDeleted = true;
            var toDelete = new List<int>(1<<16);

            while (anyDeleted)
            {
                anyDeleted = false;

                foreach (var (dz,dy,dx,_) in subdirs)
                {
                    toDelete.Clear();
                    bool directionDeleted = false;

                    Parallel.ForEach(slicePartitioner,
                        () => new List<int>(),
                        (range, _, localList) =>
                        {
                            for (int z = range.Item1; z < range.Item2; z++)
                            {
                                for (int y = 0; y < H; y++)
                                {
                                    for (int x = 0; x < W; x++)
                                    {
                                        int idx = LinLocal(z, y, x);
                                        if (bin[idx] == 0)
                                            continue;

                                        if (!IsBorderInDir(z, y, x, dz, dy, dx))
                                            continue;
                                        if (IsEndPoint(z, y, x))
                                            continue;

                                        if (!IsSimplePoint(z, y, x))
                                            continue;

                                        localList.Add(idx);
                                    }
                                }
                            }
                            return localList;
                        },
                        localList =>
                        {
                            if (localList.Count == 0)
                                return;
                            lock (deleteLock)
                            {
                                toDelete.AddRange(localList);
                            }
                            directionDeleted = true;
                        });

                    if (directionDeleted && toDelete.Count > 0)
                    {
                        anyDeleted = true;
                        foreach (var idx in toDelete) bin[idx]=0;
                    }
                }
            }

            return bin;
        }


        private static HashSet<int> LmtProtect(Graph g, byte[] mask, int D, int H, int W, float[] sp) => new HashSet<int>();
        private static Graph CleanAndContract(Graph g, byte[] mask, int D, int H, int W, float[] sp,
                                              float L_loop_mm, float R_thin_mm, float L_spur_mm, HashSet<int> protect) => g;
        private static ushort[] AssignBranchLabels(byte[] mask, Graph g, int D, int H, int W, float[] sp)
        {
            return new ushort[mask.Length];
        }
    }
}




