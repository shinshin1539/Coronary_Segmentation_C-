using System;
using System.Collections.Generic;

namespace Postproc.GraphCut
{
    /// <summary>
    /// Boykov–Kolmogorov と同じ公開API(AddTWeights/AddEdge/Solve)を持つ
    /// 純C# Push–Relabel 実装。
    /// - 容量: int32 (エネルギーを×1000などでスケールして丸めてください)
    /// - ノード番号: 0..N-1
    /// - AddTWeights(i, capS, capT) は、内部的に super source/sink への辺として扱います
    /// </summary>
    internal static class MaxflowBK
    {
        public sealed class Graph : IDisposable
        {
            // 高速化ヘルパ
            private int relabelOps = 0;                    // リラベル回数（周期的に GlobalRelabel）
            private const int GLOBAL_RELABEL_PERIOD = 20000; // 目安：1～5万
            private int Ntot;                               // s/t 含むノード数
            private int INFH;                               // "到達不能" 高さ
            private int[] heightCount = Array.Empty<int>(); // 各高さのノード数（GAP用）
            // ───────────── 構造定義 ─────────────
            private readonly int _n;          // 元グラフのノード数
            private readonly int _s, _t;      // super source/sink の内部ID
            private readonly List<(int u,int v,int cap)> _edges = new(); // 無向(対称)扱い
            private readonly int[] _capS;     // s->i
            private readonly int[] _capT;     // i->t

            // Push-Relabel 実行用（CSR 風の配列隣接リスト）
            private int[] head = Array.Empty<int>(); // 各uの開始index（エッジ配列の先頭インデックス）
            private int[] to   = Array.Empty<int>(); // エッジ終点
            private int[] cap  = Array.Empty<int>(); // 残容量
            private int[] rev  = Array.Empty<int>(); // 逆辺index
            private int[] next = Array.Empty<int>(); // 単方向リスト用リンク
            private int edgeCnt;

            // 状態
            private int[] height = Array.Empty<int>();
            private int[] excess = Array.Empty<int>();
            private Queue<int> active = new();

            public Graph(int nNodes, int nEdgesEstimated = 0)
            {
                if (nNodes <= 0) throw new ArgumentException("nNodes must be > 0");
                _n = nNodes;
                _s = _n; _t = _n + 1;
                _capS = new int[_n];
                _capT = new int[_n];
            }

            public void AddTWeights(int i, int capS, int capT)
            {
                if ((uint)i >= (uint)_n) throw new ArgumentOutOfRangeException(nameof(i));
                if (capS < 0) capS = 0;
                if (capT < 0) capT = 0;
                unchecked {
                    _capS[i] = SafeAdd(_capS[i], capS);
                    _capT[i] = SafeAdd(_capT[i], capT);
                }
            }

            /// <summary>無向(対称容量)エッジ。u-v に cap、v-u に cap を張る。</summary>
            public void AddEdge(int u, int v, int capSymmetric)
            {
                if ((uint)u >= (uint)_n || (uint)v >= (uint)_n) throw new ArgumentOutOfRangeException();
                if (u == v || capSymmetric <= 0) return;
                _edges.Add((u, v, capSymmetric));
            }

            public long Solve(Span<byte> labels)
            {
                if (labels.Length != _n) throw new ArgumentException("labels length mismatch");
                var sw = System.Diagnostics.Stopwatch.StartNew();
                // ← 追加：ログ用の簡易カウント
                int nNodes = _n;
                int nEdges = _edges.Count; // BuildPairwiseで積んだ無向(対称)エッジ数の概算
                // 1) CSR 構築
                int N = _n + 2;
                Ntot = N;
                INFH = Ntot * 2;

                BuildAdjacency(N);

                // 2) s,i,t 辺を追加（t-weights）
                for (int i = 0; i < _n; i++)
                {
                    if (_capS[i] > 0) AddDirectedEdge(_s, i, _capS[i]);
                    if (_capT[i] > 0) AddDirectedEdge(i, _t, _capT[i]);
                }

                // 3) 配列初期化
                height = new int[N];
                excess = new int[N];
                active = new Queue<int>();
                heightCount = new int[INFH + 1];

                // 4) 初期 preflow: s->* を飽和
                height[_s] = N; // ソースは N に固定
                for (int ei = head[_s]; ei != -1; ei = next[ei])
                {
                    int v = to[ei];
                    int c = cap[ei];
                    if (c > 0)
                    {
                        cap[ei] = 0;
                        cap[rev[ei]] += c;
                        excess[v] += c;
                        if (v != _t) active.Enqueue(v);
                    }
                }

                // 5) 最初の global relabel（t からの距離に合わせて height を再初期化）
                GlobalRelabel(); // ← 追加

                // 6) 本ループ
                while (active.Count > 0)
                {
                    int u = active.Dequeue();
                    if (u == _s || u == _t) continue;
                    Discharge(u);
                    // 周期的に global relabel
                    if (relabelOps >= GLOBAL_RELABEL_PERIOD)
                    {
                        GlobalRelabel();
                        relabelOps = 0;
                    }
                }

                // 7) s 到達側 = FG ラベル
                var vis = new bool[N];
                var q = new Queue<int>();
                q.Enqueue(_s); vis[_s] = true;
                while (q.Count > 0)
                {
                    int u = q.Dequeue();
                    for (int ei = head[u]; ei != -1; ei = next[ei])
                    {
                        int v = to[ei];
                        if (cap[ei] > 0 && !vis[v]) { vis[v] = true; q.Enqueue(v); }
                    }
                }
                for (int i = 0; i < _n; i++)
                    labels[i] = vis[i] ? (byte)1 : (byte)0;

                // 8) maxflow 値
                long flow = 0;
                for (int ei = head[_s]; ei != -1; ei = next[ei])
                {
                    int revIdx = rev[ei];
                    flow += cap[revIdx];
                }
                sw.Stop();
                UnityEngine.Debug.Log($"[GraphCut] nodes={nNodes}, edges≈{nEdges}, time={sw.Elapsed.TotalSeconds:F2}s");
                return flow;
            }

            private void GlobalRelabel()
            {
                // height を一旦 INF にして、t から「残容量のある逆辺」でBFS
                for (int i = 0; i < Ntot; i++) height[i] = INFH;
                Array.Clear(heightCount, 0, heightCount.Length);

                var q = new Queue<int>();
                height[_t] = 0;
                q.Enqueue(_t);

                while (q.Count > 0)
                {
                    int u = q.Dequeue();
                    for (int ei = head[u]; ei != -1; ei = next[ei])
                    {
                        int v = to[ei];
                        // 逆辺に残容量があれば、v から t へ到達できる
                        if (cap[rev[ei]] > 0 && height[v] == INFH)
                        {
                            height[v] = height[u] + 1;
                            q.Enqueue(v);
                        }
                    }
                }

                // ソースは常に N
                height[_s] = Ntot;

                // カウント再構築 & アクティブ再構築
                for (int v = 0; v < Ntot; v++)
                {
                    if (v == _s || v == _t) continue;
                    int h = height[v];
                    if (h < INFH) heightCount[h]++;
                }

                var newActive = new Queue<int>();
                for (int v = 0; v < Ntot; v++)
                    if (v != _s && v != _t && excess[v] > 0 && height[v] < INFH)
                        newActive.Enqueue(v);
                active = newActive;
            }


            public void Dispose() { /* 参照型のみ、特に解放不要 */ }

            // ───────────── 実装詳細 ─────────────

            private void BuildAdjacency(int N)
            {
                // ノードごとの次数カウント（対称辺は2本の有向辺）
                var deg = new int[N];
                foreach (var (u, v, c) in _edges)
                {
                    if (c <= 0) continue;
                    deg[u]++; deg[v]++;
                }
                // s/t はこの時点では未加算（あとで add）

                head = new int[N];
                Array.Fill(head, -1);

                // 予想エッジ総数（対称なので×2）
                int M = 0;
                foreach (var (u, v, c) in _edges) if (c > 0) M += 2;

                // 実際の配列サイズは後で s/t 辺分だけ増えるかもしれないので少し余裕を見てもOK
                int reserve = M + (_n * 2) + 16;

                to   = new int[reserve];
                cap  = new int[reserve];
                rev  = new int[reserve];
                next = new int[reserve];
                edgeCnt = 0;

                // main edges
                foreach (var (u, v, c) in _edges)
                {
                    if (c <= 0) continue;
                    AddDirectedEdge(u, v, c);
                    AddDirectedEdge(v, u, c);
                }
            }

            private void AddDirectedEdge(int u, int v, int c)
            {
                // forward
                int ei = edgeCnt++;
                to[ei] = v; cap[ei] = c; next[ei] = head[u]; head[u] = ei;
                // backward
                int ri = edgeCnt++;
                to[ri] = u; cap[ri] = 0; next[ri] = head[v]; head[v] = ri;
                // link
                rev[ei] = ri; rev[ri] = ei;

                // 必要なら配列拡張
                if (edgeCnt + 2 >= to.Length) Grow();
            }

            private void Grow()
            {
                int newSize = (int)(to.Length * 1.5) + 32;
                Array.Resize(ref to, newSize);
                Array.Resize(ref cap, newSize);
                Array.Resize(ref rev, newSize);
                Array.Resize(ref next, newSize);
            }

            private void EnqueueIfActive(int v)
            {
                if (v != _s && v != _t && excess[v] > 0) active.Enqueue(v);
            }

            private void Push(int u, int ei)
            {
                int v = to[ei];
                int send = Math.Min(excess[u], cap[ei]);
                if (send <= 0) return;
                cap[ei] -= send;
                cap[rev[ei]] += send;
                excess[u] -= send;
                excess[v] += send;
                EnqueueIfActive(v);
            }

            private void Relabel(int u)
            {
                int oldH = height[u];
                int minH = int.MaxValue;
                for (int ei = head[u]; ei != -1; ei = next[ei])
                    if (cap[ei] > 0) minH = Math.Min(minH, height[to[ei]]);

                // 高さカウントをデクリメント
                if (oldH < INFH) heightCount[oldH]--;
                relabelOps++;

                if (minH < int.MaxValue)
                    height[u] = minH + 1;
                else
                    height[u] = INFH; // 孤立

                // 新しい高さをカウント
                if (height[u] < INFH) heightCount[height[u]]++;

                // GAP ヒューリスティクス：oldH の層が空になったら、それより上の到達可能ノードを切り離す
                if (oldH < Ntot && heightCount[oldH] == 0)
                {
                    for (int v = 0; v < Ntot; v++)
                    {
                        if (v == _s || v == _t) continue;
                        int hv = height[v];
                        if (hv > oldH && hv < INFH)
                        {
                            height[v] = INFH; // 切り離し
                        }
                    }
                    // カウント配列は再構築が楽
                    Array.Clear(heightCount, 0, heightCount.Length);
                    for (int v = 0; v < Ntot; v++)
                    {
                        if (v == _s || v == _t) continue;
                        int hv = height[v];
                        if (hv < INFH) heightCount[hv]++;
                    }
                }
            }


            private void Discharge(int u)
            {
                while (excess[u] > 0)
                {
                    bool pushed = false;
                    for (int ei = head[u]; ei != -1 && excess[u] > 0; ei = next[ei])
                    {
                        int v = to[ei];
                        if (cap[ei] > 0 && height[u] == height[v] + 1)
                        {
                            Push(u, ei);
                            pushed = true;
                        }
                    }
                    if (!pushed)
                    {
                        int before = height[u];
                        Relabel(u);
                        if (height[u] == before || height[u] >= INFH) break; // 動かない/切断
                    }
                }
                if (excess[u] > 0 && height[u] < INFH) active.Enqueue(u);
            }


            private static int SafeAdd(int a, int b)
            {
                long t = (long)a + b;
                if (t > int.MaxValue) return int.MaxValue;
                if (t < 0) return 0;
                return (int)t;
            }
        }
    }
}
