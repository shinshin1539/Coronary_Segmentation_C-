// ProfilerLite.cs
using System;
using System.Diagnostics;
using UnityEngine;

public static class ProfilerLite
{
    public static bool Enable = true;
    public static string TimeFmt = "F3";
    public static Prof New(string tag) => new Prof(tag);

    public sealed class Prof : IDisposable
    {
        readonly string tag;
        readonly Stopwatch sw = Stopwatch.StartNew();
        double last = 0;
        public Prof(string tag) { this.tag = tag; if (Enable) UnityEngine.Debug.Log($"[{tag}] >>> start"); }
        public void Mark(string msg)
        {
            if (!Enable) return;
            double now = sw.Elapsed.TotalSeconds;
            UnityEngine.Debug.Log($"[{tag}] {msg}  (+{(now-last).ToString(TimeFmt)}s, total {now.ToString(TimeFmt)}s)");
            last = now;
        }
        public void Dispose()
        {
            if (!Enable) return;
            double now = sw.Elapsed.TotalSeconds;
            UnityEngine.Debug.Log($"[{tag}] <<< end  (total {now.ToString(TimeFmt)}s)");
        }
    }
}
