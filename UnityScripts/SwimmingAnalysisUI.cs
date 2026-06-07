// =============================================================================
//  SwimmingAnalysisUI.cs  –  Unity 6 | Meta Quest 3 | XR World Space Canvas
//
//  Ports UDP:
//    · resultsPort  (default 5005) → "swimming_results" (phases + laps),
//                                     "lap_summary", "bout_summary",
//                                     "session_summary"
//    · signalPort   (default 5006) → "signal_chunk"  (acc/gyr filtrats)
//
//  Layout (fosc):
//    ┌────────────────────────────────────────────────────────────────┐
//    │  Swimming Analysis                                             │
//    │  ┌──────────────────────────┐  ┌──────────────────────────┐    │
//    │  │  ACC  (X/Y/Z superposats)│  │  GYR  (X/Y/Z superposats)│    │
//    │  │  [X] [Y] [Z]  toggles    │  │  [X] [Y] [Z]  toggles    │    │
//    │  └──────────────────────────┘  └──────────────────────────┘    │
//    │  ┌────────────────────────────────────────────────────────┐    │
//    │  │  RESUMEN DE SESIÓN   (session_summary)                 │    │
//    │  │   n_bouts, n_laps, SWOLF, lap/bout/turn dur, strokes…  │    │
//    │  │   barra de fases apilada                               │    │
//    │  └────────────────────────────────────────────────────────┘    │
//    │  ┌────────────────────────────────────────────────────────┐    │
//    │  │  MÉTRICAS POR LAP  [botons: dur/push/glide/uw/swim/…]  │    │
//    │  │   ▇ ▇ ▇ ▇ ▇ ▇  (una barra per lap, color per bout)     │    │
//    │  └────────────────────────────────────────────────────────┘    │
//    └────────────────────────────────────────────────────────────────┘
// =============================================================================

using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.UI;
using TMPro;

// ── Payloads UDP ──────────────────────────────────────────────────────────────

[Serializable]
public class SignalChunkPayload
{
    public string type;
    public int sample_offset;
    public int n_samples;
    public float[] acc_x;
    public float[] acc_y;
    public float[] acc_z;
    public float[] gyr_x;
    public float[] gyr_y;
    public float[] gyr_z;
}

[Serializable]
public class PhaseData
{
    public string name;
    public int start;
    public int end;
    public float duration_s;
    public float v_max;
    public float v_mean;
    public float distance_m;
    public float pitch_mean;
    public float pitch_max;
    public float pitch_std;
    public float roll_mean;
    public float roll_max;
    public float roll_std;
}

[Serializable]
public class LapData
{
    public int lap_idx;
    public int bout_idx;
    public string stroke;
    public int n_strokes;
    public float stroke_rate;
    public int n_kicks;
    public float kick_rate;
    public float swolf;
    public float time_5m;
    public float time_10m;
    public float time_15m;
    public float distance_m;
    public PhaseData[] phases;
}

[Serializable]
public class BoutData
{
    public int bout_idx;
    public LapData[] laps;
}

[Serializable]
public class SwimmingResultsPayload
{
    public string type;
    public string json_path;
    public BoutData[] bouts;
}

// ── session/bout/lap summary payloads ────────────────────────────────────────
// Nota: JsonUtility no tracta dicts, per això utilitzem estructures "pla"
// amb els camps que realment fem servir.

[Serializable] public class MinMaxMean { public float mean; public float min; public float max; }

[Serializable]
public class PhaseDurDict
{
    public float push;
    public float glide;
    public float uw;
    public float swim;
    public float turn;
}

[Serializable]
public class SessionSummaryBody
{
    public int n_bouts;
    public int n_laps_total;
    public int n_strokes;
    public float stroke_rate;
    public float stroke_length;
    public float stroke_index;
    public float velocity_mean;
    public PhaseDurDict phase_duration_abs;
    public PhaseDurDict phase_duration_rel;
    public MinMaxMean bout_duration;
    public MinMaxMean lap_duration;
    public MinMaxMean turn_duration;
    public MinMaxMean swolf;
}

[Serializable]
public class SessionSummaryPayload
{
    public string type;                   // "session_summary"
    public SessionSummaryBody session_summary;
}

[Serializable]
public class LapSummaryBody
{
    public int lap_idx;
    public int bout_idx;
    public string stroke;
    public float duration_s;
    public int n_strokes;
    public float stroke_rate;
    public int n_kicks;
    public float kick_rate;
    public float swolf;
    public float stroke_length;
    public float stroke_index;
    public float velocity_mean;
    public PhaseDurDict phase_duration_abs;
    public MinMaxMean pitch;
    public MinMaxMean roll;
}

[Serializable]
public class LapSummaryPayload
{
    public string type;                   // "lap_summary"
    public LapSummaryBody lap_summary;
}

[Serializable]
public class BoutSummaryBody
{
    public int bout_idx;
    public int n_laps;
    public float duration_s;
}

[Serializable]
public class BoutSummaryPayload
{
    public string type;                   // "bout_summary"
    public BoutSummaryBody bout_summary;
}


// ── Component principal ───────────────────────────────────────────────────────

public class SwimmingAnalysisUI : MonoBehaviour
{
    // =========================================================================
    //  INSPECTOR
    // =========================================================================

    [Header("UDP Ports")]
    public int resultsPort = 5005;
    public int signalPort = 5006;

    [Header("Canvas")]
    public Canvas dashboardCanvas;

    // ── Layout fons / títol ───────────────────────────────────────────────────
    //  Tots els elements interns es col·loquen RELATIUS a la mida del panel
    //  que els conté, de manera que canviar-los des de l'Inspector escala els
    //  seus fills (títols, KPIs, pies, etc.) automàticament.
    [Header("Layout – Background")]
    public Vector2 bgSize = new Vector2(900, 1100);
    public Vector2 bgPos = new Vector2(0, 0);
    public Color bgColor = new Color(0.04f, 0.07f, 0.05f, 0.0f);   // invisible

    [Header("Layout – Title")]
    public Vector2 titlePos = new Vector2(0, 450);
    public Vector2 titleSize = new Vector2(860, 50);
    public int titleFontSize = 28;

    // ── Panells de senyal (ACC i GYR) ────────────────────────────────────────
    [Header("Layout – Signal Panels")]
    public Vector2 signalPanelAccPos = new Vector2(-200, 300);
    public Vector2 signalPanelGyrPos = new Vector2(200, 300);
    public Vector2 signalPanelSize = new Vector2(400, 250);
    public Color signalPanelBg = new Color(0.055f, 0.090f, 0.070f, 0.97f);

    [Header("Graph Texture (acc/gyr)")]
    public int texW = 620;
    public int texH = 200;

    // ── Panel de resumen ─────────────────────────────────────────────────────
    [Header("Layout – Session Summary Panel")]
    public Vector2 sessionPanelPos = new Vector2(0, 0);
    public Vector2 sessionPanelSize = new Vector2(800, 300);
    public Color sessionPanelBg = new Color(0.055f, 0.090f, 0.070f, 0.97f);

    // ── Panel per lap ────────────────────────────────────────────────────────
    [Header("Layout – Lap Bars Panel")]
    public Vector2 lapPanelPos = new Vector2(0, -320);
    public Vector2 lapPanelSize = new Vector2(800, 300);
    public Color lapPanelBg = new Color(0.055f, 0.090f, 0.070f, 0.97f);
    public int lapBarsTexW = 1280;
    public int lapBarsTexH = 320;

    // ── Colors per eix ────────────────────────────────────────────────────────
    [Header("Axis Colors")]
    public Color colorAxisX = new Color(0.95f, 0.36f, 0.36f);    // rojo
    public Color colorAxisY = new Color(0.36f, 0.88f, 0.50f);    // verde
    public Color colorAxisZ = new Color(0.42f, 0.62f, 0.98f);    // azul

    // ── Colors per fase (paleta "informàtica" — base verd #00CC33) ──────────
    [Header("Phase Colors")]
    public Color colorPush = new Color(1.000f, 0.176f, 0.584f); // #FF2D95  magenta neó
    public Color colorGlide = new Color(0.000f, 0.898f, 1.000f); // #00E5FF  cian
    public Color colorUW = new Color(0.725f, 0.404f, 1.000f); // #B967FF  violeta
    public Color colorSwim = new Color(0.000f, 0.800f, 0.200f); // #00CC33  VERD BASE
    public Color colorTurn = new Color(1.000f, 0.549f, 0.259f); // #FF8C42  taronja neó
    public Color colorFull = new Color(0.224f, 1.000f, 0.416f); // #39FF6A  verd clar
    [Range(0f, 1f)] public float phaseOverlayAlpha = 0.28f;

    // ── Buffer de senyal ──────────────────────────────────────────────────────
    [Header("Signal Buffer")]
    public int displayWindowSamples = 500;

    // =========================================================================
    //  ESTAT INTERN
    // =========================================================================

    // Buffers circulars (6 canals filtrats: acc X/Y/Z, gyr X/Y/Z)
    float[][] _accBuf;
    float[][] _gyrBuf;
    int _bufHead = 0;
    int _bufCount = 0;

    // Textures superposades: 1 per ACC, 1 per GYR
    Texture2D _accTex, _gyrTex;
    RawImage _accImg, _gyrImg;

    // Visibility dels 3 eixos (per ACC i per GYR)
    readonly bool[] _accAxisVisible = { true, true, true };
    readonly bool[] _gyrAxisVisible = { true, true, true };
    Image[] _accAxisBtnBg;
    Image[] _gyrAxisBtnBg;

    // Textura bars per lap
    Texture2D _lapTex;
    RawImage _lapImg;

    // Resultats accumulats
    BoutData[] _bouts;                                   // de swimming_results
    SessionSummaryBody _session;                          // de session_summary
    readonly Dictionary<int, LapSummaryBody> _lapSummaries = new();
    readonly Dictionary<int, BoutSummaryBody> _boutSummaries = new();

    // Selected metric per a bars
    enum LapMetric
    {
        DurationLap, PushDur, GlideDur, UWDur, SwimDur,
        NStrokes, StrokeRate, NKicks, KickRate,
        Swolf, PitchMean, RollMean
    }
    LapMetric _selectedMetric = LapMetric.DurationLap;
    Image[] _metricBtnBg;
    LapMetric[] _metricOrder;

    // Interactivitat
    TMP_Text _lapInfo;
    int _selectedLapBar = -1;
    // Geometria de les barres (en coordenades de la textura), per al hit-test
    struct LapBarRect { public int x0, x1, yLo, yHi; public LapSummaryBody ls; public float val; }
    List<LapBarRect> _lapBarRects = new();
    // Geometria dels pies per al hit-test
    struct PieSlice { public float a0, a1; public string name; public float val; public float total; }
    List<PieSlice> _phasePieSlices = new();
    List<PieSlice> _boutPieSlices = new();
    List<PieSlice> _lapPieSlices = new();

    TMP_Text _piePhaseInfo, _pieBoutInfo, _pieLapInfo;

    // Panel de resum: 3 pies (fases / bouts / laps) + KPIs
    TMP_Text _sessionKpiLeft;
    TMP_Text _sessionKpiRight;
    TMP_Text _phaseLegend;
    TMP_Text _boutLegend;
    TMP_Text _lapLegend;
    Texture2D _piePhaseTex, _pieBoutTex, _pieLapTex;
    RawImage _piePhaseImg, _pieBoutImg, _pieLapImg;

    TMP_Text _waitingText;
    TMP_Text _lapMetricTitle;

    // UDP
    UdpClient _udpResults, _udpSignals;
    Thread _threadResults, _threadSignals;
    bool _udpRunning;

    readonly Queue<string> _pendingResults = new();
    readonly Queue<string> _pendingChunks = new();
    readonly object _lockR = new();
    readonly object _lockC = new();

    bool _signalDirty = false;
    bool _lapDirty = false;
    bool _sessionDirty = false;

    // Paleta de bouts (tab10 aprox.)
    // Paleta "informàtica" per als bouts (base verd #00CC33 + neons)
    static readonly Color[] _boutPalette = {
        new(0.000f, 0.800f, 0.200f),   // #00CC33 verd base
        new(0.000f, 0.898f, 1.000f),   // #00E5FF cian
        new(1.000f, 0.176f, 0.584f),   // #FF2D95 magenta
        new(1.000f, 0.823f, 0.247f),   // #FFD23F ambre
        new(0.725f, 0.404f, 1.000f),   // #B967FF violeta
        new(1.000f, 0.549f, 0.259f),   // #FF8C42 taronja
        new(0.224f, 1.000f, 0.416f),   // #39FF6A verd clar
        new(0.400f, 0.750f, 1.000f),   // #66BFFF blau gel
        new(1.000f, 0.431f, 0.431f),   // #FF6E6E corall
        new(0.800f, 1.000f, 0.000f),   // #CCFF00 llima
    };

    // =========================================================================
    //  LIFECYCLE
    // =========================================================================

    void Start()
    {
        InitBuffers();
        EnsureCanvas();
        BuildUI();
        StartUDP();
    }

    void OnDestroy()
    {
        _udpRunning = false;
        try { _udpResults?.Close(); } catch { }
        try { _udpSignals?.Close(); } catch { }
        try { _threadResults?.Abort(); } catch { }
        try { _threadSignals?.Abort(); } catch { }
    }

    void Update()
    {
        // Chunks de senyal
        int maxChunks = 10;
        for (int i = 0; i < maxChunks; i++)
        {
            string json;
            lock (_lockC)
            {
                if (_pendingChunks.Count == 0) break;
                json = _pendingChunks.Dequeue();
            }
            ProcessSignalChunk(json);
        }

        // Results / summaries
        int maxResults = 8;
        for (int i = 0; i < maxResults; i++)
        {
            string json;
            lock (_lockR)
            {
                if (_pendingResults.Count == 0) break;
                json = _pendingResults.Dequeue();
            }
            ProcessResultsMessage(json);
        }

        if (_signalDirty) { RedrawSignalGraphs(); _signalDirty = false; }
        if (_sessionDirty) { UpdateSessionPanel(); _sessionDirty = false; }
        if (_lapDirty) { RedrawLapBars(); _lapDirty = false; }
    }

    // =========================================================================
    //  INICIALITZACIÓ
    // =========================================================================

    void InitBuffers()
    {
        _accBuf = new float[3][];
        _gyrBuf = new float[3][];
        for (int i = 0; i < 3; i++)
        {
            _accBuf[i] = new float[displayWindowSamples];
            _gyrBuf[i] = new float[displayWindowSamples];
        }
    }

    void EnsureCanvas()
    {
        if (dashboardCanvas != null) return;
        var go = new GameObject("SwimmingCanvas");
        dashboardCanvas = go.AddComponent<Canvas>();
        dashboardCanvas.renderMode = RenderMode.WorldSpace;
        go.AddComponent<GraphicRaycaster>();
        var rt = go.GetComponent<RectTransform>();
        rt.sizeDelta = bgSize;
        rt.localScale = Vector3.one * 0.001f;
        go.transform.position = Camera.main != null
            ? Camera.main.transform.position + Camera.main.transform.forward * 1.8f
            : new Vector3(0, 1.5f, 1.8f);
    }

    // =========================================================================
    //  BUILD UI
    // =========================================================================

    void BuildUI()
    {
        var root = dashboardCanvas.transform;

        // Contenidor invisible (sense Image de fons) — els tres panels ja
        // tenen el seu propi background.
        var bg = CreateContainer(root, "Root", bgSize, bgPos);

        // Títol
        CreateLabel(bg, "Title", "Swimming Analysis",
                    titlePos, titleSize, titleFontSize,
                    new Color(0.224f, 1.000f, 0.416f),           // #39FF6A verd clar
                    TextAlignmentOptions.Center);

        // Panells ACC / GYR
        BuildSignalPanel(bg, "ACC", signalPanelAccPos, isAcc: true);
        BuildSignalPanel(bg, "GYR", signalPanelGyrPos, isAcc: false);

        // Resum de sessió
        BuildSessionPanel(bg);

        // Bars per lap
        BuildLapBarsPanel(bg);

        // Text d'espera
        _waitingText = CreateLabel(bg, "Waiting",
            "Esperando datos de Python...",
            new Vector2(0, -bgSize.y * 0.5f + 30),
            new Vector2(bgSize.x - 40, 32), 16,
            new Color(0.55f, 0.58f, 0.62f),
            TextAlignmentOptions.Center).GetComponent<TMP_Text>();
    }

    // ── Panel de senyal (ACC o GYR) ──────────────────────────────────────────

    void BuildSignalPanel(RectTransform parent, string label, Vector2 center, bool isAcc)
    {
        var panel = CreatePanel(parent, $"Panel{label}", signalPanelSize, center, signalPanelBg);

        float W = signalPanelSize.x;
        float H = signalPanelSize.y;
        float topMargin = Mathf.Max(4f, H * 0.04f);
        float sideMargin = Mathf.Max(6f, W * 0.02f);

        // Dimensions de la fila superior (títol + botons)
        int titleFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.08f), 11, 18);
        float headerH = Mathf.Clamp(H * 0.12f, 22f, 32f);
        float headerCy = H * 0.5f - topMargin - headerH * 0.5f;

        // Títol a l'esquerra de la capçalera
        CreateLabel(panel, $"Lbl{label}", label,
                    new Vector2(-W * 0.5f + sideMargin + 50, headerCy),
                    new Vector2(100, headerH),
                    titleFS, new Color(0.000f, 0.800f, 0.200f),   // #00CC33
                    TextAlignmentOptions.Left);

        // Toggles X / Y / Z a la dreta
        string[] axNames = { "X", "Y", "Z" };
        Color[] axCols = { colorAxisX, colorAxisY, colorAxisZ };
        var btnBgArr = new Image[3];

        float gap = Mathf.Max(3f, W * 0.012f);
        float btnH = Mathf.Clamp(headerH - 2, 18f, 30f);
        float btnW = Mathf.Clamp(W * 0.12f, 32f, 56f);
        int btnFS = Mathf.Clamp(Mathf.RoundToInt(btnH * 0.55f), 9, 14);
        float totalW = btnW * 3 + gap * 2;
        float startX = W * 0.5f - sideMargin - totalW;

        for (int i = 0; i < 3; i++)
        {
            int idx = i;
            var pos = new Vector2(startX + i * (btnW + gap) + btnW * 0.5f, headerCy);
            var bg = CreateToggleButton(panel, $"Btn{label}{axNames[i]}",
                axNames[i], pos, new Vector2(btnW, btnH),
                axCols[i], true,
                () =>
                {
                    bool[] arr = isAcc ? _accAxisVisible : _gyrAxisVisible;
                    arr[idx] = !arr[idx];
                    var imgArr = isAcc ? _accAxisBtnBg : _gyrAxisBtnBg;
                    imgArr[idx].color = arr[idx]
                        ? new Color(axCols[idx].r, axCols[idx].g, axCols[idx].b, 0.85f)
                        : new Color(0.10f, 0.16f, 0.12f, 0.90f);
                    _signalDirty = true;
                },
                btnFS);
            btnBgArr[i] = bg;
        }
        if (isAcc) _accAxisBtnBg = btnBgArr;
        else _gyrAxisBtnBg = btnBgArr;

        // Textura del gràfic superposat — ocupa la resta del panel
        var tex = new Texture2D(texW, texH, TextureFormat.RGBA32, false)
        { wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
        ClearTex(tex, new Color(0.04f, 0.07f, 0.05f, 1f));

        float graphTop = headerCy - headerH * 0.5f - 4;
        float graphBot = -H * 0.5f + sideMargin;
        float graphH = Mathf.Max(40f, graphTop - graphBot);
        float graphW = W - 2 * sideMargin;
        float graphCy = (graphTop + graphBot) * 0.5f;

        var ri = CreateRawImage(panel, $"Graph{label}",
                                new Vector2(graphW, graphH),
                                new Vector2(0, graphCy), tex);

        if (isAcc) { _accTex = tex; _accImg = ri; }
        else { _gyrTex = tex; _gyrImg = ri; }
    }

    // ── Panel resum de sessió ─────────────────────────────────────────────────

    void BuildSessionPanel(RectTransform parent)
    {
        var panel = CreatePanel(parent, "SessionPanel",
                                sessionPanelSize, sessionPanelPos, sessionPanelBg);

        float W = sessionPanelSize.x;
        float H = sessionPanelSize.y;
        float topMargin = Mathf.Max(6f, H * 0.05f);
        float sideMargin = Mathf.Max(8f, W * 0.015f);

        // Títol — centrat horitzontalment, a la part superior
        int titleFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.07f), 11, 20);
        float titleH = titleFS + 8;
        CreateLabel(panel, "SessionTitle", "RESUMEN DE SESIÓN",
                    new Vector2(0, H * 0.5f - topMargin - titleH * 0.5f),
                    new Vector2(W - 2 * sideMargin, titleH),
                    titleFS, new Color(0.000f, 0.800f, 0.200f),     // #00CC33
                    TextAlignmentOptions.Center);

        // ── Àrea de pies a l'esquerra (60 %) i KPIs a la dreta (40 %) ────────
        float contentTop = H * 0.5f - topMargin - titleH - 4;
        float contentBot = -H * 0.5f + sideMargin;
        float contentH = contentTop - contentBot;

        float piesAreaW = (W - 2 * sideMargin) * 0.60f;
        float kpiAreaW = (W - 2 * sideMargin) * 0.40f;
        float piesAreaCx = -W * 0.5f + sideMargin + piesAreaW * 0.5f;
        float kpiAreaCx = W * 0.5f - sideMargin - kpiAreaW * 0.5f;

        // ── Tres pies en fila dins l'àrea de pies ───────────────────────────
        float pieGap = Mathf.Max(6f, W * 0.012f);
        // Reservem espai vertical per títol + llegenda + info-etiqueta
        int pieTitleFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.045f), 9, 14);
        int pieLegendFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.040f), 8, 12);
        int pieInfoFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.045f), 9, 13);
        float pieTitleH = pieTitleFS + 4;
        float pieLegendH = pieLegendFS + 6;
        float pieInfoH = pieInfoFS + 4;

        float pieMaxByWidth = (piesAreaW - 2 * pieGap) / 3f;
        float pieMaxByHeight = contentH - pieTitleH - pieLegendH - pieInfoH - 10;
        int pieSize = Mathf.Max(40, Mathf.FloorToInt(Mathf.Min(pieMaxByWidth, pieMaxByHeight)));

        // Centre vertical del bloc "pies+etiquetes" → el centrem dins contentH
        float pieBlockH = pieTitleH + pieSize + pieLegendH + pieInfoH + 6;
        float pieBlockCy = (contentTop + contentBot) * 0.5f;
        float pieCy = pieBlockCy + (pieTitleH - pieLegendH - pieInfoH) * 0.5f;
        float pieTitleY = pieCy + pieSize * 0.5f + pieTitleH * 0.5f + 2;
        float pieLegendY = pieCy - pieSize * 0.5f - pieLegendH * 0.5f - 2;
        float pieInfoY = pieLegendY - pieLegendH * 0.5f - pieInfoH * 0.5f - 2;

        float pieStepX = pieSize + pieGap;
        float pieStartX = piesAreaCx - pieStepX;

        Vector2 posPhase = new Vector2(pieStartX + 0 * pieStepX, pieCy);
        Vector2 posBout = new Vector2(pieStartX + 1 * pieStepX, pieCy);
        Vector2 posLap = new Vector2(pieStartX + 2 * pieStepX, pieCy);

        _piePhaseTex = MakePieTexture(pieSize);
        _pieBoutTex = MakePieTexture(pieSize);
        _pieLapTex = MakePieTexture(pieSize);

        _piePhaseImg = CreateRawImage(panel, "PiePhases",
            new Vector2(pieSize, pieSize), posPhase, _piePhaseTex);
        _pieBoutImg = CreateRawImage(panel, "PieBouts",
            new Vector2(pieSize, pieSize), posBout, _pieBoutTex);
        _pieLapImg = CreateRawImage(panel, "PieLaps",
            new Vector2(pieSize, pieSize), posLap, _pieLapTex);

        AddClickHandler(_piePhaseImg.gameObject, p => OnPieClick(_phasePieSlices, _piePhaseImg, _piePhaseInfo, p, "fase"));
        AddClickHandler(_pieBoutImg.gameObject, p => OnPieClick(_boutPieSlices, _pieBoutImg, _pieBoutInfo, p, "bout"));
        AddClickHandler(_pieLapImg.gameObject, p => OnPieClick(_lapPieSlices, _pieLapImg, _pieLapInfo, p, "lap"));

        // Títols de pies
        Color pieTitleCol = new Color(0.75f, 0.90f, 0.80f);
        CreateLabel(panel, "PieTitleP", "Duración por fase",
            new Vector2(posPhase.x, pieTitleY),
            new Vector2(pieSize + pieGap, pieTitleH),
            pieTitleFS, pieTitleCol, TextAlignmentOptions.Center);
        CreateLabel(panel, "PieTitleB", "Duración por bout",
            new Vector2(posBout.x, pieTitleY),
            new Vector2(pieSize + pieGap, pieTitleH),
            pieTitleFS, pieTitleCol, TextAlignmentOptions.Center);
        CreateLabel(panel, "PieTitleL", "Duración por lap",
            new Vector2(posLap.x, pieTitleY),
            new Vector2(pieSize + pieGap, pieTitleH),
            pieTitleFS, pieTitleCol, TextAlignmentOptions.Center);

        // Llegendes (sota el pie)
        _phaseLegend = CreateLabel(panel, "PhaseLegend", "",
            new Vector2(posPhase.x, pieLegendY),
            new Vector2(pieSize + pieGap, pieLegendH),
            pieLegendFS, Color.white, TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _boutLegend = CreateLabel(panel, "BoutLegend", "",
            new Vector2(posBout.x, pieLegendY),
            new Vector2(pieSize + pieGap, pieLegendH),
            pieLegendFS, Color.white, TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _lapLegend = CreateLabel(panel, "LapLegend", "",
            new Vector2(posLap.x, pieLegendY),
            new Vector2(pieSize + pieGap, pieLegendH),
            pieLegendFS, Color.white, TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _phaseLegend.richText = true;
        _boutLegend.richText = true;
        _lapLegend.richText = true;

        // Etiqueta interactiva (valor del sector clicat)
        Color infoCol = new Color(1.000f, 0.823f, 0.247f);   // #FFD23F ambre
        _piePhaseInfo = CreateLabel(panel, "PhaseInfo", "",
            new Vector2(posPhase.x, pieInfoY),
            new Vector2(pieSize + pieGap, pieInfoH),
            pieInfoFS, infoCol, TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _pieBoutInfo = CreateLabel(panel, "BoutInfo", "",
            new Vector2(posBout.x, pieInfoY),
            new Vector2(pieSize + pieGap, pieInfoH),
            pieInfoFS, infoCol, TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _pieLapInfo = CreateLabel(panel, "LapPieInfo", "",
            new Vector2(posLap.x, pieInfoY),
            new Vector2(pieSize + pieGap, pieInfoH),
            pieInfoFS, infoCol, TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _piePhaseInfo.richText = _pieBoutInfo.richText = _pieLapInfo.richText = true;

        // ── KPIs: dues columnes dins l'àrea dreta ────────────────────────────
        int kpiFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.048f), 9, 14);
        float kpiColW = (kpiAreaW - 8) * 0.5f;
        float kpiColCy = (contentTop + contentBot) * 0.5f;
        float kpiColH = contentH - 8;

        _sessionKpiLeft = CreateLabel(panel, "KpiLeft", "Esperando primer lap…",
            new Vector2(kpiAreaCx - kpiColW * 0.5f - 2, kpiColCy),
            new Vector2(kpiColW, kpiColH),
            kpiFS, new Color(0.85f, 0.95f, 0.88f),
            TextAlignmentOptions.TopLeft).GetComponent<TMP_Text>();
        _sessionKpiRight = CreateLabel(panel, "KpiRight", "",
            new Vector2(kpiAreaCx + kpiColW * 0.5f + 2, kpiColCy),
            new Vector2(kpiColW, kpiColH),
            kpiFS, new Color(0.85f, 0.95f, 0.88f),
            TextAlignmentOptions.TopLeft).GetComponent<TMP_Text>();

        UpdateSessionPanel();
    }

    Texture2D MakePieTexture(int size)
    {
        var tex = new Texture2D(size, size, TextureFormat.RGBA32, false)
        { wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
        ClearTex(tex, new Color(0, 0, 0, 0));
        tex.Apply();
        return tex;
    }

    // ── Panel per lap ────────────────────────────────────────────────────────

    void BuildLapBarsPanel(RectTransform parent)
    {
        var panel = CreatePanel(parent, "LapPanel",
                                lapPanelSize, lapPanelPos, lapPanelBg);

        float W = lapPanelSize.x;
        float H = lapPanelSize.y;
        float topMargin = Mathf.Max(6f, H * 0.05f);
        float sideMargin = Mathf.Max(8f, W * 0.015f);

        // ── Barra de títol (esquerra: "MÉTRICAS POR LAP", dreta: mètrica activa)
        int titleFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.07f), 11, 20);
        float titleH = titleFS + 8;
        float titleY = H * 0.5f - topMargin - titleH * 0.5f;
        float titleW = (W - 2 * sideMargin) * 0.5f;

        CreateLabel(panel, "LapTitle", "MÉTRICAS POR LAP",
            new Vector2(-W * 0.5f + sideMargin + titleW * 0.5f, titleY),
            new Vector2(titleW, titleH),
            titleFS, new Color(0.000f, 0.800f, 0.200f),   // #00CC33
            TextAlignmentOptions.Left);

        int metricFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.05f), 9, 16);
        _lapMetricTitle = CreateLabel(panel, "LapMetric", "Duración del lap (s)",
            new Vector2(W * 0.5f - sideMargin - titleW * 0.5f, titleY),
            new Vector2(titleW, titleH),
            metricFS, new Color(0.75f, 0.90f, 0.80f),
            TextAlignmentOptions.Right).GetComponent<TMP_Text>();

        // ── Botons de mètrica en graella autoajustable ────────────────────────
        _metricOrder = new[]
        {
            LapMetric.DurationLap, LapMetric.PushDur, LapMetric.GlideDur,
            LapMetric.UWDur,       LapMetric.SwimDur,
            LapMetric.NStrokes,    LapMetric.StrokeRate,
            LapMetric.NKicks,      LapMetric.KickRate,
            LapMetric.Swolf,       LapMetric.PitchMean, LapMetric.RollMean,
        };
        string[] metricLabels = {
            "Dur lap", "Push", "Glide", "UW", "Swim",
            "# str", "str rate", "# kick", "kick rate",
            "SWOLF", "Pitch", "Roll"
        };
        _metricBtnBg = new Image[_metricOrder.Length];

        int n = _metricOrder.Length;
        float availW = W - 2 * sideMargin;
        // Escollim mida de botó proporcional a l'alçada del panel
        float btnH = Mathf.Clamp(H * 0.09f, 18f, 28f);
        int btnFS = Mathf.Clamp(Mathf.RoundToInt(btnH * 0.55f), 8, 13);
        float gap = Mathf.Max(3f, W * 0.006f);
        // Decidim quantes files volem: preferim 2 si cap tot en una que deixi
        // prou espai al gràfic, però limitem a 3 per panels molt estrets.
        int preferredRows = 2;
        if (W < 550) preferredRows = 3;
        int perRow = Mathf.CeilToInt(n / (float)preferredRows);
        float btnW = (availW - (perRow - 1) * gap) / perRow;
        // Si els botons surten ridículament petits (<40px) reduïm files
        if (btnW < 50f && preferredRows > 1)
        {
            preferredRows -= 1;
            perRow = Mathf.CeilToInt(n / (float)preferredRows);
            btnW = (availW - (perRow - 1) * gap) / perRow;
        }
        int nRows = Mathf.CeilToInt(n / (float)perRow);
        float rowGap = Mathf.Max(3f, H * 0.015f);
        float topY = titleY - titleH * 0.5f - 6 - btnH * 0.5f;

        Color tintOn = new Color(0.000f, 0.800f, 0.200f, 0.85f);     // #00CC33
        Color tintOff = new Color(0.10f, 0.16f, 0.12f, 0.90f);

        for (int i = 0; i < n; i++)
        {
            int idx = i;
            int row = i / perRow;
            int col = i % perRow;
            int inRow = Mathf.Min(perRow, n - row * perRow);
            float rowW = inRow * btnW + (inRow - 1) * gap;
            float startX = -rowW * 0.5f + btnW * 0.5f;
            var pos = new Vector2(startX + col * (btnW + gap),
                                      topY - row * (btnH + rowGap));

            LapMetric m = _metricOrder[i];
            bool selected = (m == _selectedMetric);
            var bg = CreateToggleButton(panel, $"BtnMetric{i}",
                metricLabels[i], pos, new Vector2(btnW, btnH),
                tintOn, selected,
                () =>
                {
                    _selectedMetric = _metricOrder[idx];
                    for (int k = 0; k < _metricBtnBg.Length; k++)
                    {
                        bool on = (_metricOrder[k] == _selectedMetric);
                        _metricBtnBg[k].color = on ? tintOn : tintOff;
                    }
                    _lapMetricTitle.text = MetricPrettyName(_selectedMetric);
                    _lapInfo.text = "";
                    _selectedLapBar = -1;
                    _lapDirty = true;
                },
                btnFS);
            // Si no està seleccionat al crear, pinta amb el tint off
            if (!selected) bg.color = tintOff;
            _metricBtnBg[i] = bg;
        }

        float btnsTotalH = nRows * btnH + (nRows - 1) * rowGap;

        // ── Etiqueta informativa (sota el gràfic) ────────────────────────────
        int infoFS = Mathf.Clamp(Mathf.RoundToInt(H * 0.055f), 9, 13);
        float infoH = infoFS + 6;
        _lapInfo = CreateLabel(panel, "LapInfo", "",
            new Vector2(0, -H * 0.5f + sideMargin + infoH * 0.5f),
            new Vector2(W - 2 * sideMargin, infoH),
            infoFS, new Color(1.000f, 0.823f, 0.247f),    // #FFD23F
            TextAlignmentOptions.Center).GetComponent<TMP_Text>();
        _lapInfo.richText = true;

        // ── Àrea del gràfic, entre botons i info ─────────────────────────────
        float graphTopY = topY - btnsTotalH + btnH * 0.5f - 6;
        float graphBotY = -H * 0.5f + sideMargin + infoH + 4;
        float graphH = Mathf.Max(40f, graphTopY - graphBotY);
        float graphW = W - 2 * sideMargin;
        float graphCY = (graphTopY + graphBotY) * 0.5f;

        int texGW = Mathf.Min(lapBarsTexW, Mathf.Max(200, Mathf.RoundToInt(graphW * 1.5f)));
        int texGH = Mathf.Min(lapBarsTexH, Mathf.Max(80, Mathf.RoundToInt(graphH * 1.5f)));

        _lapTex = new Texture2D(texGW, texGH, TextureFormat.RGBA32, false)
        { wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Point };
        ClearTex(_lapTex, new Color(0.04f, 0.07f, 0.05f, 1f));
        _lapTex.Apply();

        _lapImg = CreateRawImage(panel, "LapBars",
            new Vector2(graphW, graphH),
            new Vector2(0, graphCY),
            _lapTex);

        AddClickHandler(_lapImg.gameObject, OnLapBarsClick);
    }

    // =========================================================================
    //  UDP
    // =========================================================================

    void StartUDP()
    {
        _udpRunning = true;
        _udpResults = new UdpClient(resultsPort);
        _udpSignals = new UdpClient(signalPort);
        _threadResults = new Thread(LoopResults) { IsBackground = true };
        _threadSignals = new Thread(LoopSignals) { IsBackground = true };
        _threadResults.Start();
        _threadSignals.Start();
        Debug.Log($"[UDP] results:{resultsPort}  signals:{signalPort}");
    }

    void LoopResults()
    {
        var ep = new IPEndPoint(IPAddress.Any, 0);
        while (_udpRunning)
        {
            try
            {
                byte[] data = _udpResults.Receive(ref ep);
                string json = Encoding.UTF8.GetString(data);
                lock (_lockR) _pendingResults.Enqueue(json);
            }
            catch (Exception e) { if (_udpRunning) Debug.LogWarning($"[UDP R] {e.Message}"); }
        }
    }

    void LoopSignals()
    {
        var ep = new IPEndPoint(IPAddress.Any, 0);
        while (_udpRunning)
        {
            try
            {
                byte[] data = _udpSignals.Receive(ref ep);
                string json = Encoding.UTF8.GetString(data);
                lock (_lockC) _pendingChunks.Enqueue(json);
            }
            catch (Exception e) { if (_udpRunning) Debug.LogWarning($"[UDP S] {e.Message}"); }
        }
    }

    // =========================================================================
    //  PROCESSAMENT
    // =========================================================================

    void ProcessSignalChunk(string json)
    {
        SignalChunkPayload chunk;
        try { chunk = JsonUtility.FromJson<SignalChunkPayload>(json); }
        catch { return; }
        if (chunk == null || chunk.type != "signal_chunk") return;
        if (chunk.acc_x == null || chunk.acc_x.Length == 0) return;

        float[][] accAxes = { chunk.acc_x, chunk.acc_y, chunk.acc_z };
        float[][] gyrAxes = { chunk.gyr_x, chunk.gyr_y, chunk.gyr_z };

        int n = chunk.acc_x.Length;
        for (int i = 0; i < n; i++)
        {
            for (int ax = 0; ax < 3; ax++)
            {
                _accBuf[ax][_bufHead] = accAxes[ax] != null && i < accAxes[ax].Length ? accAxes[ax][i] : 0f;
                _gyrBuf[ax][_bufHead] = gyrAxes[ax] != null && i < gyrAxes[ax].Length ? gyrAxes[ax][i] : 0f;
            }
            _bufHead = (_bufHead + 1) % displayWindowSamples;
            if (_bufCount < displayWindowSamples) _bufCount++;
        }

        _signalDirty = true;

        if (_waitingText != null && _waitingText.gameObject.activeSelf)
            _waitingText.gameObject.SetActive(false);
    }

    void ProcessResultsMessage(string json)
    {
        // Sniff del type sense parsejar tot
        string type = SniffType(json);
        if (type == null) return;

        switch (type)
        {
            case "swimming_results":
                {
                    SwimmingResultsPayload p;
                    try { p = JsonUtility.FromJson<SwimmingResultsPayload>(json); } catch { return; }
                    if (p?.bouts == null) return;
                    _bouts = p.bouts;
                    _signalDirty = true;  // per a les superposicions de fase
                    break;
                }
            case "session_summary":
                {
                    SessionSummaryPayload p;
                    try { p = JsonUtility.FromJson<SessionSummaryPayload>(json); } catch { return; }
                    if (p?.session_summary == null) return;
                    _session = p.session_summary;
                    _sessionDirty = true;
                    break;
                }
            case "lap_summary":
                {
                    LapSummaryPayload p;
                    try { p = JsonUtility.FromJson<LapSummaryPayload>(json); } catch { return; }
                    if (p?.lap_summary == null) return;
                    int key = p.lap_summary.bout_idx * 1000 + p.lap_summary.lap_idx;
                    _lapSummaries[key] = p.lap_summary;
                    _lapDirty = true;
                    _sessionDirty = true;   // ← refresca pies amb cada lap nou
                    break;
                }
            case "bout_summary":
                {
                    BoutSummaryPayload p;
                    try { p = JsonUtility.FromJson<BoutSummaryPayload>(json); } catch { return; }
                    if (p?.bout_summary == null) return;
                    _boutSummaries[p.bout_summary.bout_idx] = p.bout_summary;
                    _lapDirty = true;
                    _sessionDirty = true;   // ← refresca pies amb cada bout tancat
                    break;
                }
        }
    }

    static string SniffType(string json)
    {
        int i = json.IndexOf("\"type\"", StringComparison.Ordinal);
        if (i < 0) return null;
        int c = json.IndexOf(':', i);
        if (c < 0) return null;
        int q0 = json.IndexOf('"', c + 1);
        if (q0 < 0) return null;
        int q1 = json.IndexOf('"', q0 + 1);
        if (q1 < 0) return null;
        return json.Substring(q0 + 1, q1 - q0 - 1);
    }

    // =========================================================================
    //  DIBUIX: SENYALS (ACC / GYR superposats)
    // =========================================================================

    void RedrawSignalGraphs()
    {
        DrawSuperposed(_accTex, _accBuf, _accAxisVisible, isAcc: true);
        DrawSuperposed(_gyrTex, _gyrBuf, _gyrAxisVisible, isAcc: false);
    }

    void DrawSuperposed(Texture2D tex, float[][] buf, bool[] visible, bool isAcc)
    {
        int W = tex.width, H = tex.height;
        ClearTex(tex, new Color(0.07f, 0.09f, 0.13f, 1f));

        // Eix zero (grid)
        int zeroY = H / 2;
        for (int x = 0; x < W; x++)
            tex.SetPixel(x, zeroY, new Color(0.18f, 0.21f, 0.27f));

        if (_bufCount < 2) { tex.Apply(); return; }

        int margin = 8;
        int count = _bufCount;

        // Fases com a franges (normalitzades al total absolut rebut)
        DrawPhaseOverlays(tex, W, H, count);

        // Normalització conjunta per a l'escala (si el usuari ha amagat un eix no compta)
        float mn = float.PositiveInfinity, mx = float.NegativeInfinity;
        int start = (_bufHead - count + displayWindowSamples) % displayWindowSamples;
        for (int ax = 0; ax < 3; ax++)
        {
            if (!visible[ax]) continue;
            for (int i = 0; i < count; i++)
            {
                float v = buf[ax][(start + i) % displayWindowSamples];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        if (!float.IsFinite(mn) || !float.IsFinite(mx))
        { tex.Apply(); return; }
        float range = mx - mn;
        if (range < 1e-5f) range = 1f;

        Color[] axCols = { colorAxisX, colorAxisY, colorAxisZ };

        for (int ax = 0; ax < 3; ax++)
        {
            if (!visible[ax]) continue;
            Color c = axCols[ax];
            int prevX = -1, prevY = -1;
            for (int i = 0; i < count; i++)
            {
                float v = buf[ax][(start + i) % displayWindowSamples];
                int px = Mathf.RoundToInt((float)i / (count - 1) * (W - 1));
                int py = margin + Mathf.RoundToInt((v - mn) / range * (H - 2 * margin));
                py = Mathf.Clamp(py, 0, H - 1);
                if (prevX >= 0) DrawLine(tex, W, H, prevX, prevY, px, py, c);
                else SetPx(tex, W, H, px, py, c);
                prevX = px; prevY = py;
            }
        }

        tex.Apply();
    }

    void DrawPhaseOverlays(Texture2D tex, int W, int H, int visibleSamples)
    {
        if (_bouts == null) return;
        // Total absolut acumulat (aprox.) per mapejar els índexs de fase
        int totalReceived = _bufCount < displayWindowSamples
            ? _bufCount
            : _bufHead + displayWindowSamples;
        if (totalReceived <= 0) return;

        foreach (var bout in _bouts)
            if (bout.laps != null)
                foreach (var lap in bout.laps)
                    if (lap.phases != null)
                        foreach (var ph in lap.phases)
                        {
                            if (ph.end <= ph.start) continue;
                            Color pc = GetPhaseColor(ph.name);
                            pc.a = phaseOverlayAlpha;
                            int x0 = Mathf.Clamp(Mathf.RoundToInt((float)ph.start / totalReceived * (W - 1)), 0, W - 1);
                            int x1 = Mathf.Clamp(Mathf.RoundToInt((float)ph.end / totalReceived * (W - 1)), 0, W - 1);
                            for (int px = x0; px <= x1; px++)
                                for (int py = 0; py < H; py++)
                                {
                                    Color e = tex.GetPixel(px, py);
                                    tex.SetPixel(px, py, Color.Lerp(e, pc, pc.a));
                                }
                        }
    }

    // =========================================================================
    //  DIBUIX: RESUMEN DE SESIÓN
    // =========================================================================

    void UpdateSessionPanel()
    {
        if (_sessionKpiLeft == null) return;

        // Encara no ha arribat cap lap → tot buit
        if (_lapSummaries.Count == 0)
        {
            _sessionKpiLeft.text = "<color=#7f8c8d>Esperando primer lap…</color>";
            _sessionKpiRight.text = "";
            _phaseLegend.text = _boutLegend.text = _lapLegend.text = "";
            ClearTex(_piePhaseTex, new Color(0, 0, 0, 0)); _piePhaseTex.Apply();
            ClearTex(_pieBoutTex, new Color(0, 0, 0, 0)); _pieBoutTex.Apply();
            ClearTex(_pieLapTex, new Color(0, 0, 0, 0)); _pieLapTex.Apply();
            return;
        }

        // ── Construir agregats des dels laps rebuts ──────────────────────────
        var laps = new List<LapSummaryBody>(_lapSummaries.Values);
        laps.Sort((a, b) =>
        {
            int cb = a.bout_idx.CompareTo(b.bout_idx);
            return cb != 0 ? cb : a.lap_idx.CompareTo(b.lap_idx);
        });

        // Sums per fase
        float pPush = 0f, pGlide = 0f, pUW = 0f, pSwim = 0f, pTurn = 0f;
        // Per bout: durada total acumulada des dels laps (fallback) i des dels
        // bout_summary que ja hagin arribat (preferit).
        var boutDurFromLaps = new Dictionary<int, float>();
        var boutNlaps = new Dictionary<int, int>();

        // Per laps individuals
        var lapDurs = new List<float>();
        var lapLabels = new List<string>();
        var lapColors = new List<Color>();

        // SWOLF i strokes acumulats
        var swolfs = new List<float>();
        int totalStr = 0;
        float totalDur = 0f;

        foreach (var ls in laps)
        {
            if (ls.phase_duration_abs != null)
            {
                pPush += Mathf.Max(0f, ls.phase_duration_abs.push);
                pGlide += Mathf.Max(0f, ls.phase_duration_abs.glide);
                pUW += Mathf.Max(0f, ls.phase_duration_abs.uw);
                pSwim += Mathf.Max(0f, ls.phase_duration_abs.swim);
                pTurn += Mathf.Max(0f, ls.phase_duration_abs.turn);
            }

            float d = Mathf.Max(0f, ls.duration_s);
            totalDur += d;
            lapDurs.Add(d);
            lapLabels.Add($"B{ls.bout_idx + 1}·L{ls.lap_idx + 1}");
            lapColors.Add(BoutColor(ls.bout_idx));

            boutDurFromLaps.TryGetValue(ls.bout_idx, out float prev);
            boutDurFromLaps[ls.bout_idx] = prev + d;
            boutNlaps.TryGetValue(ls.bout_idx, out int n);
            boutNlaps[ls.bout_idx] = n + 1;

            totalStr += ls.n_strokes;
            if (ls.swolf > 0f && !float.IsNaN(ls.swolf)) swolfs.Add(ls.swolf);
        }

        // Substituïm la durada per bout pel valor del bout_summary si ha arribat
        var boutDur = new Dictionary<int, float>(boutDurFromLaps);
        foreach (var kv in _boutSummaries)
            if (kv.Value.duration_s > 0f)
                boutDur[kv.Key] = kv.Value.duration_s;

        // ── Pie 1: fases ─────────────────────────────────────────────────────
        var phaseSlices = new (float val, Color c, string name)[]
        {
            (pPush,  colorPush,  "push"),
            (pGlide, colorGlide, "glide"),
            (pUW,    colorUW,    "uw"),
            (pSwim,  colorSwim,  "swim"),
            (pTurn,  colorTurn,  "turn"),
        };
        DrawPie(_piePhaseTex, phaseSlices, _phasePieSlices);
        _phaseLegend.text = BuildLegend(phaseSlices, asPercent: true);

        // ── Pie 2: bouts ─────────────────────────────────────────────────────
        var boutKeys = new List<int>(boutDur.Keys);
        boutKeys.Sort();
        var boutSlices = new (float val, Color c, string name)[boutKeys.Count];
        for (int i = 0; i < boutKeys.Count; i++)
        {
            int bi = boutKeys[i];
            boutSlices[i] = (boutDur[bi], BoutColor(bi), $"B{bi + 1}");
        }
        DrawPie(_pieBoutTex, boutSlices, _boutPieSlices);
        _boutLegend.text = BuildLegend(boutSlices, asPercent: false, unit: "s");

        // ── Pie 3: laps ──────────────────────────────────────────────────────
        var lapSlices = new (float val, Color c, string name)[lapDurs.Count];
        for (int i = 0; i < lapDurs.Count; i++)
            lapSlices[i] = (lapDurs[i], lapColors[i], lapLabels[i]);
        DrawPie(_pieLapTex, lapSlices, _lapPieSlices);
        // Llegenda dels laps: només el comptador per no saturar
        _lapLegend.text = $"<color=#BFC9D6>{lapDurs.Count} lap(s) · total {totalDur:F1}s</color>";

        // ── KPIs ─────────────────────────────────────────────────────────────
        // Si tenim session_summary "oficial" l'utilitzem; si no, derivem del que tenim.
        int nBouts = _session?.n_bouts ?? boutKeys.Count;
        int nLaps = _session?.n_laps_total ?? laps.Count;
        float lapMean = _session?.lap_duration?.mean ?? Mean(lapDurs);
        float lapMin = _session?.lap_duration?.min ?? Min(lapDurs);
        float boutMean = _session?.bout_duration?.mean ?? Mean(boutDur.Values);
        float boutMin = _session?.bout_duration?.min ?? Min(boutDur.Values);
        float swolfMean = _session?.swolf?.mean ?? Mean(swolfs);
        float swolfMin = _session?.swolf?.min ?? Min(swolfs);
        float swolfMax = _session?.swolf?.max ?? Max(swolfs);
        int nStrokes = _session?.n_strokes ?? totalStr;
        float strokeRate = _session?.stroke_rate ?? 0f;
        float strokeLength = _session?.stroke_length ?? 0f;
        float strokeIndex = _session?.stroke_index ?? 0f;
        float velocityMean = _session?.velocity_mean ?? 0f;
        float turnMean = _session?.turn_duration?.mean ?? 0f;
        float turnMin = _session?.turn_duration?.min ?? 0f;

        var sbL = new StringBuilder();
        var sbR = new StringBuilder();

        sbL.AppendLine($"<b>Bouts</b> : {nBouts}");
        sbL.AppendLine($"<b>Laps</b>  : {nLaps}");
        sbL.AppendLine();
        sbL.AppendLine($"<b>Lap  mean</b> : {FmtSec(lapMean)}");
        sbL.AppendLine($"<b>Lap  min</b>  : {FmtSec(lapMin)}");
        sbL.AppendLine();
        sbL.AppendLine($"<b>Bout mean</b> : {FmtSec(boutMean)}");
        sbL.AppendLine($"<b>Bout min</b>  : {FmtSec(boutMin)}");
        sbL.AppendLine();
        sbL.AppendLine($"<b>Turn mean</b> : {FmtSec(turnMean)}");
        sbL.AppendLine($"<b>Turn min</b>  : {FmtSec(turnMin)}");

        sbR.AppendLine($"<b>SWOLF mean</b> : {FmtF(swolfMean)}");
        sbR.AppendLine($"<b>SWOLF min</b>  : {FmtF(swolfMin)}");
        sbR.AppendLine($"<b>SWOLF max</b>  : {FmtF(swolfMax)}");
        sbR.AppendLine();
        sbR.AppendLine($"<b># strokes</b>   : {nStrokes}");
        sbR.AppendLine($"<b>Stroke rate</b> : {FmtF(strokeRate)}");
        sbR.AppendLine($"<b>Stroke len</b>  : {FmtF(strokeLength)}");
        sbR.AppendLine($"<b>Stroke idx</b>  : {FmtF(strokeIndex)}");
        sbR.AppendLine();
        sbR.AppendLine($"<b>Vel mean</b>    : {FmtF(velocityMean)}");

        _sessionKpiLeft.text = sbL.ToString();
        _sessionKpiRight.text = sbR.ToString();
    }

    // ── Helpers d'estadística (toleren llistes buides) ───────────────────────
    static float Mean(IEnumerable<float> vs)
    {
        float s = 0f; int n = 0;
        foreach (var v in vs) { s += v; n++; }
        return n > 0 ? s / n : 0f;
    }
    static float Min(IEnumerable<float> vs)
    {
        bool any = false; float m = float.PositiveInfinity;
        foreach (var v in vs) { if (v < m) m = v; any = true; }
        return any ? m : 0f;
    }
    static float Max(IEnumerable<float> vs)
    {
        bool any = false; float m = float.NegativeInfinity;
        foreach (var v in vs) { if (v > m) m = v; any = true; }
        return any ? m : 0f;
    }

    // ── Llegenda comuna per als pies ─────────────────────────────────────────
    string BuildLegend((float val, Color c, string name)[] slices,
                       bool asPercent, string unit = "")
    {
        float total = 0f;
        foreach (var s in slices) total += Mathf.Max(0f, s.val);
        if (total <= 1e-6f) return "";

        var sb = new StringBuilder();
        int shown = 0;
        foreach (var s in slices)
        {
            if (s.val <= 0f) continue;
            string hex = ColorUtility.ToHtmlStringRGB(s.c);
            if (asPercent)
                sb.Append($"<color=#{hex}>■</color> {s.name} {(100f * s.val / total):F0}%  ");
            else
                sb.Append($"<color=#{hex}>■</color> {s.name} {s.val:F0}{unit}  ");
            shown++;
            if (shown >= 6) { sb.Append("…"); break; }
        }
        return sb.ToString();
    }

    // =========================================================================
    //  DIBUIX DE PIES
    // =========================================================================

    /// <summary>Dibuixa un pie circular amb les porcions donades.</summary>
    void DrawPie(Texture2D tex, (float val, Color c, string name)[] slices,
                 List<PieSlice> outSlices = null)
    {
        outSlices?.Clear();
        int W = tex.width, H = tex.height;
        ClearTex(tex, new Color(0, 0, 0, 0));

        float total = 0f;
        foreach (var s in slices) total += Mathf.Max(0f, s.val);
        if (total <= 1e-6f) { tex.Apply(); return; }

        int cx = W / 2, cy = H / 2;
        float radius = Mathf.Min(W, H) * 0.45f;
        float radiusSq = radius * radius;

        // Calcular angles acumulats (start, end) en radians, sentit horari des de dalt
        var ranges = new (float a0, float a1, Color c)[slices.Length];
        float acc = 0f;
        for (int i = 0; i < slices.Length; i++)
        {
            float frac = Mathf.Max(0f, slices[i].val) / total;
            ranges[i] = (acc, acc + frac * Mathf.PI * 2f, slices[i].c);
            if (outSlices != null && slices[i].val > 0f)
                outSlices.Add(new PieSlice
                {
                    a0 = acc,
                    a1 = acc + frac * Mathf.PI * 2f,
                    name = slices[i].name,
                    val = slices[i].val,
                    total = total
                });
            acc += frac * Mathf.PI * 2f;
        }

        for (int y = 0; y < H; y++)
        {
            float dy = y - cy;
            for (int x = 0; x < W; x++)
            {
                float dx = x - cx;
                float dsq = dx * dx + dy * dy;
                if (dsq > radiusSq) continue;

                // angle: 0 a dalt (atan2(x, -y) per anar en sentit horari)
                float ang = Mathf.Atan2(dx, -dy);  // (-π, π]
                if (ang < 0) ang += Mathf.PI * 2f;  // [0, 2π)

                Color col = new Color(0.5f, 0.5f, 0.5f, 1f);
                for (int s = 0; s < ranges.Length; s++)
                    if (ang >= ranges[s].a0 && ang < ranges[s].a1)
                    { col = ranges[s].c; break; }

                // Anti-aliasing molt suau a la vora
                float edgeDist = radius - Mathf.Sqrt(dsq);
                float alpha = Mathf.Clamp01(edgeDist);
                col.a = alpha;

                tex.SetPixel(x, y, col);
            }
        }

        // Línies divisòries blanques fines entre porcions
        var lineCol = new Color(1f, 1f, 1f, 0.55f);
        foreach (var r in ranges)
        {
            float ang = r.a0;
            float sx = Mathf.Sin(ang), sy = -Mathf.Cos(ang);
            int x1 = cx + Mathf.RoundToInt(sx * radius);
            int y1 = cy + Mathf.RoundToInt(sy * radius);
            DrawLine(tex, W, H, cx, cy, x1, y1, lineCol);
        }

        tex.Apply();
    }

    // =========================================================================
    //  DIBUIX: BARS PER LAP
    // =========================================================================

    void RedrawLapBars()
    {
        int W = _lapTex.width, H = _lapTex.height;
        ClearTex(_lapTex, new Color(0.07f, 0.09f, 0.13f, 1f));
        _lapBarRects.Clear();

        // Llista ordenada de laps (per bout, per lap)
        var laps = new List<LapSummaryBody>(_lapSummaries.Values);
        laps.Sort((a, b) =>
        {
            int cb = a.bout_idx.CompareTo(b.bout_idx);
            return cb != 0 ? cb : a.lap_idx.CompareTo(b.lap_idx);
        });

        if (laps.Count == 0) { _lapTex.Apply(); return; }

        // Valors de la mètrica
        var vals = new float[laps.Count];
        bool allZero = true;
        for (int i = 0; i < laps.Count; i++)
        {
            vals[i] = ExtractMetric(laps[i], _selectedMetric);
            if (Mathf.Abs(vals[i]) > 1e-6f) allZero = false;
        }

        // Rang
        float mn = 0f, mx = 0f;
        for (int i = 0; i < vals.Length; i++)
        {
            if (vals[i] < mn) mn = vals[i];
            if (vals[i] > mx) mx = vals[i];
        }
        if (mx == mn) mx = mn + 1f;

        int marginL = 32, marginR = 10, marginT = 14, marginB = 28;
        int plotW = W - marginL - marginR;
        int plotH = H - marginT - marginB;

        // Eix base (y=0 si mn<0)
        float zero = Mathf.Clamp(0f, mn, mx);
        int baselineY = marginB + Mathf.RoundToInt((zero - mn) / (mx - mn) * plotH);

        // Línia base
        for (int x = marginL; x < marginL + plotW; x++)
            _lapTex.SetPixel(x, baselineY, new Color(0.22f, 0.25f, 0.31f));

        // Barres
        int n = laps.Count;
        int barSlot = Mathf.Max(4, plotW / n);
        int barW = Mathf.Max(3, (int)(barSlot * 0.70f));

        // Mitjana
        float mean = 0f; int cnt = 0;
        for (int i = 0; i < n; i++) { mean += vals[i]; cnt++; }
        mean = cnt > 0 ? mean / cnt : 0f;
        int meanY = marginB + Mathf.RoundToInt((mean - mn) / (mx - mn) * plotH);

        for (int i = 0; i < n; i++)
        {
            var ls = laps[i];
            Color bc = BoutColor(ls.bout_idx);
            // Si hi ha barra seleccionada i no és aquesta, l'apaguem
            if (_selectedLapBar >= 0 && _selectedLapBar != i)
                bc = new Color(bc.r * 0.45f, bc.g * 0.45f, bc.b * 0.45f, 1f);

            int cx = marginL + i * barSlot + barSlot / 2;
            int left = cx - barW / 2;
            int right = cx + barW / 2;

            float v = vals[i];
            int topY = marginB + Mathf.RoundToInt((v - mn) / (mx - mn) * plotH);
            int yLo = Mathf.Min(baselineY, topY);
            int yHi = Mathf.Max(baselineY, topY);

            int xL = Mathf.Max(marginL, left);
            int xR = Mathf.Min(marginL + plotW - 1, right);
            for (int x = xL; x <= xR; x++)
                for (int y = yLo; y <= yHi; y++)
                    _lapTex.SetPixel(x, y, bc);

            // Si està seleccionada, contorn blanc
            if (_selectedLapBar == i)
            {
                var outline = Color.white;
                for (int x = xL; x <= xR; x++)
                { _lapTex.SetPixel(x, yLo, outline); _lapTex.SetPixel(x, yHi, outline); }
                for (int y = yLo; y <= yHi; y++)
                { _lapTex.SetPixel(xL, y, outline); _lapTex.SetPixel(xR, y, outline); }
            }

            _lapBarRects.Add(new LapBarRect
            {
                x0 = xL,
                x1 = xR,
                yLo = yLo,
                yHi = yHi,
                ls = ls,
                val = v
            });
        }

        // Línia de mitjana (vermell)
        if (!allZero)
        {
            var meanColor = new Color(0.91f, 0.30f, 0.24f, 1f);
            for (int x = marginL; x < marginL + plotW; x += 4)
                _lapTex.SetPixel(x, meanY, meanColor);
        }

        _lapTex.Apply();
    }

    float ExtractMetric(LapSummaryBody ls, LapMetric m)
    {
        switch (m)
        {
            case LapMetric.DurationLap: return ls.duration_s;
            case LapMetric.PushDur: return ls.phase_duration_abs?.push ?? 0f;
            case LapMetric.GlideDur: return ls.phase_duration_abs?.glide ?? 0f;
            case LapMetric.UWDur: return ls.phase_duration_abs?.uw ?? 0f;
            case LapMetric.SwimDur: return ls.phase_duration_abs?.swim ?? 0f;
            case LapMetric.NStrokes: return ls.n_strokes;
            case LapMetric.StrokeRate: return ls.stroke_rate;
            case LapMetric.NKicks: return ls.n_kicks;
            case LapMetric.KickRate: return ls.kick_rate;
            case LapMetric.Swolf: return ls.swolf;
            case LapMetric.PitchMean: return ls.pitch?.mean ?? 0f;
            case LapMetric.RollMean: return ls.roll?.mean ?? 0f;
            default: return 0f;
        }
    }

    static string MetricPrettyName(LapMetric m) => m switch
    {
        LapMetric.DurationLap => "Duración del lap (s)",
        LapMetric.PushDur => "Duración push (s)",
        LapMetric.GlideDur => "Duración glide (s)",
        LapMetric.UWDur => "Duración uw (s)",
        LapMetric.SwimDur => "Duración swim (s)",
        LapMetric.NStrokes => "# strokes",
        LapMetric.StrokeRate => "Stroke rate (str/s)",
        LapMetric.NKicks => "# kicks",
        LapMetric.KickRate => "Kick rate (kick/s)",
        LapMetric.Swolf => "SWOLF",
        LapMetric.PitchMean => "Pitch mean (°)",
        LapMetric.RollMean => "Roll mean (°)",
        _ => m.ToString()
    };

    Color BoutColor(int boutIdx) =>
        _boutPalette[((boutIdx % _boutPalette.Length) + _boutPalette.Length) % _boutPalette.Length];

    // =========================================================================
    //  HELPERS
    // =========================================================================

    static string FmtF(float? v) =>
        (!v.HasValue || float.IsNaN(v.Value) || v.Value == 0f) ? "—" : v.Value.ToString("F2");

    static string FmtSec(float? v) =>
        (!v.HasValue || float.IsNaN(v.Value) || v.Value == 0f) ? "—" : $"{v.Value:F2} s";

    Color GetPhaseColor(string name) => name switch
    {
        "push" => colorPush,
        "glide" => colorGlide,
        "uw" => colorUW,
        "swim" => colorSwim,
        "turn" => colorTurn,
        "full_lap" => colorFull,
        _ => new Color(0.5f, 0.5f, 0.5f, 0.4f)
    };

    // ── Dibuix low-level ──────────────────────────────────────────────────────

    static void ClearTex(Texture2D tex, Color bg)
    {
        var pixels = new Color[tex.width * tex.height];
        for (int i = 0; i < pixels.Length; i++) pixels[i] = bg;
        tex.SetPixels(pixels);
    }

    static void DrawLine(Texture2D tex, int W, int H, int x0, int y0, int x1, int y1, Color c)
    {
        int dx = Mathf.Abs(x1 - x0), dy = Mathf.Abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
        int err = dx - dy;
        while (true)
        {
            SetPx(tex, W, H, x0, y0, c);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 > -dy) { err -= dy; x0 += sx; }
            if (e2 < dx) { err += dx; y0 += sy; }
        }
    }

    static void SetPx(Texture2D tex, int W, int H, int x, int y, Color c)
    {
        if (x >= 0 && x < W && y >= 0 && y < H) tex.SetPixel(x, y, c);
    }

    // ── Factory UI ────────────────────────────────────────────────────────────

    static RectTransform CreateContainer(Transform parent, string name,
                                         Vector2 size, Vector2 pos)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size; rt.anchoredPosition = pos;
        return rt;
    }

    static RectTransform CreatePanel(Transform parent, string name,
                                     Vector2 size, Vector2 pos, Color color)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size; rt.anchoredPosition = pos;
        go.AddComponent<Image>().color = color;
        return rt;
    }

    static RawImage CreateRawImage(Transform parent, string name,
                                   Vector2 size, Vector2 pos, Texture2D tex)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size; rt.anchoredPosition = pos;
        var ri = go.AddComponent<RawImage>();
        ri.texture = tex;
        return ri;
    }

    static GameObject CreateLabel(Transform parent, string name, string text,
                                  Vector2 pos, Vector2 size, int fontSize, Color color,
                                  TextAlignmentOptions align = TextAlignmentOptions.TopLeft)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size; rt.anchoredPosition = pos;
        var t = go.AddComponent<TextMeshProUGUI>();
        t.text = text; t.fontSize = fontSize; t.color = color;
        t.alignment = align;
        t.textWrappingMode = TextWrappingModes.Normal;
        t.richText = true;
        return go;
    }

    /// <summary>Botó toggle amb color "on" (actiu) / fosc (inactiu). Retorna l'Image del fons.</summary>
    static Image CreateToggleButton(Transform parent, string name, string label,
                                    Vector2 pos, Vector2 size, Color tintOn, bool startOn,
                                    Action onClick, int fontSize = 13)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size; rt.anchoredPosition = pos;
        var img = go.AddComponent<Image>();
        img.color = startOn
            ? new Color(tintOn.r, tintOn.g, tintOn.b, 0.88f)
            : new Color(0.10f, 0.16f, 0.12f, 0.90f);
        var btn = go.AddComponent<Button>();
        btn.targetGraphic = img;
        btn.onClick.AddListener(() => onClick?.Invoke());
        btn.colors = new ColorBlock
        {
            normalColor = Color.white,
            highlightedColor = new Color(1f, 1f, 1f, 0.85f),
            pressedColor = new Color(0.80f, 0.80f, 0.80f, 1f),
            selectedColor = Color.white,
            disabledColor = new Color(0.5f, 0.5f, 0.5f, 0.5f),
            colorMultiplier = 1f,
            fadeDuration = 0.08f
        };
        CreateLabel(go.transform, "Lbl", label, Vector2.zero, size,
                    fontSize, Color.white, TextAlignmentOptions.Center);
        return img;
    }

    // =========================================================================
    //  INTERACTIVITAT (clic sobre RawImage)
    // =========================================================================

    static void AddClickHandler(GameObject go, Action<Vector2> onClick)
    {
        // Assegurar-nos que el RawImage rep raycasts
        var ri = go.GetComponent<RawImage>();
        if (ri != null) ri.raycastTarget = true;

        var trig = go.GetComponent<UnityEngine.EventSystems.EventTrigger>()
                ?? go.AddComponent<UnityEngine.EventSystems.EventTrigger>();
        var entry = new UnityEngine.EventSystems.EventTrigger.Entry
        { eventID = UnityEngine.EventSystems.EventTriggerType.PointerClick };
        entry.callback.AddListener(data =>
        {
            var ped = (UnityEngine.EventSystems.PointerEventData)data;
            var rt = (RectTransform)go.transform;
            if (RectTransformUtility.ScreenPointToLocalPointInRectangle(
                    rt, ped.position, ped.pressEventCamera, out Vector2 local))
            {
                // Coordenades 0..1 dins el rect (origen a baix-esquerra)
                Vector2 norm = new Vector2(
                    (local.x + rt.rect.width * 0.5f) / rt.rect.width,
                    (local.y + rt.rect.height * 0.5f) / rt.rect.height);
                onClick?.Invoke(norm);
            }
        });
        trig.triggers.Add(entry);
    }

    void OnPieClick(List<PieSlice> slices, RawImage img, TMP_Text info,
                    Vector2 norm, string kind)
    {
        if (slices == null || slices.Count == 0) { info.text = ""; return; }

        // Centre del pie (0.5, 0.5)
        float dx = norm.x - 0.5f;
        float dy = norm.y - 0.5f;
        float r = Mathf.Sqrt(dx * dx + dy * dy);
        if (r > 0.45f) { info.text = ""; return; }   // fora del cercle

        // Angle: 0 a dalt, sentit horari (igual que a DrawPie)
        float ang = Mathf.Atan2(dx, dy);              // (-π, π]
        if (ang < 0) ang += Mathf.PI * 2f;

        foreach (var s in slices)
        {
            if (ang >= s.a0 && ang < s.a1)
            {
                float pct = 100f * s.val / s.total;
                string unit = (kind == "fase" || kind == "bout" || kind == "lap") ? "s" : "";
                info.text = $"<b>{s.name}</b> · {s.val:F2}{unit} · {pct:F1}%";
                return;
            }
        }
        info.text = "";
    }

    void OnLapBarsClick(Vector2 norm)
    {
        if (_lapBarRects == null || _lapBarRects.Count == 0) return;

        int W = _lapTex.width, H = _lapTex.height;
        int px = Mathf.RoundToInt(norm.x * W);
        int py = Mathf.RoundToInt(norm.y * H);

        for (int i = 0; i < _lapBarRects.Count; i++)
        {
            var r = _lapBarRects[i];
            // Generosa zona de clic: tota la columna (qualsevol y dins el plot)
            if (px >= r.x0 && px <= r.x1)
            {
                _selectedLapBar = (_selectedLapBar == i) ? -1 : i;
                if (_selectedLapBar < 0)
                {
                    _lapInfo.text = "";
                }
                else
                {
                    var ls = r.ls;
                    _lapInfo.text =
                        $"<b>B{ls.bout_idx + 1} · L{ls.lap_idx + 1}</b> " +
                        $"({(string.IsNullOrEmpty(ls.stroke) ? "—" : ls.stroke)})  ·  " +
                        $"{MetricPrettyName(_selectedMetric)}: <b>{r.val:F2}</b>";
                }
                _lapDirty = true;
                return;
            }
        }

        // Clic fora de qualsevol barra → desselecciona
        _selectedLapBar = -1;
        _lapInfo.text = "";
        _lapDirty = true;
    }
}