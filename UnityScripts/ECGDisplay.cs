using UnityEngine;
using UnityEngine.UI;
using TMPro;
using System.Collections.Generic;

/// <summary>
/// Visualitzador d'ECG per a Meta Quest 3 (XR World Space Canvas).
/// Disseny inspirat en SwimmingAnalysisUI: construcció procedural de la UI,
/// gràfics dibuixats sobre Texture2D i panel de mètriques inferior.
///
/// Layout:
///   ┌───────────────────────────────────────────────────────┐
///   │  ECG Monitor                                          │
///   │  ┌──────────────┐   ╭───────────╮   ┌─────────────┐ │
///   │  │  Senyal ECG  │   │  ♥  BPM  │   │ Historial   │ │
///   │  │              │   │   XX.X    │   │    BPM      │ │
///   │  └──────────────┘   ╰───────────╯   └─────────────┘ │
///   │  ┌────────────────────────────────────────────────── │
///   │  │  BPM: XX.X     RMSSD: XX.X ms                    │
///   └───────────────────────────────────────────────────────┘
/// </summary>
public class ECGDisplay : MonoBehaviour
{
    // =========================================================================
    //  INSPECTOR
    // =========================================================================

    [Header("Receptor de dades")]
    public ECGReciver ecgReciver;

    [Header("Canvas")]
    public Canvas dashboardCanvas;

    // ── Layout principal ──────────────────────────────────────────────────────
    [Header("Layout - Background")]
    public Vector2 bgSize = new Vector2(1000, 520);
    public Vector2 bgPos = new Vector2(0, 0);
    public Color bgColor = new Color(0.06f, 0.08f, 0.12f, 0.97f);

    [Header("Layout - Title")]
    public Vector2 titlePos = new Vector2(0, 235f);
    public Vector2 titleSize = new Vector2(980, 44);
    public int titleFont = 22;

    // ── Grafic ECG (esquerra) ─────────────────────────────────────────────────
    [Header("Grafic ECG - posicio i mida")]
    public Vector2 ecgPanelPos = new Vector2(-340f, 50f);
    public Vector2 ecgGraphSize = new Vector2(340f, 200f);

    [Header("Grafic ECG - parametres")]
    public int ecgNumPoints = 200;
    public float ecgSignalScale = 1.0f;

    // ── Panel circular BPM (centre) ───────────────────────────────────────────
    [Header("Panel circular BPM")]
    public Vector2 bpmCirclePos = new Vector2(-250f, -155f);
    public float bpmCircleRadius = 95f;
    public int bpmCircleTexRes = 256;
    public int bpmValueFont = 38;
    public int bpmLabelFont = 13;

    // ── Grafic BPM historial (dreta) ─────────────────────────────────────────
    [Header("Grafic BPM - posicio i mida")]
    public Vector2 bpmPanelPos = new Vector2(340f, 50f);
    public Vector2 bpmGraphSize = new Vector2(340f, 200f);

    [Header("Grafic BPM - parametres")]
    public int bpmNumPoints = 60;
    public float bpmMin = 40f;
    public float bpmMax = 220f;

    // ── Panel de metriques ────────────────────────────────────────────────────
    [Header("Layout - Metrics Panel")]
    public Vector2 metricsPanelPos = new Vector2(250f, -155f);
    public Vector2 metricsPanelSize = new Vector2(460f, 190f);
    public int metricsFont = 26;

    // ── Textures ──────────────────────────────────────────────────────────────
    [Header("Texture resolution")]
    public int texW = 512;
    public int texH = 180;

    // ── Colors per zones BPM ─────────────────────────────────────────────────
    [Header("BPM Zone Colors")]
    public Color colorZone1 = new Color(0.00f, 0.80f, 0.20f);
    public Color colorZone2 = new Color(0.55f, 0.85f, 0.00f);
    public Color colorZone3 = new Color(1.00f, 0.90f, 0.00f);
    public Color colorZone4 = new Color(1.00f, 0.55f, 0.00f);
    public Color colorZone5 = new Color(1.00f, 0.25f, 0.15f);
    public Color colorZone6 = new Color(0.85f, 0.00f, 0.00f);
    public Color colorZone7 = new Color(0.65f, 0.30f, 1.00f);

    [Header("Graph colors")]
    public Color graphBg = new Color(0.08f, 0.10f, 0.15f, 1f);
    public Color gridColor = new Color(1f, 1f, 1f, 0.06f);
    public Color panelBg = new Color(0.10f, 0.13f, 0.18f, 0.95f);

    // =========================================================================
    //  ESTAT INTERN
    // =========================================================================

    float[] _ecgBuffer;
    int _ecgHead = 0;
    bool _ecgFull = false;

    Queue<float> _bpmHistory = new Queue<float>();

    Texture2D _ecgTex;
    Texture2D _bpmTex;
    RawImage _ecgImage;
    RawImage _bpmImage;

    Texture2D _circleTex;
    RawImage _circleImage;
    TMP_Text _bpmValueText;
    TMP_Text _heartText;

    TMP_Text _metricsText;
    TMP_Text _waitingText;

    bool _needsRedraw = false;

    // =========================================================================
    //  LIFECYCLE
    // =========================================================================

    void Start()
    {
        _ecgBuffer = new float[ecgNumPoints];
        EnsureCanvas();
        BuildUI();
    }

    void Update()
    {
        if (ecgReciver == null) return;

        float bpm = ecgReciver.latestData.bpm1;
        float rmssd = ecgReciver.latestData.rmssd1;
        Color zone = BpmToColor(bpm);

        UpdateMetricsText(bpm, rmssd, zone);
        UpdateBpmCircle(bpm, zone);

        if (!ecgReciver.newDataAvailable) return;

        float[] samples = ecgReciver.latestData.ch1;
        if (samples == null) return;

        foreach (float s in samples)
        {
            _ecgBuffer[_ecgHead] = s;
            _ecgHead = (_ecgHead + 1) % ecgNumPoints;
            if (_ecgHead == 0) _ecgFull = true;
        }

        _bpmHistory.Enqueue(bpm);
        while (_bpmHistory.Count > bpmNumPoints)
            _bpmHistory.Dequeue();

        ecgReciver.newDataAvailable = false;
        _needsRedraw = true;

        if (_waitingText != null && _waitingText.gameObject.activeSelf)
            _waitingText.gameObject.SetActive(false);

        if (_needsRedraw)
        {
            RedrawECG(zone);
            RedrawBPM(zone);
            _needsRedraw = false;
        }
    }

    // =========================================================================
    //  BUILD UI
    // =========================================================================

    void EnsureCanvas()
    {
        if (dashboardCanvas != null) return;

        var go = new GameObject("ECGCanvas");
        dashboardCanvas = go.AddComponent<Canvas>();
        dashboardCanvas.renderMode = RenderMode.WorldSpace;
        go.AddComponent<GraphicRaycaster>();

        var rt = go.GetComponent<RectTransform>();
        rt.sizeDelta = bgSize;
        rt.localScale = Vector3.one * 0.001f;

        Camera cam = Camera.main;
        go.transform.position = cam != null
            ? cam.transform.position + cam.transform.forward * 1.5f
            : new Vector3(0, 1.5f, 1.5f);
    }

    void BuildUI()
    {
        Transform root = dashboardCanvas.transform;

        RectTransform bg = CreatePanel(root, "BG", bgSize, bgPos, bgColor);

        // Titol
        CreateLabel(bg, "Title", "ECG Monitor",
                    titlePos, titleSize, titleFont,
                    Color.white, TextAlignmentOptions.Center);

        // Grafic ECG esquerra
        CreateLabel(bg, "LblECG", "Senyal ECG",
                    ecgPanelPos + new Vector2(0, ecgGraphSize.y * 0.5f + 18f),
                    new Vector2(ecgGraphSize.x, 26), 14,
                    new Color(0.7f, 0.7f, 0.7f), TextAlignmentOptions.Center);

        CreatePanel(bg, "PanelECG",
                    ecgGraphSize + new Vector2(6, 6),
                    ecgPanelPos, panelBg);

        _ecgTex = new Texture2D(texW, texH, TextureFormat.RGBA32, false);
        ClearTex(_ecgTex);
        _ecgImage = CreateRawImage(bg, "GraphECG", ecgGraphSize, ecgPanelPos, _ecgTex);

        // Panel circular BPM centre
        BuildBpmCirclePanel(bg);

        // Grafic historial BPM dreta
        CreateLabel(bg, "LblBPMHist", "Historial BPM",
                    bpmPanelPos + new Vector2(0, bpmGraphSize.y * 0.5f + 18f),
                    new Vector2(bpmGraphSize.x, 26), 14,
                    new Color(0.7f, 0.7f, 0.7f), TextAlignmentOptions.Center);

        CreatePanel(bg, "PanelBPM",
                    bpmGraphSize + new Vector2(6, 6),
                    bpmPanelPos, panelBg);

        _bpmTex = new Texture2D(texW, texH, TextureFormat.RGBA32, false);
        ClearTex(_bpmTex);
        _bpmImage = CreateRawImage(bg, "GraphBPM", bpmGraphSize, bpmPanelPos, _bpmTex);

        // Panel de metriques
        BuildMetricsPanel(bg);

        // Text d'espera
        _waitingText = CreateLabel(bg, "Waiting",
            "Esperant dades ECG...",
            Vector2.zero,
            new Vector2(bgSize.x - 40, 50), 18,
            new Color(0.5f, 0.5f, 0.5f),
            TextAlignmentOptions.Center).GetComponent<TMP_Text>();
    }

    void BuildBpmCirclePanel(RectTransform parent)
    {
        float diameter = bpmCircleRadius * 2f;
        Vector2 size = new Vector2(diameter, diameter);

        // Textura circular de fons
        _circleTex = new Texture2D(bpmCircleTexRes, bpmCircleTexRes,
                                    TextureFormat.RGBA32, false);
        DrawCircleTexture(_circleTex, panelBg, Color.clear);
        _circleTex.Apply();

        _circleImage = CreateRawImage(parent, "BpmCircle", size, bpmCirclePos, _circleTex);

        // Etiqueta "BPM" a la part superior del cercle
        CreateLabel(parent, "LblBpmTitle", "BPM",
                    bpmCirclePos + new Vector2(0, bpmCircleRadius * 0.50f),
                    new Vector2(diameter, 28), bpmLabelFont,
                    new Color(0.6f, 0.85f, 1f),
                    TextAlignmentOptions.Center);

        // Icona de cor gran (ocupa la meitat superior del cercle)
        _heartText = CreateLabel(parent, "HeartIcon", "\u2665",
                    bpmCirclePos + new Vector2(0, bpmCircleRadius * 0.18f),
                    new Vector2(diameter, Mathf.RoundToInt(diameter * 0.6f)), 72,
                    new Color(0.9f, 0.15f, 0.15f),
                    TextAlignmentOptions.Center).GetComponent<TMP_Text>();

        // Valor numeric BPM sota el cor
        _bpmValueText = CreateLabel(parent, "BpmValue", "--",
                    bpmCirclePos + new Vector2(0, -bpmCircleRadius * 0.52f),
                    new Vector2(diameter, 52), bpmValueFont,
                    Color.white,
                    TextAlignmentOptions.Center).GetComponent<TMP_Text>();
    }

    void BuildMetricsPanel(RectTransform parent)
    {
        RectTransform panel = CreatePanel(parent, "MetricsPanel",
                                          metricsPanelSize,
                                          metricsPanelPos,
                                          panelBg);

        CreateLabel(panel, "MetricsTitle", "Variabilitat cardíaca",
                    new Vector2(0, metricsPanelSize.y * 0.5f - 14),
                    new Vector2(metricsPanelSize.x - 20, 22),
                    12, new Color(0.6f, 0.85f, 1f),
                    TextAlignmentOptions.Center);

        _metricsText = CreateLabel(panel, "MetricsText", "--",
                                    new Vector2(0, -6),
                                    new Vector2(metricsPanelSize.x - 20,
                                                metricsPanelSize.y - 36),
                                    metricsFont,
                                    Color.white,
                                    TextAlignmentOptions.Center)
                       .GetComponent<TMP_Text>();
    }

    // =========================================================================
    //  ACTUALITZACIO PANEL CIRCULAR BPM
    // =========================================================================

    void UpdateBpmCircle(float bpm, Color zone)
    {
        if (_bpmValueText == null) return;

        _bpmValueText.text = bpm > 0f ? $"{bpm:F0}" : "--";
        _bpmValueText.color = zone;

        if (_heartText != null)
            _heartText.color = zone;

        // Redibuixa el cercle amb l'anell del color de zona actual
        DrawCircleTexture(_circleTex, panelBg, zone);
        _circleTex.Apply();
        if (_circleImage != null) _circleImage.texture = _circleTex;
    }

    // Dibuixa una textura circular: fons interior + anell de color exterior
    void DrawCircleTexture(Texture2D tex, Color bg, Color ringColor)
    {
        int res = tex.width;
        float half = res * 0.5f;
        float outerR = half - 1f;
        float ringW = outerR * 0.08f;          // gruix de l'anell = 8% del radi
        float innerR = outerR - ringW;
        bool hasRing = ringColor != Color.clear;

        Color[] pixels = new Color[res * res];
        for (int y = 0; y < res; y++)
            for (int x = 0; x < res; x++)
            {
                float dx = x - half + 0.5f;
                float dy = y - half + 0.5f;
                float dist = Mathf.Sqrt(dx * dx + dy * dy);

                if (dist > outerR)
                    pixels[y * res + x] = Color.clear;
                else if (hasRing && dist > innerR)
                    pixels[y * res + x] = new Color(
                        ringColor.r, ringColor.g, ringColor.b, 0.9f);
                else
                    pixels[y * res + x] = bg;
            }
        tex.SetPixels(pixels);
    }

    // =========================================================================
    //  DIBUIX DE GRAFICS
    // =========================================================================

    void RedrawECG(Color lineColor)
    {
        if (_ecgTex == null) return;

        int count = _ecgFull ? ecgNumPoints : _ecgHead;
        if (count < 2) { ClearTex(_ecgTex); _ecgTex.Apply(); return; }

        float[] ordered = new float[count];
        int start = _ecgFull ? _ecgHead % ecgNumPoints : 0;
        for (int i = 0; i < count; i++)
            ordered[i] = _ecgBuffer[(start + i) % ecgNumPoints];

        ClearTex(_ecgTex);
        int W = _ecgTex.width, H = _ecgTex.height, margin = 10;
        DrawGrid(_ecgTex, W, H, margin, 3);

        float mn = float.MaxValue, mx = float.MinValue;
        foreach (float v in ordered) { mn = Mathf.Min(mn, v); mx = Mathf.Max(mx, v); }
        float range = mx - mn;
        if (range < 1e-5f) range = 1f;
        range /= ecgSignalScale;

        int prevX = -1, prevY = -1;
        for (int i = 0; i < count; i++)
        {
            int px = Mathf.RoundToInt((float)i / (count - 1) * (W - 1));
            int py = margin + Mathf.RoundToInt((ordered[i] - mn) / range * (H - 2 * margin));
            py = Mathf.Clamp(py, 0, H - 1);
            if (prevX >= 0) DrawLine(_ecgTex, W, H, prevX, prevY, px, py, lineColor);
            else SetPx(_ecgTex, W, H, px, py, lineColor);
            prevX = px; prevY = py;
        }

        _ecgTex.Apply();
        if (_ecgImage != null) _ecgImage.texture = _ecgTex;
    }

    void RedrawBPM(Color lineColor)
    {
        if (_bpmTex == null) return;

        float[] values = new float[_bpmHistory.Count];
        _bpmHistory.CopyTo(values, 0);
        int count = values.Length;
        if (count < 2) { ClearTex(_bpmTex); _bpmTex.Apply(); return; }

        ClearTex(_bpmTex);
        int W = _bpmTex.width, H = _bpmTex.height, margin = 10;
        DrawGrid(_bpmTex, W, H, margin, 3);

        float tZone = Mathf.InverseLerp(bpmMin, bpmMax, values[count - 1]);
        int yZone = margin + Mathf.RoundToInt(tZone * (H - 2 * margin));
        Color zoneHL = new Color(lineColor.r, lineColor.g, lineColor.b, 0.12f);
        for (int py = Mathf.Max(0, yZone - 8); py <= Mathf.Min(H - 1, yZone + 8); py++)
            for (int px = 0; px < W; px++)
            {
                Color ex = _bpmTex.GetPixel(px, py);
                _bpmTex.SetPixel(px, py, Color.Lerp(ex, zoneHL, zoneHL.a));
            }

        int prevX = -1, prevY = -1;
        for (int i = 0; i < count; i++)
        {
            float t = Mathf.InverseLerp(bpmMin, bpmMax, values[i]);
            int px = Mathf.RoundToInt((float)i / (bpmNumPoints - 1) * (W - 1));
            int py = margin + Mathf.RoundToInt(t * (H - 2 * margin));
            py = Mathf.Clamp(py, 0, H - 1);
            if (prevX >= 0) DrawLine(_bpmTex, W, H, prevX, prevY, px, py, lineColor);
            else SetPx(_bpmTex, W, H, px, py, lineColor);
            prevX = px; prevY = py;
        }

        float tLast = Mathf.InverseLerp(bpmMin, bpmMax, values[count - 1]);
        int dotX = Mathf.RoundToInt((float)(count - 1) / (bpmNumPoints - 1) * (W - 1));
        int dotY = margin + Mathf.RoundToInt(tLast * (H - 2 * margin));
        DrawDot(_bpmTex, W, H, dotX, dotY, 4, lineColor);

        _bpmTex.Apply();
        if (_bpmImage != null) _bpmImage.texture = _bpmTex;
    }

    // =========================================================================
    //  METRIQUES
    // =========================================================================

    void UpdateMetricsText(float bpm, float rmssd, Color c)
    {
        if (_metricsText == null) return;
        _metricsText.color = c;
        _metricsText.text =
            $"<size=15>RMSSD</size>\n<b>{rmssd * 1000f:F1} ms</b>";
    }

    // =========================================================================
    //  MAPEO BPM -> COLOR
    // =========================================================================

    Color BpmToColor(float bpm)
    {
        if (bpm < 150f) return colorZone1;
        if (bpm < 160f) return colorZone2;
        if (bpm < 170f) return colorZone3;
        if (bpm < 180f) return colorZone4;
        if (bpm < 190f) return colorZone5;
        if (bpm < 200f) return colorZone6;
        return colorZone7;
    }

    // =========================================================================
    //  HELPERS DE DIBUIX
    // =========================================================================

    void ClearTex(Texture2D tex)
    {
        var pixels = new Color[tex.width * tex.height];
        for (int i = 0; i < pixels.Length; i++) pixels[i] = graphBg;
        tex.SetPixels(pixels);
    }

    void DrawGrid(Texture2D tex, int W, int H, int margin, int lines)
    {
        for (int l = 1; l <= lines; l++)
        {
            int py = margin + Mathf.RoundToInt((float)l / (lines + 1) * (H - 2 * margin));
            for (int px = 0; px < W; px++)
            {
                Color ex = tex.GetPixel(px, py);
                tex.SetPixel(px, py, Color.Lerp(ex, gridColor, gridColor.a * 5f));
            }
        }
    }

    static void DrawLine(Texture2D tex, int W, int H,
                         int x0, int y0, int x1, int y1, Color c)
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

    static void DrawDot(Texture2D tex, int W, int H, int cx, int cy, int r, Color c)
    {
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++)
                if (dx * dx + dy * dy <= r * r)
                    SetPx(tex, W, H, cx + dx, cy + dy, c);
    }

    static void SetPx(Texture2D tex, int W, int H, int x, int y, Color c)
    {
        if (x >= 0 && x < W && y >= 0 && y < H) tex.SetPixel(x, y, c);
    }

    // =========================================================================
    //  FACTORY UI HELPERS
    // =========================================================================

    static RectTransform CreatePanel(Transform parent, string name,
                                     Vector2 size, Vector2 pos, Color color)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size;
        rt.anchoredPosition = pos;
        go.AddComponent<Image>().color = color;
        return rt;
    }

    static RawImage CreateRawImage(Transform parent, string name,
                                   Vector2 size, Vector2 pos, Texture2D tex)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size;
        rt.anchoredPosition = pos;
        var ri = go.AddComponent<RawImage>();
        ri.texture = tex;
        return ri;
    }

    static GameObject CreateLabel(Transform parent, string name, string text,
                                   Vector2 pos, Vector2 size,
                                   int fontSize, Color color,
                                   TextAlignmentOptions align = TextAlignmentOptions.TopLeft)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var rt = go.AddComponent<RectTransform>();
        rt.sizeDelta = size;
        rt.anchoredPosition = pos;
        var t = go.AddComponent<TextMeshProUGUI>();
        t.text = text;
        t.fontSize = fontSize;
        t.color = color;
        t.alignment = align;
        t.textWrappingMode = TextWrappingModes.Normal;
        return go;
    }
}