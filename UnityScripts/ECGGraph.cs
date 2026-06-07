using UnityEngine;

public class ECGGraph : MonoBehaviour
{
    [Header("Referencia al receptor de datos")]
    public ECGReciver ecgReciver; // Arrastra aquí el GameObject ECGdata

    [Header("Configuración de la gráfica")]
    public int numPoints = 200;       // Número de puntos visibles
    public float graphWidth = 1.5f;   // Ancho de la gráfica en metros
    public float graphHeight = 0.4f;  // Alto de la gráfica en metros
    public float yOffset = 0f;        // Desplazamiento vertical

    [Header("Escala de la señal")]
    public float signalScale = 1.0f;  // Ajusta si la señal se ve muy grande/pequeña

    [Header("Texto de estadísticas")]
    public TMPro.TextMeshProUGUI statsText;

    private LineRenderer lineRenderer;
    private float[] ecgBuffer;
    private int bufferIndex = 0;
    private bool bufferFull = false;

    void Start()
    {
        // Inicializar el buffer circular
        ecgBuffer = new float[numPoints];

        // Configurar el LineRenderer
        lineRenderer = GetComponent<LineRenderer>();
        lineRenderer.positionCount = numPoints;
        lineRenderer.useWorldSpace = false; // Coordenadas locales
        lineRenderer.startWidth = 0.005f;
        lineRenderer.endWidth = 0.005f;

        // Asignar material si no tiene uno
        if (lineRenderer.material == null)
        {
            lineRenderer.material = new Material(Shader.Find("Unlit/Color"));
            lineRenderer.material.color = Color.green;
        }
    }

    void Update()
    {
        if (ecgReciver == null) return;
        if (!ecgReciver.newDataAvailable) return;
        //if (ecgReciver == null || ecgReciver.latestData.ch1 == null) return;
        //if (ecgReciver == null) return;

        // Leer el último valor ECG
        float[] samples = ecgReciver.latestData.ch1;
        if (samples == null) return;
        //float newSample = ecgReciver.latestData.ch1;

        // Guardar en el buffer circular
        foreach (float sample in samples)
        {
            ecgBuffer[bufferIndex] = sample;
            bufferIndex = (bufferIndex + 1) % numPoints;
            if (bufferIndex == 0) bufferFull = true;
        }
        //ecgBuffer[bufferIndex] = newSample;
        //bufferIndex = (bufferIndex + 1) % numPoints;
        //if (bufferIndex == 0) bufferFull = true;
        
        ecgReciver.newDataAvailable = false;
        
        // Redibujar la línea
        UpdateLineRenderer();

        if (statsText != null)
        {
            statsText.text = $"BPM: {ecgReciver.latestData.bpm1:F1}\n" +
                             $"RMSSD: {ecgReciver.latestData.rmssd1 * 1000:F1} ms";
        }
    }

    void UpdateLineRenderer()
    {
        int count = bufferFull ? numPoints : bufferIndex;
        if (count < 2) return;

        lineRenderer.positionCount = count;

        for (int i = 0; i < count; i++)
        {
            // Índice en el buffer (el más antiguo primero)
            int idx = bufferFull ? (bufferIndex + i) % numPoints : i;

            float x = ((float)i / (numPoints - 1)) * graphWidth - graphWidth / 2f;
            float y = ecgBuffer[idx] * signalScale * graphHeight + yOffset;

            lineRenderer.SetPosition(i, new Vector3(x, y, 0f));
        }
    }
}