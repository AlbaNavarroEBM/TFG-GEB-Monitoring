using System;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

[Serializable]
public class ECGData
{
    public float[] ch1;
    // public float ch1;
    public float bpm1;
    public float rmssd1;
}

public class ECGReciver : MonoBehaviour
{
    public int port = 5005;

    UdpClient udpClient;
    Thread receiveThread;

    public ECGData latestData = new ECGData();
    public bool newDataAvailable = false;

    void Start()
    {
        udpClient = new UdpClient(port);
        receiveThread = new Thread(new ThreadStart(ReceiveData));
        receiveThread.IsBackground = true;
        receiveThread.Start();

        Debug.Log("UDP Receiver started on port " + port);
    }

    void ReceiveData()
    {
        IPEndPoint anyIP = new IPEndPoint(IPAddress.Any, port);

        while (true)
        {
            try
            {
                byte[] data = udpClient.Receive(ref anyIP);
                string json = Encoding.UTF8.GetString(data);

                ECGData received = JsonUtility.FromJson<ECGData>(json);

                if (received != null)
                {
                    latestData = received;
                    newDataAvailable = true;
                }
            }
            catch (Exception err)
            {
                Debug.Log(err.ToString());
            }
        }
    }

    void Update()
    {
        // Solo para comprobar que llegan datos
        Debug.Log("ECG: " + latestData.ch1 +
                  " BPM: " + latestData.bpm1 +
                  " RMSSD: " + latestData.rmssd1);
    }

    void OnApplicationQuit()
    {
        if (receiveThread != null)
            receiveThread.Abort();

        if (udpClient != null)
            udpClient.Close();
    }
}