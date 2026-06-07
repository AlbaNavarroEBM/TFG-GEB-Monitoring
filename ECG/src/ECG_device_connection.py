import pylsl
import math
import numpy as np
from datetime import datetime
import os
from src.unity_sockets import UnitySockets

class ConnectSensor():
    """
    Aquesta classe s'encarrega de connectarse a l'stream LSL del sensor i agafar les dades.
    IMPORTANT: Si no estem rebent dades, potser no tenim activat LSL de OpenSignals
    
    Inputs
    ------
    MAC : str
        Direcció de l'adreça MAC del dispositiu
    CHANNELS : list
        Llista dels índex dels canals dels quals volem adquirir informació
    output_path : str
        Path on volem que es guardin els .csv amb les dades obtingudes pel sensor
    plot_duration : int (default = 5 segons) 
        Segons visibles al plot
    update_interval : int (default = 60 ms)
        Interval d'actualització del gràfic. Cada 60ms es redibuixa el plot.
    pull_interval : int (default = 50)
        Interval de "consultar" l'stream LSL per recollir les dades. Cada 50ms es llegeixen dades de l'stream.
    file_name : str (default = "recording")
        .
    
    """
    def __init__(self, MAC : str, 
                 CHANNELS : list,
                 output_path : str, 
                 plot_duration : int = 5, 
                 update_interval : int = 60, 
                 pull_interval : int = 50, 
                 file_name : str = "recording",
                 UNITY_HOST : str = "127.0.0.1",
                 UNITY_PORT : int = 5005,
                 data_send  : str = "raw"):

        self.MAC = MAC
        self.data_send = data_send
        self.CHANNELS = CHANNELS
        self.plot_duration = plot_duration
        self.update_interval = update_interval
        self.pull_interval = pull_interval
        
        ### SOCKETS ####################################################################################################################
        self.UNITY_HOST = UNITY_HOST
        self.UNITY_PORT = UNITY_PORT
        self.unity_sockets = UnitySockets(host = self.UNITY_HOST, port = self.UNITY_PORT)
        ####################################################################################################################
        
        # cear carpeta "output" si no existeix
        os.makedirs(output_path, exist_ok = True)
        
        # -----------------------------
        # Iniciem un .csv per guardar les dades
        # -----------------------------
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(output_path,
                                     f"{file_name}_{timestamp}.csv")
        self.file = open(self.filename, "w")
        header = "timestamp, " + ",".join(f"ch{ch}" for ch in self.CHANNELS) + "\n"
        self.file.write(header)
        
        # -----------------------------
        # connectem amb el sensor
        # -----------------------------
        self.connect_bitalino()
        fs = self.info.nominal_srate() #frequency sample. obtingut d'open signals
        
        # Definim el Buffer (= memòria temporal on s'emmgaztemen les dades)
        # El buffer és necessari perquè les dades arriben en blocs "chunks" i així les podem processar juntes
        bufsize = int(2 * math.ceil(fs * self.plot_duration)) # número de mostres que hi caben en pantalla
        self.buffer = np.empty((bufsize, self.info.channel_count()), dtype=np.float32) # buffer = [mostres, channels]
        
        # Dades acumulades en pantalla
        self.xdata = {ch: np.array([]) for ch in self.CHANNELS}
        self.ydata = {ch: np.array([]) for ch in self.CHANNELS}
        
        self.last_bpm = {ch: 0.0 for ch in self.CHANNELS}
        self.last_rmssd = {ch: 0.0 for ch in self.CHANNELS}
        self.yfilt = {ch: np.array([]) for ch in self.CHANNELS}


    def connect_bitalino(self):   
        """
        Connecta amb l'stream LSL corresponent al sensor
        """ 
        
        print("Buscando stream de OpenSignals...")
        streams = pylsl.resolve_byprop("type", self.MAC) # es connecta als streams
        if not streams:
            raise RuntimeError("No se encontró el stream del BITalino")
        print("stream encontrado!")
        
        self.info = streams[0]
        
        # Crea l'objecte que rep les dades
        self.inlet = pylsl.StreamInlet( 
            self.info,
            max_buflen=self.plot_duration, #guarda només dades de 5s
            processing_flags=pylsl.proc_clocksync | pylsl.proc_dejitter, #sincronitza rellotges i suavitza errors de temps
            )
        
        
    def pull_data(self):
        """
        1) Extreu mostres de l'stream LSL 
        2) Guarda les dades en el CSV
        3) Actualitza els buffers de visualització 
        """
        # -----------------------------
        # 1) Extreu mostres de l'stream LSL
        # -----------------------------
        samples, timestamps = self.inlet.pull_chunk( # mira si hi ha dades noves en l'stream
            timeout=0.0,
            max_samples=self.buffer.shape[0],
            dest_obj=self.buffer,
        )

        if timestamps:
            ts = np.asarray(timestamps)
            samples = self.buffer[:ts.size, :]
            
            # -----------------------------
            # 2) Guarda les dades al CSV
            # -----------------------------
            for i in range(ts.size):
                row = [ts[i]] + [samples[i, ch] for ch in self.CHANNELS]
                line = ",".join(map(str,row))
                self.file.write(line + "\n")
            
            # -----------------------------
            # 3) Actualitza els buffers de visualització
            # -----------------------------
            # eliminar datos viejos
            mintime = pylsl.local_clock() - self.plot_duration
            
            for ch in self.CHANNELS:
                y = self.buffer[: ts.size, ch]
                keep = self.xdata[ch] >= mintime
                self.xdata[ch] = self.xdata[ch][keep]
                self.ydata[ch] = self.ydata[ch][keep]
                self.xdata[ch] = np.hstack((self.xdata[ch], ts))
                self.ydata[ch] = np.hstack((self.ydata[ch], y))          
            
            ### SOCKETS ####################################################################################################################
            # -----------------------------
            # 4) Envia l'última mostra de cada canal a Unity per UDP  ← NOU
            # -----------------------------
            data_to_send = {}
            for ch in self.CHANNELS:
                source = (self.yfilt[ch] if (self.data_send == "filtered" and len(self.yfilt[ch]) > 0)
                          else self.ydata[ch])
                if len(source) > 0:
                    N = 20
                    samples = source[-N:].tolist()
                    data_to_send[f"ch{ch}"] = samples
                    data_to_send[f"bpm{ch}"] = float(self.last_bpm[ch])
                    data_to_send[f"rmssd{ch}"] = float(self.last_rmssd[ch])
            
            if data_to_send:
                self.unity_sockets.send_ecg_data(data_to_send)
    
            ####################################################################################################################
    
    
    
    def close_file(self):
        """Funció per guardar i tancar el csv amb les dades del sensor"""
        
        if self.file:
            self.file.close()
            print(f"Archivo guardado como {self.filename}")
        
        ### SOCKETS ####################################################################################################################
        self.unity_sockets.close()  # ← NOU: tanquem el socket
        ####################################################################################################################
        
        