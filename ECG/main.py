from src.ECG_visualization_plots import *
from src.ECG_device_connection import *
from src.ECG_filters import ECGRealTime
from src.unity_sockets import UnitySockets


# ============================
# CONFIG GENERAL
# ============================
MAC = "20:15:10:26:63:75"
CANALS = [1]
plot_duration = 5           # s visibles al plot
update_interval = 60        # ms — refresc gràfic
pull_interval = 50          # ms — lectura LSL
start_file_name = "recording"
output_path = r"\ECG\output"
unity_host = "127.0.0.1"
unity_port = 5007
FS = 100
ECG_DATA_SEND = "raw"           # "raw" o "filtered"
log_filename = os.path.join(
    output_path,
    f"filtered_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
)

# ============================
# PARÀMETRES ECG (paper Mallika 2025)
# ============================

# -- Ventana de processament ---------------------------------------
ecg_window_seconds = 5.0

# -- Baseline wander removal (paper p.2-3) -------------------------
ecg_highpass_cutoff = 0.5       # Hz
ecg_butter_order = 2
ecg_use_imodpoly = False        # afegeix IModPoly (paper p.3) — més lent
ecg_baseline_poly = 3
ecg_savgol_window = 5           # imparell
ecg_savgol_poly = 3
ecg_lowpass_cutoff = 50.0       # Hz
ecg_min_rr_sec = 0.3            # mpd — distància mínima entre picos
ecg_r_window_sec = 0.6
ecg_prominence_ratio = 0.3
ecg_rpeak_ratio_threshold = 0.7
ecg_invert_signal = False
ecg_show_all_peaks = True       # debug: marca tots els picos en groc


# ============================
# 1) SENSOR
# ============================
connectsensor = ConnectSensor(MAC=MAC,
                              CHANNELS=CANALS,
                              output_path=output_path,
                              plot_duration=plot_duration,
                              update_interval=update_interval,
                              pull_interval=pull_interval,
                              file_name=start_file_name,
                              UNITY_HOST=unity_host,
                              UNITY_PORT=unity_port,
                              data_send=ECG_DATA_SEND)

fs = connectsensor.info.nominal_srate()
print(f"Frequència de mostreig detectada: {fs} Hz, frequencia real:  {FS}Hz")


# ============================
# 3) VISUALITZACIÓ
# ============================
visualizationQT = VisualizationInPyQT(
    channels=CANALS,
    window_title="BITalino ECG",
    fs=FS,
    window_seconds = ecg_window_seconds,         
    highpass_cutoff = ecg_highpass_cutoff,         
    lowpass_cutoff = ecg_lowpass_cutoff,           
    butter_order = ecg_butter_order,             
    savgol_window = ecg_savgol_window,           
    savgol_poly  = ecg_savgol_poly,            
    use_imodpoly = ecg_use_imodpoly,            
    baseline_poly = ecg_baseline_poly,            
    min_peak_distance_sec = ecg_min_rr_sec   ,
    log_path=log_filename
    )
# ============================
# 4) TIMERS
# ============================
pull_timer = QtCore.QTimer()
pull_timer.timeout.connect(connectsensor.pull_data)
pull_timer.start(pull_interval)

plot_timer = QtCore.QTimer()
plot_timer.timeout.connect(lambda: visualizationQT.update_plot(connectsensor))
plot_timer.start(update_interval)


# ============================
# 5) EXECUCIÓ
# ============================
app = QtGui.QGuiApplication.instance()


def on_exit():
    connectsensor.close_file()
    visualizationQT.ecg_processor.close_log()


app.aboutToQuit.connect(on_exit)
app.exec_()