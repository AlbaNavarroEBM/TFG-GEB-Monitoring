from src.imu_swimming_simulator import *
import numpy as np


# ---------------------------------------------------------------------------
#  ENTRY POINT
# ---------------------------------------------------------------------------


# ===========================================================================
#  SIGNAL CONFIGURATION
#  All amplitudes are in 'g' units (will be scaled if UNITS="ms2").
#  Edit freely — these are the only values you need to change.
# ===========================================================================

UNITS = "ms2"       # "g"  -> values in g  (gravity = 1.0)
                    # "ms2"-> values in m/s2 (gravity = 9.81)

# -- Session layout ----------------------------------------------------------
FS              = 50        # Hz  - sampling frequency (500 for full realism)
RECORDING_TIME  = 300       # s   - total recording window
N_BOUTS         = 2         # number of swimming bouts
LAPS_PER_BOUT   = 2         # laps per bout (wall-to-wall each)
BOUT_DURATIONS  = [60, 80]  # s   - active swimming time per bout
REST_TIME       = 10        # s   - rest between bouts

# -- Noise -------------------------------------------------------------------
ACC_NOISE_G   = 0.02    # g    accelerometer white noise std
GYR_NOISE_DPS = 1.5     # deg/s gyroscope white noise std

# -- REST: swimmer standing upright ------------------------------------------
#    ax ~ 0,  ay ~ -g,  az ~ 0
REST_AY_G           = -1.0      # g  gravity on -Y when upright

# -- PRE-BOUT: swimmer entering water, transitioning to horizontal ------------
#    ay ramps from REST_AY_G toward 0
PRE_BOUT_DURATION_S = 2.0       # s  duration of transition
PRE_BOUT_AY_G       = 0.0       # g  AccY target when fully horizontal

# -- PUSH: wall push-off -----------------------------------------------------
#    ay: Gaussian peak, starts/ends at 0 (already horizontal before push)
PUSH_AY_PEAK_G      = 1.05      # g  peak AccY  (~10.3 m/s2)
PUSH_PEAK_CENTER    = 0.25      # fraction of phase duration
PUSH_PEAK_WIDTH     = 0.20      # Gaussian sigma as fraction of duration

# -- GLIDE: passive underwater glide -----------------------------------------
#    ay decays exponentially from GLIDE_AY_START_G toward 0
GLIDE_AY_START_G    = 0.10      # g  residual AccY at glide start
GLIDE_TAU_FRAC      = 2.0       # tau = duration / GLIDE_TAU_FRAC

# -- STPR: strokes preparation (dolphin kicks) --------------------------------
#    ax oscillates around gravity; ay small positive
STPR_AY_BASE_G      = 0.05      # g  AccY DC offset during kicks
STPR_AY_OSC_G       = 0.05      # g  AccY oscillation with kick
STPR_AX_OSC_G       = 0.20      # g  AccX oscillation amplitude around gravity
STPR_KICK_HZ        = (1.5, 2.5)# Hz kick frequency range [min, max]

# -- SWIM: active arm-cycle phase --------------------------------------------
#    ay oscillates symmetrically around 0: range [-AMP, +AMP]
SWIM_AY_AMP_G       = 0.46      # g  AccY amplitude  (0.46g ~ 4.5 m/s2)
SWIM_AY_OFFSET_G    = 0.0       # g  AccY DC offset (0 = symmetric)
SWIM_AX_OSC_G       = 0.20      # g  AccX oscillation around gravity

# Stroke rates per technique (Hz)  [min, max]
SWIM_SR_CRAWL       = (0.80, 1.10)
SWIM_SR_BACK        = (0.80, 1.00)
SWIM_SR_BREAST      = (0.60, 0.85)
SWIM_SR_FLY         = (0.70, 0.95)

# Gyro amplitudes (deg/s) [min, max]
SWIM_GYRY_CRAWL     = (200, 300)    # GyrY rolling - front crawl
SWIM_GYRY_BACK      = (180, 280)    # GyrY rolling - backstroke
SWIM_GYRZ_BREAST    = (180, 280)    # GyrZ pitching - breaststroke
SWIM_GYRZ_FLY       = (220, 320)    # GyrZ pitching - butterfly

# Butterfly undulation: extra spectral peak at ~1.5 Hz visible in AccX
BUTTERFLY_UNDULATION_HZ = 1.5
BUTTERFLY_UNDULATION_G  = 0.50      # g  amplitude (~4.9 m/s2)

# -- TURN: wall turn ---------------------------------------------------------
#    ay approaches -g; ax has spike above gravity
TURN_AY_MIN_G       = -1.00     # g  AccY trough (deceleration into wall)
TURN_AX_SPIKE_G     = (1.8, 2.2)# g  AccX spike amplitude above gravity

# ===========================================================================
#  END OF SIGNAL CONFIGURATION
# ===========================================================================


GRAVITY = 9.81   # m/s2 - physical constant, do not change


# -------------------------------------------
random.seed(42)
np.random.seed(42)
print("=" * 65)
print("  IMU SWIMMING SIMULATOR")
print("=" * 65)
print(f"  Units          : {UNITS}")
print(f"  Sampling freq  : {FS} Hz")
print(f"  Recording time : {RECORDING_TIME} s")
print(f"  Bouts          : {N_BOUTS}")
print(f"  Laps/bout      : {LAPS_PER_BOUT}")
print(f"  Bout durations : {BOUT_DURATIONS} s")
print(f"  Rest time      : {REST_TIME} s")
print("=" * 65)
print("\nBuilding session...")
imu = IMUSimulator(
    fs             = FS,
    recording_time = RECORDING_TIME,
    n_bouts        = N_BOUTS,
    laps_per_bout  = LAPS_PER_BOUT,
    bout_durations = BOUT_DURATIONS,
    rest_time      = REST_TIME,
    units          = UNITS,
).build()
imu.summary()
imu.phase_stats()
print("\nStreaming (real_time=False, 1/5 samples, max 250 lines)...")
imu.stream(real_time=False, print_every_n=5, max_print_lines=250)
data = imu.get_array()
print(f"\nArray shape : {data.shape}  -> [t, ax, ay, az, gx, gy, gz]")
print(f"First sample: {data[0]}")
print(f"Last  sample: {data[-1]}")
acc  = data[:, 1:4]
gyr  = data[:, 4:]
np.save(r"IMU\input_processing\acc.npy", acc)
np.save(r"IMU\input_processing\gyr.npy", gyr)
np.savetxt(r"IMU\input_processing\data_simulation.csv", data, delimiter=",")

# --- Ground truth (para evaluación cuantitativa de la detección) ---
phase_labels, gt_events = imu.get_ground_truth()
np.save(r"IMU\input_processing\gt_labels.npy", phase_labels)
np.savez(r"IMU\input_processing\gt_events.npz", **{k: np.array(v) for k, v in gt_events.items()})
print(f"\nGround truth saved: gt_labels.npy ({phase_labels.shape}) + gt_events.npz")
print("  GT event counts:", {k: len(v) for k, v in gt_events.items()})