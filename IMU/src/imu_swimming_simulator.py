"""
IMU Swimming Simulator
======================
Simulates AccX, AccY, AccZ, GyrX, GyrY, GyrZ from a sacrum-worn IMU
during a swimming session (anatomical frame).

Anatomical frame (sacrum):
    X → anterior-posterior, points FORWARD out of the chest (ventral)
    Y → longitudinal, points toward HEAD (cranial)
    Z → mediolateral, points to RIGHT arm

Gravity reference states:
    REST  (upright standing)  : [ax, ay, az] = [0, -g, 0]
    WATER (horizontal prone)  : [ax, ay, az] = [g,  0, 0]
    WATER (horizontal supine) : [ax, ay, az] = [-g, 0, 0]   <- backstroke

AccY behaviour (matches paper Figure 5):
    REST    : near -g (gravity opposes cranial axis when standing)
    PREBOUT : ramps from -g to 0 (swimmer lies into water)
    PUSH    : large positive peak (~10-11 m/s2)
    GLIDE   : decays exponentially toward 0
    STPR    : small positive (~0 to +0.5 m/s2)
    SWIM    : oscillates symmetrically around 0, amplitude +/-4.5 m/s2
    TURN    : approaches -g (hard deceleration into wall)

References:
    Hamidi Rad et al. (2021) Front. Bioeng. Biotechnol. 8:597738
    Hamidi Rad et al. (2021) Front. Bioeng. Biotechnol. 9:793302
"""

import numpy as np
import time
import random
from dataclasses import dataclass
from typing import List, Tuple
from enum import Enum
from collections import Counter, defaultdict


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
REST_TIME       = 30        # s   - rest between bouts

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


# ---------------------------------------------------------------------------
#  ENUMS
# ---------------------------------------------------------------------------

class Technique(Enum):
    FRONT_CRAWL  = "front_crawl"
    BREASTSTROKE = "breaststroke"
    BUTTERFLY    = "butterfly"
    BACKSTROKE   = "backstroke"


class Phase(Enum):
    REST    = "rest"
    PREBOUT = "prebout"
    PUSH    = "push"
    GLIDE   = "glide"
    STPR    = "stpr"
    SWIM    = "swim"
    TURN    = "turn"


# ---------------------------------------------------------------------------
#  DATA CLASSES
# ---------------------------------------------------------------------------

@dataclass
class IMUSample:
    t:  float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    phase:     str = ""
    technique: str = ""

    def __str__(self):
        return (
            f"t={self.t:7.3f}s | "
            f"Acc[{self.ax:+7.3f} {self.ay:+7.3f} {self.az:+7.3f}] | "
            f"Gyr[{self.gx:+7.2f} {self.gy:+7.2f} {self.gz:+7.2f}] | "
            f"{self.phase} / {self.technique}"
        )


@dataclass
class LapConfig:
    technique:   Technique
    lap_index:   int
    is_last_lap: bool


@dataclass
class BoutConfig:
    bout_index:    int
    laps:          List[LapConfig]
    bout_duration: float
    rest_after:    float


# ---------------------------------------------------------------------------
#  NOISE GENERATOR
# ---------------------------------------------------------------------------

class NoiseGenerator:
    """
    Es crea soroll "random" per l'acceleració i l'angulació de l'IMU
    """
    
    def __init__(self):
        self._an = ACC_NOISE_G
        self._gn = GYR_NOISE_DPS

    def acc(self, n: int = 1) -> np.ndarray:
        return np.random.normal(0, self._an, n)

    def gyr(self, n: int = 1) -> np.ndarray:
        return np.random.normal(0, self._gn, n)


# ---------------------------------------------------------------------------
#  PHASE SIGNAL GENERATOR
# ---------------------------------------------------------------------------

class PhaseGenerator:
    """
    All amplitudes specified in 'g' in the config block above.
    Internally computed in g, then multiplied by self._scale for output.
    """

    def __init__(self, fs: float, noise: NoiseGenerator, units: str = "g"):
        self.fs     = fs
        self.noise  = noise
        self._scale = GRAVITY if units == "ms2" else 1.0

    def _t(self, duration: float) -> np.ndarray:
        """ Es crea el vector de temps en funció de la durada"""
        return np.linspace(0, duration, max(1, int(duration * self.fs)))

    # -- REST ----------------------------------------------------------------
    def rest(self, duration: float) -> List[Tuple]:
        """
        Dempeus la gravetat està a y = -g. Estirat x = +g
          ax ~  0
          ay ~ -g   (REST_AY_G)
          az ~  0
        """
        t = self._t(duration)
        n = len(t)
        s = self._scale
        ax =  s * self.noise.acc(n)
        ay =  s * REST_AY_G + s * self.noise.acc(n)
        az =  s * self.noise.acc(n)
        gx = self.noise.gyr(n)
        gy = self.noise.gyr(n)
        gz = self.noise.gyr(n)
        return list(zip(t, ax, ay, az, gx, gy, gz))

    # -- PRE-BOUT ------------------------------------------------------------
    def prebout(self, duration: float, technique: Technique) -> List[Tuple]:
        """
        Swimmer lies into water. AccY ramps REST_AY_G -> PRE_BOUT_AY_G.
        AccX ramps 0 -> +g (prone) or -g (supine).
        """
        t  = self._t(duration)
        n  = len(t)
        s  = self._scale
        r  = t / duration                   # 0 -> 1

        grav_x = 1.0 if technique != Technique.BACKSTROKE else -1.0

        ay = s * (REST_AY_G + (PRE_BOUT_AY_G - REST_AY_G) * r) + s * self.noise.acc(n)
        ax = s * grav_x * r + s * self.noise.acc(n)
        az = s * self.noise.acc(n)
        gx = self.noise.gyr(n)
        gy = self.noise.gyr(n)
        gz = self.noise.gyr(n)
        return list(zip(t, ax, ay, az, gx, gy, gz))

    # -- PUSH ----------------------------------------------------------------
    def push(self, duration: float, technique: Technique) -> List[Tuple]:
        """
        Wall push-off.
        AccY: Gaussian peak centered at PUSH_PEAK_CENTER * duration.
              Peak value = PUSH_AY_PEAK_G (~1.05g ~ 10.3 m/s2).
              Starts and ends near 0 (swimmer already horizontal).
        AccX: steady at gravity (+g prone, -g supine).
        """
        t  = self._t(duration)
        n  = len(t)
        s  = self._scale

        mu  = PUSH_PEAK_CENTER * duration
        sig = PUSH_PEAK_WIDTH  * duration
        ay  = s * PUSH_AY_PEAK_G * np.exp(-((t - mu) ** 2) / (2 * sig ** 2))
        ay += s * self.noise.acc(n)

        grav_x = 1.0 if technique != Technique.BACKSTROKE else -1.0
        ax = s * grav_x + s * self.noise.acc(n)
        az = s * self.noise.acc(n)

        gy = 30 * np.sin(np.pi * t / duration) + self.noise.gyr(n)
        gx = self.noise.gyr(n)
        gz = 20 * np.sin(np.pi * t / duration) + self.noise.gyr(n)

        return list(zip(t, ax, ay, az, gx, gy, gz))

    # -- GLIDE ---------------------------------------------------------------
    def glide(self, duration: float, technique: Technique) -> List[Tuple]:
        """
        Passive glide. AccY decays from GLIDE_AY_START_G toward 0.
        AccX steady at gravity. No limb movement -> gyros near 0.
        """
        t  = self._t(duration)
        n  = len(t)
        s  = self._scale

        tau = duration / GLIDE_TAU_FRAC
        ay  = s * GLIDE_AY_START_G * np.exp(-t / tau) + s * self.noise.acc(n)

        grav_x = 1.0 if technique != Technique.BACKSTROKE else -1.0
        ax = s * grav_x + s * self.noise.acc(n)
        az = s * self.noise.acc(n)
        gx = self.noise.gyr(n)
        gy = self.noise.gyr(n)
        gz = self.noise.gyr(n)
        return list(zip(t, ax, ay, az, gx, gy, gz))

    # -- STPR ----------------------------------------------------------------
    def stpr(self, duration: float, technique: Technique) -> List[Tuple]:
        """
        Underwater dolphin kicks.
        AccX: oscillates +/-STPR_AX_OSC_G around gravity.
        AccY: small positive DC + tiny oscillation.
        GyrZ: dominant (pitching).
        """
        t  = self._t(duration)
        n  = len(t)
        s  = self._scale

        kf     = random.uniform(*STPR_KICK_HZ)
        grav_x = 1.0 if technique != Technique.BACKSTROKE else -1.0

        ax = s * (grav_x + STPR_AX_OSC_G * np.sin(2*np.pi*kf*t)) + s * self.noise.acc(n)
        ay = s * (STPR_AY_BASE_G + STPR_AY_OSC_G * np.sin(2*np.pi*kf*t))
        ay += s * self.noise.acc(n)
        az = s * 0.05 * np.sin(2*np.pi*kf*t) + s * self.noise.acc(n)

        gz = 80 * np.sin(2*np.pi*kf*t) + self.noise.gyr(n)
        gx = self.noise.gyr(n)
        gy = self.noise.gyr(n)
        return list(zip(t, ax, ay, az, gx, gy, gz))

    # -- SWIM ----------------------------------------------------------------
    def swim(self, duration: float, technique: Technique) -> List[Tuple]:
        """
        Active arm-cycle phase.

        AccY: pure sinusoid centered on SWIM_AY_OFFSET_G (=0),
              amplitude SWIM_AY_AMP_G.
              -> oscillates in [-4.5, +4.5] m/s2  (units=ms2, amp=0.46g)
              -> no DC bias; matches paper Fig.5 which shows AccY around 0

        AccX gravity baselines:
            prone  (crawl/breast/fly) : +g +/- SWIM_AX_OSC_G
            supine (backstroke)       : -g +/- SWIM_AX_OSC_G

        Butterfly vs Breaststroke distinction:
            Butterfly: extra sinusoid at BUTTERFLY_UNDULATION_HZ in AccX
                       (amplitude BUTTERFLY_UNDULATION_G) -> spectral peak ~0.5g
            Breaststroke: no extra undulation peak
        """
        t  = self._t(duration)
        n  = len(t)
        s  = self._scale

        if technique == Technique.FRONT_CRAWL:
            sr = random.uniform(*SWIM_SR_CRAWL)
            gx_base = 1.0
            ax = s*(gx_base + SWIM_AX_OSC_G * np.sin(2*np.pi*sr*t + np.pi/4))
            ax += s * self.noise.acc(n)
            ay = s*(SWIM_AY_OFFSET_G + SWIM_AY_AMP_G * np.sin(2*np.pi*sr*t))
            ay += s * self.noise.acc(n)
            az = s * 0.15 * np.sin(2*np.pi*sr*t + np.pi/2) + s * self.noise.acc(n)
            gy = random.uniform(*SWIM_GYRY_CRAWL) * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gx = 20 * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gz = 40 * np.sin(2*np.pi*sr*t + np.pi/3) + self.noise.gyr(n)

        elif technique == Technique.BACKSTROKE:
            sr = random.uniform(*SWIM_SR_BACK)
            gx_base = -1.0
            ax = s*(gx_base + SWIM_AX_OSC_G * np.sin(2*np.pi*sr*t))
            ax += s * self.noise.acc(n)
            ay = s*(SWIM_AY_OFFSET_G + SWIM_AY_AMP_G * np.sin(2*np.pi*sr*t))
            ay += s * self.noise.acc(n)
            az = s * 0.15 * np.sin(2*np.pi*sr*t + np.pi/2) + s * self.noise.acc(n)
            gy = random.uniform(*SWIM_GYRY_BACK) * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gx = 15 * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gz = 30 * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)

        elif technique == Technique.BREASTSTROKE:
            sr = random.uniform(*SWIM_SR_BREAST)
            gx_base = 1.0
            # NO undulation peak -> pure stroke oscillation
            ax = s*(gx_base + SWIM_AX_OSC_G * np.sin(2*np.pi*sr*t + np.pi/3))
            ax += s * self.noise.acc(n)
            ay = s*(SWIM_AY_OFFSET_G + SWIM_AY_AMP_G * np.sin(2*np.pi*sr*t))
            ay += s * self.noise.acc(n)
            az = s * 0.05 * np.sin(2*np.pi*sr*t) + s * self.noise.acc(n)
            gz = random.uniform(*SWIM_GYRZ_BREAST) * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gx = 20 * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gy = 30 * np.sin(2*np.pi*sr*t + np.pi/4) + self.noise.gyr(n)

        elif technique == Technique.BUTTERFLY:
            sr = random.uniform(*SWIM_SR_FLY)
            gx_base = 1.0
            # Extra undulation at BUTTERFLY_UNDULATION_HZ in AccX
            ax = s*(gx_base
                    + SWIM_AX_OSC_G * np.sin(2*np.pi*sr*t)
                    + BUTTERFLY_UNDULATION_G * np.sin(2*np.pi*BUTTERFLY_UNDULATION_HZ*t))
            ax += s * self.noise.acc(n)
            ay = s*(SWIM_AY_OFFSET_G + SWIM_AY_AMP_G * np.sin(2*np.pi*sr*t))
            ay += s * self.noise.acc(n)
            az = s * 0.05 * np.sin(2*np.pi*sr*t) + s * self.noise.acc(n)
            gz = random.uniform(*SWIM_GYRZ_FLY) * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gx = 25 * np.sin(2*np.pi*sr*t) + self.noise.gyr(n)
            gy = 40 * np.sin(2*np.pi*sr*t + np.pi/4) + self.noise.gyr(n)

        return list(zip(t, ax, ay, az, gx, gy, gz))

    # -- TURN ----------------------------------------------------------------
    def turn(self, duration: float, technique: Technique) -> List[Tuple]:
        """
        Wall turn. AccY -> -g (deceleration). AccX spike during rotation.
        """
        t  = self._t(duration)
        n  = len(t)
        s  = self._scale

        # AccY: sine dip toward TURN_AY_MIN_G
        ay = s * TURN_AY_MIN_G * np.sin(np.pi * t / duration) + s * self.noise.acc(n)

        # AccX: gravity + rotation spike
        grav_x = 1.0 if technique != Technique.BACKSTROKE else -1.0
        spike  = random.uniform(*TURN_AX_SPIKE_G)
        ax_sp  = spike * np.exp(-((t - 0.45*duration)**2) / (2*(0.18*duration)**2))
        ax = s * (grav_x + ax_sp) + s * self.noise.acc(n)

        az = s * 0.3 * np.sin(2*np.pi*1.5*t) + s * self.noise.acc(n)
        gx = 150 * np.sin(np.pi*t/duration) + self.noise.gyr(n)
        gy =  80 * np.sin(np.pi*t/duration) + self.noise.gyr(n)
        gz = 100 * np.sin(2*np.pi*t/duration) + self.noise.gyr(n)
        return list(zip(t, ax, ay, az, gx, gy, gz))


# ---------------------------------------------------------------------------
#  SESSION CONFIGURATOR
# ---------------------------------------------------------------------------

class SessionConfigurator:

    PHASE_DURATIONS = {
        Phase.PUSH:  (0.20, 0.35),
        Phase.GLIDE: (0.60, 1.20),
        Phase.STPR:  (1.00, 2.50),
        Phase.SWIM:  (10.0, 18.0),
        Phase.TURN:  (0.90, 1.40),
    }

    def __init__(self, n_bouts, laps_per_bout, bout_durations, rest_between):
        self.n_bouts        = n_bouts
        self.laps_per_bout  = laps_per_bout
        self.bout_durations = bout_durations
        self.rest_between   = rest_between

    def build(self) -> List[BoutConfig]:
        techniques = list(Technique)
        bouts = []
        for b in range(self.n_bouts):
            laps = [
                LapConfig(
                    technique   = random.choice(techniques),
                    lap_index   = i,
                    is_last_lap = (i == self.laps_per_bout - 1),
                )
                for i in range(self.laps_per_bout)
            ]
            rest_after = self.rest_between if b < self.n_bouts - 1 else 0.0
            bouts.append(BoutConfig(
                bout_index=b, laps=laps,
                bout_duration=self.bout_durations[b],
                rest_after=rest_after,
            ))
        return bouts

    def phase_duration(self, phase: Phase) -> float:
        lo, hi = self.PHASE_DURATIONS[phase]
        return random.uniform(lo, hi)


# ---------------------------------------------------------------------------
#  IMU SIMULATOR
# ---------------------------------------------------------------------------

class IMUSimulator:
    """
    Main class. Usage:
        imu = IMUSimulator(...).build()
        imu.stream(real_time=False, print_every_n=10, max_print_lines=200)
        arr = imu.get_array()   # (N, 7) numpy array
    """

    def __init__(self, fs, recording_time, n_bouts, laps_per_bout,
                 bout_durations, rest_time=30.0, units="g"):
        self.fs             = fs
        self.recording_time = recording_time
        self.units          = units
        self.noise          = NoiseGenerator()
        self.gen            = PhaseGenerator(fs, self.noise, units=units)
        self.config         = SessionConfigurator(
                                n_bouts, laps_per_bout, bout_durations, rest_time)
        self._samples: List[IMUSample] = []

    # -- BUILD ---------------------------------------------------------------
    def build(self) -> "IMUSimulator":
        bouts    = self.config.build()
        t_global = 0.0

        def _append(raw, phase_lbl, tech_lbl):
            nonlocal t_global
            for (_, ax, ay, az, gx, gy, gz) in raw:
                if t_global > self.recording_time:
                    return
                self._samples.append(IMUSample(
                    t=round(t_global, 6),
                    ax=round(float(ax), 5), ay=round(float(ay), 5),
                    az=round(float(az), 5), gx=round(float(gx), 5),
                    gy=round(float(gy), 5), gz=round(float(gz), 5),
                    phase=phase_lbl, technique=tech_lbl,
                ))
                t_global += 1.0 / self.fs

        # Initial rest (swimmer standing before first bout)
        print(f"\n  [Initial REST {REST_TIME}s]")
        _append(self.gen.rest(REST_TIME), Phase.REST.value, "none")

        for bout in bouts:
            print(f"\n  [Bout {bout.bout_index+1}]  {len(bout.laps)} laps")

            for lap_cfg in bout.laps:
                tech = lap_cfg.technique
                print(f"    Lap {lap_cfg.lap_index+1} — {tech.value}")

                # Pre-bout only before first lap of each bout
                if lap_cfg.lap_index == 0:
                    _append(self.gen.prebout(PRE_BOUT_DURATION_S, tech),
                            Phase.PREBOUT.value, tech.value)

                seq = [
                    (Phase.PUSH,  self.gen.push),
                    (Phase.GLIDE, self.gen.glide),
                    (Phase.STPR,  self.gen.stpr),
                    (Phase.SWIM,  self.gen.swim),
                ]
                if not lap_cfg.is_last_lap:
                    seq.append((Phase.TURN, self.gen.turn))

                for phase, gen_fn in seq:
                    dur = self.config.phase_duration(phase)
                    _append(gen_fn(dur, tech), phase.value, tech.value)

            if bout.rest_after > 0:
                print(f"    -> REST {bout.rest_after:.0f}s")
                _append(self.gen.rest(bout.rest_after), Phase.REST.value, "none")

        print(f"\n  Total samples : {len(self._samples)}")
        print(f"  Simulated time: {t_global:.2f}s")
        return self

    # -- STREAM --------------------------------------------------------------
    def stream(self, real_time=True, print_every_n=1, max_print_lines=None):
        if not self._samples:
            raise RuntimeError("Call build() first.")

        au = "m/s2" if self.units == "ms2" else "g"
        W  = 92
        print("\n" + "=" * W)
        print(f"  IMU STREAM  |  fs={self.fs}Hz  |  {len(self._samples)} samples  "
              f"|  every {print_every_n} sample(s)  |  acc in {au}")
        print("=" * W)
        print(f"  {'t(s)':>8}  |  "
              f"{'ax':>9} {'ay':>9} {'az':>9} ({au})  |  "
              f"{'gx':>8} {'gy':>8} {'gz':>8} (dps)  |  phase")
        print("-" * W)

        prev_phase = None
        printed    = 0
        dt         = 1.0 / self.fs

        for i, s in enumerate(self._samples):
            if s.phase != prev_phase:
                print(f"\n  -- {s.phase.upper():8s}  [{s.technique}]")
                prev_phase = s.phase

            if i % print_every_n == 0:
                print(f"  {s.t:8.3f}s |  "
                      f"{s.ax:+9.4f} {s.ay:+9.4f} {s.az:+9.4f}  |  "
                      f"{s.gx:+8.2f} {s.gy:+8.2f} {s.gz:+8.2f}  |  "
                      f"{s.phase}/{s.technique}")
                printed += 1

            if real_time:
                time.sleep(dt * print_every_n)

            if max_print_lines and printed >= max_print_lines:
                print(f"\n  ... [{len(self._samples) - i - 1} more samples not shown] ...")
                break

        print("\n" + "=" * W + "\n  STREAM END\n" + "=" * W)

    # -- ARRAY ---------------------------------------------------------------
    def get_array(self) -> np.ndarray:
        """Returns (N, 7) numpy array: [t, ax, ay, az, gx, gy, gz]"""
        return np.array([[s.t, s.ax, s.ay, s.az, s.gx, s.gy, s.gz]
                          for s in self._samples])

    @property
    def samples(self) -> List[IMUSample]:
        return self._samples

    # -- SUMMARY -------------------------------------------------------------
    def summary(self):
        arr    = self.get_array()
        au     = self.units
        labels = ["t",  "ax", "ay", "az", "gx",  "gy",  "gz"]
        units_ = ["s",  au,   au,   au,   "dps", "dps", "dps"]
        print("\n" + "=" * 65 + "\n  SESSION SUMMARY\n" + "=" * 65)
        for j, (lbl, u) in enumerate(zip(labels, units_)):
            c = arr[:, j]
            print(f"  {lbl:>4} ({u:>4}):  "
                  f"min={c.min():+8.3f}  max={c.max():+8.3f}  "
                  f"mean={c.mean():+8.3f}  std={c.std():7.3f}")

        pc = Counter(s.phase     for s in self._samples)
        tc = Counter(s.technique for s in self._samples)
        N  = len(self._samples)
        print("\n  Samples per phase:")
        for ph, cnt in sorted(pc.items()):
            print(f"    {ph:10s}: {cnt:6d}  ({cnt/N*100:.1f}%)")
        print("\n  Samples per technique:")
        for t_, cnt in sorted(tc.items()):
            print(f"    {t_:15s}: {cnt:6d}  ({cnt/N*100:.1f}%)")
        print("=" * 65)

    # -- PER-PHASE AccY STATS ------------------------------------------------
    def phase_stats(self):
        """Print AccY min/mean/max per phase. Use to verify tuning."""
        au      = "m/s2" if self.units == "ms2" else "g"
        buckets = defaultdict(list)
        for s in self._samples:
            buckets[s.phase].append(s.ay)
        print(f"\n  AccY ({au}) per phase  [use to verify config]:")
        for ph in ["rest","prebout","push","glide","stpr","swim","turn"]:
            if ph in buckets:
                a = np.array(buckets[ph])
                print(f"    {ph:10s}:  min={a.min():+7.3f}  "
                      f"max={a.max():+7.3f}  mean={a.mean():+7.3f}")
                
                
    # -- GROUND TRUTH --------------------------------------------------------
    def get_ground_truth(self):
        """
        Returns the per-sample phase labels and the start/end event indices,
        aligned with get_array() (same N, same order).

        Returns
        -------
        phase_labels : np.ndarray (N,) of str
            Phase tag of every sample ('rest','prebout','push','glide',
            'stpr','swim','turn').
        gt_events : dict[str, list[int]]
            Start indices using the SAME keys the detector produces, so the
            two can be compared directly:
              bout_starts, bout_ends, lap_starts, turn_starts,
              push_starts, glide_starts, uw_starts, swim_starts
            'uw_starts' corresponds to the simulator's 'stpr' phase.
            'lap_starts' is defined as the push start of each lap.
        """
        if not self._samples:
            raise RuntimeError("Call build() first.")

        labels = np.array([s.phase for s in self._samples], dtype=object)
        N = len(labels)

        events = {
            "bout_starts":  [],
            "bout_ends":    [],
            "lap_starts":   [],
            "turn_starts":  [],
            "push_starts":  [],
            "glide_starts": [],
            "uw_starts":    [],
            "swim_starts":  [],
        }

        # Map simulator phase -> detector event key for the micro phases
        phase_to_event = {
            "push":  "push_starts",
            "glide": "glide_starts",
            "stpr":  "uw_starts",     # underwater = stpr
            "swim":  "swim_starts",
            "turn":  "turn_starts",
        }

        # Walk the sample stream, detecting every phase transition.
        prev = None
        for i, ph in enumerate(labels):
            if ph != prev:
                # A new phase segment starts at index i
                if ph in phase_to_event:
                    events[phase_to_event[ph]].append(i)
                    # The push start of a lap is also the lap start
                    if ph == "push":
                        events["lap_starts"].append(i)
                prev = ph

        # Bouts: a bout is a maximal run of non-rest samples.
        active = labels != "rest"
        if active.any():
            # transitions into/out of activity
            diff = np.diff(active.astype(int))
            starts = list(np.where(diff == 1)[0] + 1)
            ends   = list(np.where(diff == -1)[0])      # last active idx
            if active[0]:
                starts = [0] + starts
            if active[-1]:
                ends = ends + [N - 1]
            events["bout_starts"] = [int(x) for x in starts]
            events["bout_ends"]   = [int(x) for x in ends]

        # Cast everything to plain int
        for k in events:
            events[k] = [int(x) for x in events[k]]

        return labels, events

