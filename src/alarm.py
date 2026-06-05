"""
alarm.py — Cross-Platform Alarm System for Driver Drowsiness Detection

Provides:
- Programmatic alarm sound generation (sine wave → WAV)
- Cross-platform playback (Windows winsound / playsound fallback)
- Non-blocking alarm in a separate thread (video feed stays responsive)
- Alarm start/stop control
"""

import os
import wave
import struct
import math
import threading
import time
import platform

# ============================================================
# Alarm Sound Generation
# ============================================================

# Path to the generated alarm WAV file
ALARM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALARM_FILE = os.path.join(ALARM_DIR, "alarm_sound.wav")


def generate_alarm_sound(filename=None, duration=2.0, frequency=800, sample_rate=44100):
    """
    Generate an alarm beep sound and save it as a WAV file.

    Creates a pulsing sine wave tone that sounds urgent and attention-grabbing.
    The tone alternates between two frequencies for a siren-like effect.

    Args:
        filename: Output WAV file path. Defaults to ALARM_FILE.
        duration: Duration in seconds
        frequency: Base frequency in Hz
        sample_rate: Audio sample rate in Hz
    """
    if filename is None:
        filename = ALARM_FILE

    n_samples = int(sample_rate * duration)
    samples = []

    for i in range(n_samples):
        t = i / sample_rate

        # Alternate between two frequencies for a siren effect
        # Switches every 0.25 seconds between 800Hz and 1200Hz
        if int(t * 4) % 2 == 0:
            freq = frequency
        else:
            freq = frequency * 1.5

        # Generate sine wave sample with envelope for smooth transitions
        envelope = min(1.0, t * 10) * min(1.0, (duration - t) * 10)  # Fade in/out
        sample = envelope * 0.8 * math.sin(2 * math.pi * freq * t)

        # Convert to 16-bit integer
        samples.append(int(sample * 32767))

    # Write WAV file
    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)          # Mono
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(sample_rate)
        for s in samples:
            wf.writeframes(struct.pack("<h", max(-32767, min(32767, s))))

    print(f"[ALARM] Generated alarm sound: {filename}")


def ensure_alarm_file():
    """
    Ensure the alarm sound file exists, generating it if necessary.

    Returns:
        Path to the alarm WAV file
    """
    if not os.path.exists(ALARM_FILE):
        generate_alarm_sound()
    return ALARM_FILE


# ============================================================
# Alarm Player (Cross-Platform, Non-Blocking)
# ============================================================

class AlarmPlayer:
    """
    Cross-platform, non-blocking alarm player.

    Plays the alarm sound in a loop on a separate thread so the
    main video processing loop is not blocked. Supports start/stop control.

    Usage:
        player = AlarmPlayer()
        player.start()   # Begin playing alarm
        player.stop()    # Stop the alarm
    """

    def __init__(self):
        self._playing = False
        self._thread = None
        self._stop_event = threading.Event()

    @property
    def is_playing(self):
        """Check if the alarm is currently playing."""
        return self._playing

    def start(self):
        """
        Start playing the alarm sound in a loop.

        If already playing, this is a no-op. The alarm runs in a background
        thread and loops until stop() is called.
        """
        if self._playing:
            return

        self._playing = True
        self._stop_event.clear()

        # Ensure we have an alarm file
        ensure_alarm_file()

        self._thread = threading.Thread(target=self._play_loop, daemon=True)
        self._thread.start()
        print("[ALARM] WARNING: Alarm started!")

    def stop(self):
        """
        Stop the alarm sound.

        Signals the playback thread to stop and waits for it to finish.
        """
        if not self._playing:
            return

        self._playing = False
        self._stop_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        print("[ALARM] Alarm stopped.")

    def _play_loop(self):
        """
        Internal method: continuously play alarm until stopped.

        Tries platform-specific methods first, then falls back to generic approaches.
        """
        system = platform.system()

        while not self._stop_event.is_set():
            try:
                if system == "Windows":
                    self._play_windows()
                else:
                    self._play_generic()
            except Exception as e:
                # If playback fails, use console beep as fallback
                print(f"\a")  # Terminal bell character
                self._stop_event.wait(0.5)

            # Short pause between loops
            self._stop_event.wait(0.3)

    def _play_windows(self):
        """
        Play alarm using Windows winsound module.

        winsound.PlaySound is blocking, but we run it in this thread.
        We use SND_FILENAME flag to play the WAV file directly.
        """
        try:
            import winsound
            winsound.PlaySound(
                ALARM_FILE,
                winsound.SND_FILENAME | winsound.SND_NOSTOP
            )
        except ImportError:
            self._play_generic()

    def _play_generic(self):
        """
        Play alarm using playsound library (cross-platform fallback).

        Falls back to simulated beeps if playsound is not available.
        """
        try:
            from playsound import playsound
            playsound(ALARM_FILE, block=True)
        except Exception:
            # Last resort: play a beep pattern using system beep
            self._play_beep_pattern()

    def _play_beep_pattern(self):
        """
        Generate beep pattern as a last-resort alarm.

        Uses system bell character and prints visual warning.
        """
        for _ in range(3):
            if self._stop_event.is_set():
                break
            print("\a", end="", flush=True)
            self._stop_event.wait(0.2)


# ============================================================
# Module-level convenience functions
# ============================================================

# Global alarm player instance
_alarm_player = AlarmPlayer()


def start_alarm():
    """Start the global alarm. Call when drowsiness is detected."""
    _alarm_player.start()


def stop_alarm():
    """Stop the global alarm. Call when driver becomes alert."""
    _alarm_player.stop()


def is_alarm_playing():
    """Check if the alarm is currently active."""
    return _alarm_player.is_playing


# Pre-generate alarm file on import
if __name__ == "__main__":
    # Test the alarm
    print("Testing alarm system...")
    generate_alarm_sound()
    start_alarm()
    time.sleep(5)
    stop_alarm()
    print("Alarm test complete.")
