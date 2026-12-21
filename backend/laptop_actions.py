import ctypes
import subprocess
import sys
import time
import datetime
import os
import threading

IS_WINDOWS = sys.platform == "win32"

# We only wrap pywhatkit in a try-except because it is a third-party module 
# that might need to be pip installed by the user.
try:
    import pywhatkit
    PYWHATKIT_OK = True
except ImportError:
    PYWHATKIT_OK = False


def mute_system_volume():
    """Mutes the Windows system volume by simulating the Volume Mute media key."""
    if not IS_WINDOWS:
        return
    VK_VOLUME_MUTE = 0xAD
    # Press
    ctypes.windll.user32.keybd_event(VK_VOLUME_MUTE, 0, 0, 0)
    # Release
    ctypes.windll.user32.keybd_event(VK_VOLUME_MUTE, 0, 2, 0)


def dim_screen_brightness():
    """Dims the Windows screen brightness to 0% using PowerShell/WMI."""
    if not IS_WINDOWS:
        return
    cmd = '(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, 0)'
    try:
        subprocess.run(["powershell", "-Command", cmd], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception as e:
        print(f"Failed to dim screen: {e}")


def pause_media():
    """Pauses currently playing media by simulating the Play/Pause media key."""
    if not IS_WINDOWS:
        return
    VK_MEDIA_PLAY_PAUSE = 0xB3
    # Press
    ctypes.windll.user32.keybd_event(VK_MEDIA_PLAY_PAUSE, 0, 0, 0)
    # Release
    ctypes.windll.user32.keybd_event(VK_MEDIA_PLAY_PAUSE, 0, 2, 0)


def lock_screen():
    """Locks the Windows workstation immediately."""
    if not IS_WINDOWS:
        return
    try:
        ctypes.windll.user32.LockWorkStation()
    except Exception as e:
        print(f"Failed to lock screen: {e}")


class ActionCooldownManager:
    """Manages cooldowns for different system actions to prevent spamming."""
    def __init__(self):
        self._last_trigger_times = {}

    def can_trigger(self, action_id: str, cooldown_sec: int) -> bool:
        now = time.time()
        last_time = self._last_trigger_times.get(action_id, 0)
        if now - last_time < cooldown_sec:
            return False
        self._last_trigger_times[action_id] = now
        return True

# Global instance of the cooldown manager
_COOLDOWN_MGR = ActionCooldownManager()

def trigger_sleep_actions():
    """Trigger Sleeping actions safely — with cooldown to force lock & 0% brightness.
    
    NOW INCLUDES lock_screen() as requested by the user.
    """
    if not _COOLDOWN_MGR.can_trigger("sleep_actions", 120):
        print(f"SLEEP ACTIONS SKIPPED — cooldown active.")
        return

    print("TRIGGERING SYSTEM SLEEP ACTIONS: Mute, Pause, 0% Brightness, LOCK...")
    mute_system_volume()
    pause_media()
    set_screen_brightness(0)  # Total darkness as requested
    lock_screen()             # Lock immediately as requested


def set_screen_brightness(level: int):
    """Sets the Windows screen brightness to a specific percentage (0-100) using PowerShell/WMI."""
    if not IS_WINDOWS:
        return
    cmd = f'(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, {level})'
    try:
        subprocess.run(["powershell", "-Command", cmd], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception as e:
        print(f"Failed to set screen brightness to {level}%: {e}")


def set_volume_full():
    """Unmutes and sets the Windows system volume to maximum using media keys."""
    if not IS_WINDOWS:
        return
    # First, ensure it's unmuted (toggle mute off if currently muted)
    # We'll send Volume Up keys repeatedly to guarantee max volume
    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_UP = 0xAF
    # Unmute first (press mute twice to ensure unmuted state, or use nircmd)
    # Safest approach: set volume via PowerShell
    try:
        # Use PowerShell to unmute and set volume directly via COM instead of spamming keys
        ps_cmd = (
            "$obj = New-Object -ComObject WScript.Shell; "
            "for($i=0; $i -lt 50; $i++) { $obj.SendKeys([char]175) }" # Optimized for speed
        )
        # We use Popen with CREATE_NO_WINDOW to ensure it stays in background
        subprocess.Popen(["powershell", "-Command", ps_cmd], creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception as e:
        # Fallback: use keybd_event to press Volume Up many times
        print(f"PowerShell volume failed ({e}), using keybd_event fallback")
        # Unmute
        ctypes.windll.user32.keybd_event(VK_VOLUME_MUTE, 0, 0, 0)
        ctypes.windll.user32.keybd_event(VK_VOLUME_MUTE, 0, 2, 0)
        time.sleep(0.05)
        ctypes.windll.user32.keybd_event(VK_VOLUME_MUTE, 0, 0, 0)
        ctypes.windll.user32.keybd_event(VK_VOLUME_MUTE, 0, 2, 0)
        time.sleep(0.05)
        # Blast volume up
        for _ in range(50):
            ctypes.windll.user32.keybd_event(VK_VOLUME_UP, 0, 0, 0)
            ctypes.windll.user32.keybd_event(VK_VOLUME_UP, 0, 2, 0)
            time.sleep(0.01)


def restore_after_sleep():
    """Restores system after Sleeping mode — brightness to 80% and volume to manageable level."""
    if not _COOLDOWN_MGR.can_trigger("restore_after_sleep", 30):
        return
    print("RESTORING SYSTEM AFTER SLEEP: Brightness→80%, Volume→Up")
    set_screen_brightness(80)
    set_volume_full()


def trigger_drowsy_actions():
    """OS actions for Drowsy state - Maximize volume and speak."""
    if not IS_WINDOWS:
        return
    if not _COOLDOWN_MGR.can_trigger("drowsy_voice", 45):
        return
    print("TRIGGERING DROWSY ACTIONS...")
    cmd = "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak('Warning! You are getting drowsy. Please take a break.')"
    subprocess.Popen(["powershell", "-Command", cmd], creationflags=subprocess.CREATE_NO_WINDOW)


def trigger_focused_actions():
    """OS actions for Focused state — sets brightness to 80% and volume to full."""
    if not IS_WINDOWS:
        return
    if not _COOLDOWN_MGR.can_trigger("focused_actions", 60):
        return
    print("TRIGGERING FOCUSED ACTIONS: 80% Brightness, Volume Full...")
    
    # 1. Set Brightness
    set_screen_brightness(80)
    
    # 2. Set Volume
    set_volume_full()
    
    # 3. Voice TTS
    cmd = "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak('Focused mode active. System is optimized.')"
    subprocess.Popen(["powershell", "-Command", cmd], creationflags=subprocess.CREATE_NO_WINDOW)


def trigger_relaxed_actions():
    """OS actions for Relaxed state — sets brightness to 50% and volume to full."""
    if not IS_WINDOWS:
        return
    if not _COOLDOWN_MGR.can_trigger("relaxed_actions", 60):
        return
    print("TRIGGERING RELAXED ACTIONS: 50% Brightness, Volume Full...")
    
    # 1. Set Brightness
    set_screen_brightness(50)
    
    # 2. Set Volume
    set_volume_full()
    
    # 3. Voice TTS
    cmd = "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak('Relaxed mode active. Atmosphere is adjust.')"
    subprocess.Popen(["powershell", "-Command", cmd], creationflags=subprocess.CREATE_NO_WINDOW)


def _send_whatsapp_task(phone_numbers: list, message: str):
    """Internal task to send WhatsApp messages using pywhatkit to multiple numbers."""
    if not PYWHATKIT_OK:
        print(f"PYWHATKIT ERROR: Module not found. Could not send messages.")
        return

    for number in phone_numbers:
        print(f"FRP ENGAGED: Sending WhatsApp to {number}...")
        try:
            # Send message and close tab to avoid memory leak. Wait 20s for web to load.
            pywhatkit.sendwhatmsg_instantly(number, message, wait_time=20, tab_close=True, close_time=6)
            print(f"FRP WhatsApp message dispatched successfully to {number}!")
            cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('Rescue protocol activated. Message sent.')"
            subprocess.Popen(["powershell", "-Command", cmd], creationflags=subprocess.CREATE_NO_WINDOW)
            
            # Brief pause between multiple messages to allow browser processes to settle
            time.sleep(5)
        except Exception as e:
            print(f"FRP ERROR: WhatsApp message failed for {number}: {e}")


def engage_frp(phone_number: str = None):
    """Friend Rescue Protocol - triggers a WhatsApp message in the background."""
    if not IS_WINDOWS:
        print("FRP SKIPPED: Desktop WhatsApp automation is only supported on Windows.")
        return False

    env_numbers = os.environ.get("FRP_TARGET_NUMBERS", "")
    target_numbers = [n.strip() for n in env_numbers.split(",") if n.strip()]
    
    # If a valid specific phone number is passed from UI, append it if not already there
    if phone_number and len(phone_number) >= 10:
        cleaned_number = phone_number.strip().replace(" ", "")
        if len(cleaned_number) == 10 and cleaned_number.isdigit():
             cleaned_number = "+91" + cleaned_number
        elif not cleaned_number.startswith("+"):
             cleaned_number = "+" + cleaned_number
        if cleaned_number not in target_numbers:
             target_numbers.append(cleaned_number)
         
    message = "🚨 *URGENT - NeuroWatch Alert* 🚨\nYour friend has fallen asleep while working! Please call them immediately to wake them up."
    
    # Run in background to not block the API
    t = threading.Thread(target=_send_whatsapp_task, args=(target_numbers, message))
    t.daemon = True
    t.start()
    
    return True

if __name__ == "__main__":
    print("Testing Laptop Actions - DO NOT RUN UNLESS YOU ARE READY FOR SCREEN LOCK.")
    # trigger_sleep_actions()
