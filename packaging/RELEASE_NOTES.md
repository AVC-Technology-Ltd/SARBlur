**SARBlur 1.0.0 beta 2**: free, offline face redaction for CCTV Subject Access Requests.

> **Beta:** test SARBlur on your own footage before using it for a real SAR, and always watch the
> exported video through before releasing it.

### What's new in beta 2

- **Better tracking.** People keep the same box when they pass behind someone or briefly leave
  the shot, so the requester stays visible instead of reappearing as a new, redacted box. This
  uses motion prediction plus face matching. Face data stays in memory and is never saved. You
  can switch it off in *Detect faces*.
- **New look:** a retro 3D desktop style, with the four steps as buttons down the right.
- **Keep visible** now unselects the box, so you see it turn green straight away.
- **Optional AVC logo watermark** in the bottom-right corner of exported videos (on by default;
  untick it in the Export dialog). The redaction log records whether it was added.
- **Help → Support SARBlur** links to ways to support development. SARBlur stays free.

Reviews saved with beta 1 still open. Run **2. Detect faces** again to get the improved tracking.

### Download and run (Windows 10/11, 64-bit)

1. Download the `SARBlur-…-windows-x64.zip` file below.
2. Right-click the zip → **Extract All**.
3. Open the extracted `SARBlur` folder and run **SARBlur.exe**.

Windows may show "Windows protected your PC" because this beta is not yet code-signed.
Click **More info → Run anyway**. Nothing is installed and nothing is uploaded. Delete the
folder to remove it.

### What it does

- Detects and tracks faces in MP4, AVI, MKV and MOV footage, entirely on your PC
- Mark the requester's boxes **Keep visible**; everyone else is pixelated or blacked out
- Review with a preview, and add, move or resize boxes by hand
- Exports a redacted H.264 MP4 (audio removed) plus a redaction log with SHA-256 hashes
- The original footage is never modified

### Known limitations

- Detects **faces** only. People seen from behind or too small for the detector need boxes added by hand.
- Face matching has not yet been tuned on a wide range of real CCTV. Check crossings carefully.
- Output is re-encoded at a constant frame rate.
- No undo yet (your review is saved continuously).

### Licences

SARBlur is Apache 2.0, © 2026 AVC Technology Ltd. The face models are YuNet (MIT) and SFace
(Apache 2.0) from OpenCV Zoo. The bundled FFmpeg is a minimal LGPL build compiled from the
official source. That source (`ffmpeg-*.tar.xz`) and the exact build configuration
(`FFMPEG-BUILD.txt`) are attached below. See `THIRD_PARTY_NOTICES.md` in the download for all
components.
