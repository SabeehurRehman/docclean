# DocClean

Windows desktop app that takes raw photos of documents, removes the background
(desk, hands, table), straightens the page, and makes the text sharp and readable.

## Features
- **Removes the background** – finds the page or card with a built-in AI model (U²-Net, runs
  offline), even on busy backgrounds like patterned fabric, and crops it out
- **Straightens, de-shadows and sharpens** – keeps photos on ID cards intact
- **Styles**: Color, Gray, Black & white, Original – with adjustable sharpness
- **Before / after slider** to compare the original photo with the result
- **ID card sheet** – front and back of a card on one printable A4 page (real size or 2×)
- **Automatic rotation** of sideways photos, plus rotate one or all pages
- Save one page, all pages (PNG, JPG or PDF), or everything as one PDF – to a folder you choose,
  or pick a location every time; never overwrites existing files
- Fast: about 0.1–0.3 s per page, work runs in the background so the window never freezes
- **Light and dark themes** that follow your Windows setting
- Drag & drop files or whole folders; remembers your settings

## Download

**[⬇ Download the installer – DocClean-Setup.exe](https://github.com/SabeehurRehman/docclean/releases/latest/download/DocClean-Setup.exe)** (recommended)
Start-menu shortcut, optional desktop icon, uninstaller, fast start-up. No admin rights needed.

**[⬇ Portable version – DocClean.exe](https://github.com/SabeehurRehman/docclean/releases/latest/download/DocClean.exe)**
Single file, nothing to install – starts a little slower.

Windows 10/11, 64-bit. All versions: [Releases page](https://github.com/SabeehurRehman/docclean/releases)

First launch: if Windows shows *"Windows protected your PC"*, click **More info → Run anyway**
(the app isn't code-signed yet).

Your photos never leave your computer – all processing, including the AI page
detection, runs offline.

## How to use
1. Click **Add images** (or drag photos/folders onto the window).
2. Check each page – drag the blue corners if the crop needs adjusting.
3. Pick a **Style** and **Sharpness**, rotate if needed.
4. Check **Save to** (default: *Pictures\\DocClean* – click **Change…** to pick another folder, or tick
   **Ask where to save each time**), choose PNG/JPG/PDF, then **Save this page**, **Save all pages**,
   **Save all as one PDF** or **ID card sheet (A4)**. Click **Show in folder** to open the result.

## Build it yourself

**Option A – build on any Windows PC**
1. Install Python 3.12 from python.org (tick *Add python.exe to PATH*).
2. Copy this folder to the PC and double-click `build_windows.bat`.
3. The app folder appears at `dist\DocClean\`. If [Inno Setup 6](https://jrsoftware.org/isinfo.php)
   is installed, the script also builds `installer-out\DocClean-Setup.exe`.

**Option B – GitHub Actions**
Every push builds and self-tests `DocClean.exe`; pushing a tag like `v1.0.1` also
publishes it as a new public release.

**Run from source (no build)**: double-click `run_windows.bat`.

Note: Windows SmartScreen may warn the first time because the .exe is unsigned –
click *More info → Run anyway*.

## Credits
Object detection model `models/u2netp.onnx` – U²-Net (Qin et al., Apache-2.0),
ONNX export from the rembg project. See THIRD_PARTY_NOTICES.md for all bundled components.
