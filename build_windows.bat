@echo off
REM Builds DocClean on Windows. Requires Python 3.10+ from python.org
REM (tick "Add python.exe to PATH"). Optional: Inno Setup 6 for the installer.
cd /d "%~dp0"
python -m venv .venv-win || goto :error
call .venv-win\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller || goto :error
echo Building fast-start app folder...
pyinstaller --noconfirm --clean --windowed --name DocClean --icon icon.ico ^
  --add-data "icon.ico;." --add-data "icon.png;." --add-data "models\u2netp.onnx;models" app.py || goto :error
set ISCC="%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist %ISCC% (
  echo Building installer...
  %ISCC% installer.iss || goto :error
  echo Installer: %~dp0installer-out\DocClean-Setup.exe
) else (
  echo Inno Setup not found - skipping installer. App folder: %~dp0dist\DocClean
)
pause
exit /b 0
:error
echo Build failed - see the messages above.
pause
exit /b 1
