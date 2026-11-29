; DocClean Windows installer (Inno Setup 6). Build: iscc /DMyAppVersion=1.1.0 installer.iss
#ifndef MyAppVersion
  #define MyAppVersion "1.1.0"
#endif

[Setup]
AppId={{8C7D2B1E-5E43-4C0B-9C51-2B7C0D1E6F10}
AppName=DocClean
AppVersion={#MyAppVersion}
AppVerName=DocClean {#MyAppVersion}
AppPublisher=DocClean
AppPublisherURL=https://github.com/SabeehurRehman/docclean
AppSupportURL=https://github.com/SabeehurRehman/docclean/issues
AppUpdatesURL=https://github.com/SabeehurRehman/docclean/releases
DefaultDirName={autopf}\DocClean
DefaultGroupName=DocClean
DisableProgramGroupPage=yes
; Installs for the current user without needing admin rights (option to install for everyone).
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=installer-out
OutputBaseFilename=DocClean-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\DocClean.exe
UninstallDisplayName=DocClean
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\DocClean\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\DocClean"; Filename: "{app}\DocClean.exe"; Comment: "Clean, sharp documents from phone photos"
Name: "{autodesktop}\DocClean"; Filename: "{app}\DocClean.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DocClean.exe"; Description: "{cm:LaunchProgram,DocClean}"; Flags: nowait postinstall skipifsilent
