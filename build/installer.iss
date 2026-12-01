; Inno Setup script: release/VoiceStudio-<version>-Setup.exe from dist/VoiceStudio (PyInstaller output).
;   "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" /DVersion=0.2.0 build\installer.iss
; Per-user install, no admin rights. Uninstalling keeps the user's voices, takes and packs
; (they live in the data folder, Documents\Voice Studio by default, never in the program folder).
#ifndef Version
  #define Version "0.5.0"
#endif

[Setup]
AppId={{6B0C5F2E-6E1B-4B7E-9D8E-5A51C0F1A7D3}
AppName=Voice Studio
AppVersion={#Version}
AppVerName=Voice Studio {#Version}
AppPublisher=Blacksmith Forge
AppPublisherURL=https://github.com/ResizeValue/voice-studio
AppSupportURL=https://github.com/ResizeValue/voice-studio/issues
DefaultDirName={autopf}\Voice Studio
DefaultGroupName=Voice Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\release
OutputBaseFilename=VoiceStudio-{#Version}-Setup
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\VoiceStudio.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "uk"; MessagesFile: "compiler:Languages\Ukrainian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\VoiceStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Voice Studio"; Filename: "{app}\VoiceStudio.exe"
Name: "{autodesktop}\Voice Studio"; Filename: "{app}\VoiceStudio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VoiceStudio.exe"; Description: "{cm:LaunchProgram,Voice Studio}"; Flags: nowait postinstall skipifsilent
; the self-updater (studio/updater.py) passes /RELAUNCH: start the new version after a silent install
; --after-update: the app waits for the new files to be released and retries its start (main.py)
Filename: "{app}\VoiceStudio.exe"; Parameters: "--after-update"; Flags: nowait; Check: ShouldRelaunch

[Code]
function ShouldRelaunch: Boolean;
begin
  Result := WizardSilent and (Pos('/RELAUNCH', UpperCase(GetCmdTail)) > 0);
end;
