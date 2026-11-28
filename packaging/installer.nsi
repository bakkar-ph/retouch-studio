; NSIS installer script for Retouch Studio
; Build: makensis packaging/installer.nsi  (after PyInstaller dist/RetouchStudio exists)

!include "MUI2.nsh"

Name "Retouch Studio"
OutFile "RetouchStudio-Setup.exe"
InstallDir "$PROGRAMFILES64\Retouch Studio"
RequestExecutionLevel admin

!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section "Install"
    SetOutPath "$INSTDIR"
    File /r "dist\RetouchStudio\*.*"
    CreateShortcut "$DESKTOP\Retouch Studio.lnk" "$INSTDIR\RetouchStudio.exe"
    CreateShortcut "$SMPROGRAMS\Retouch Studio.lnk" "$INSTDIR\RetouchStudio.exe"
    WriteUninstaller "$INSTDIR\uninstall.exe"
SectionEnd

Section "Uninstall"
    Delete "$DESKTOP\Retouch Studio.lnk"
    Delete "$SMPROGRAMS\Retouch Studio.lnk"
    RMDir /r "$INSTDIR"
SectionEnd
