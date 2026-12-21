@echo off
setlocal enabledelayedexpansion

rem 查找可用的 Python
where uv >nul 2>&1
if %ERRORLEVEL% EQU 0 (
  set "PYTHON=uv run python"
) else if exist ".venv\Scripts\python.exe" (
  set "PYTHON=.venv\Scripts\python.exe"
) else (
  set "PYTHON=python"
)

set "SPEC=scripts\csv_plot_pyinstaller.spec"

echo =============================================
echo  Building csv_plot with PyInstaller (optimized)
echo =============================================
echo Spec file: %SPEC%
echo.

echo Generating build info...
!PYTHON! scripts\generate_build_info.py
if %ERRORLEVEL% NEQ 0 (
  echo.
  echo =============================================
  echo  Build info generation failed!
  echo =============================================
  pause
  exit /b 1
)
echo.

!PYTHON! -m PyInstaller --noconfirm --clean "%SPEC%"
set "BUILD_STATUS=!ERRORLEVEL!"

rem 构建结束后清理自动生成的构建信息文件，避免陈旧数据污染开发环境
if exist "src\_build_info.py" del /q "src\_build_info.py"

rem 构建后复核：warn 文件里若出现「被排除却仍被需要」的模块，说明产物有坑。
rem （asyncio / PySide6.QtSvg 这两次事故就是这一步能提前拦住的。）
rem 注意：必须先保存 PyInstaller 的 BUILD_STATUS，否则守卫会覆盖 ERRORLEVEL。
set "WARNFILE=build\csv_plot_pyinstaller\warn-csv_plot_pyinstaller.txt"
if !BUILD_STATUS! EQU 0 if exist "%WARNFILE%" (
  echo.
  echo =============================================
  echo  Verifying packaging config...
  echo =============================================
  !PYTHON! scripts\packaging_guard.py --spec "%SPEC%" --warn "%WARNFILE%"
  if !ERRORLEVEL! NEQ 0 (
    echo.
    echo =============================================
    echo  Packaging guard FAILED!
    echo =============================================
    set "BUILD_STATUS=1"
  )
)

if !BUILD_STATUS! EQU 0 (
  echo.
  echo =============================================
  echo  Build succeeded!
  echo  Output: dist\csv_plot\
  echo =============================================
) else (
  echo.
  echo =============================================
  echo  Build failed!
  echo =============================================
  pause
  exit /b !BUILD_STATUS!
)
