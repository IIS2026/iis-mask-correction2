@echo off
REM FocalClick on one dataset, reusing the SAME M0 folder that RITM used.
REM Frozen FocalClick settings: zoom off, flip on, anchor none, max 5 clicks.
REM Runs both update rules: native (as released) and always (local-only update).
REM
REM Usage (from D:\IIS\ClickSEG-main, clickseg environment):
REM   run_focal_dataset.bat Berkeley datasets\Berkeley\images
REM   run_focal_dataset.bat DAVIS datasets\DAVIS\img
REM The image folder is relative to RITMDIR; M0 is taken from RITMDIR\m0_NAME.

set RITMDIR=D:\IIS\ritm-interactive-segmentation
set CKPT=CliXEG\focalclick\hr18ss2\cclvs\last_checkpoint.pth

if "%~2"=="" ( echo Usage: run_focal_dataset.bat NAME IMAGE_FOLDER_UNDER_RITMDIR & goto :eof )
set NAME=%~1
set IMG=%RITMDIR%\%~2
set M0=%RITMDIR%\m0_%NAME%
if not exist "%M0%\cases.csv" ( echo M0 folder not found: %M0% & goto :eof )
if not exist "%IMG%" ( echo Image folder not found: %IMG% & goto :eof )
set RUN=python run_ritm.py --model focalclick --checkpoint "%CKPT%" --anchor none --zoom off --m0 "%M0%" --images "%IMG%"

echo === 1/3 %NAME%: mask-use check ===
%RUN% --mode respect --focal-merge native --out focal_%NAME%_respect --no-masks || goto :error

echo === 2/3 %NAME%: native FocalClick ===
%RUN% --mode main --focal-merge native --out focal_%NAME%_native_main --qa || goto :error
%RUN% --mode replay --focal-merge native --main-run focal_%NAME%_native_main --out focal_%NAME%_native_replay --no-masks || goto :error

echo === 3/3 %NAME%: local-only update ===
%RUN% --mode main --focal-merge always --out focal_%NAME%_always_main --qa || goto :error
%RUN% --mode replay --focal-merge always --main-run focal_%NAME%_always_main --out focal_%NAME%_always_replay --no-masks || goto :error

echo.
echo All done. Send results.csv from: focal_%NAME%_respect, focal_%NAME%_native_main,
echo focal_%NAME%_native_replay, focal_%NAME%_always_main, focal_%NAME%_always_replay
goto :eof

:error
echo.
echo A step failed. Copy the error message above and send it.
