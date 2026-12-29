@echo off
REM FocalClick pilot on GrabCut (same M0 as RITM: m0_v2). Run from the ClickSEG folder,
REM e.g. D:\IIS\ClickSEG, with the environment that runs ClickSEG active.
REM
REM EDIT THESE TWO LINES FIRST:
set RITMDIR=D:\IIS\ritm-interactive-segmentation
set CKPT=CliXEG\focalclick\hr18ss2\cclvs\last_checkpoint.pth

set IMG=%RITMDIR%\datasets\GrabCut\data_GT
set M0=%RITMDIR%\m0_v2
set RUN=python run_ritm.py --model focalclick --checkpoint "%CKPT%" --anchor none --m0 "%M0%" --images "%IMG%"

if not exist "%CKPT%" ( echo Checkpoint not found: %CKPT% - edit the CKPT line & goto :eof )
if not exist "%M0%\cases.csv" ( echo M0 folder not found: %M0% - edit the RITMDIR line & goto :eof )

echo === 1/4 Mask-use check (native, zoom off) - try on 3 images first ===
%RUN% --mode respect --focal-merge native --zoom off --out focal_gc_respect --no-masks || goto :error

echo === 2/4 Native FocalClick, zoom off ===
%RUN% --mode main --focal-merge native --zoom off --out focal_gc_native_main --qa || goto :error
%RUN% --mode replay --focal-merge native --zoom off --main-run focal_gc_native_main --out focal_gc_native_replay --no-masks || goto :error

echo === 3/4 Local-only update (previous mask kept outside the focus crop), zoom off ===
%RUN% --mode main --focal-merge always --zoom off --out focal_gc_always_main --qa || goto :error
%RUN% --mode replay --focal-merge always --zoom off --main-run focal_gc_always_main --out focal_gc_always_replay --no-masks || goto :error

echo === 4/4 Native FocalClick, zoom on (ClickSEG default) ===
%RUN% --mode main --focal-merge native --zoom on --out focal_gc_nativezoom_main --qa || goto :error
%RUN% --mode replay --focal-merge native --zoom on --main-run focal_gc_nativezoom_main --out focal_gc_nativezoom_replay --no-masks || goto :error

echo.
echo All done. Send the results.csv from each of these 7 folders:
echo   focal_gc_respect, focal_gc_native_main, focal_gc_native_replay,
echo   focal_gc_always_main, focal_gc_always_replay, focal_gc_nativezoom_main, focal_gc_nativezoom_replay
goto :eof

:error
echo.
echo A step failed. Copy the error message above and send it.
