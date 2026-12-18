@echo off
setlocal
if "%NODE_BIN%"=="" set "NODE_BIN=node"
"%NODE_BIN%" "%~dp0index.mjs" %*
