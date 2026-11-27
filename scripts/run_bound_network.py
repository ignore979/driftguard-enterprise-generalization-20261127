"""Run an experiment with explicit process-local routing; descendants opt in via env."""
import os
from pathlib import Path
import runpy
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from zhixun.network_transport import configure_network

if len(sys.argv) < 3:
    raise SystemExit('usage: run_bound_network.py SOURCE_IPV4 SCRIPT [ARGS...]')
source = sys.argv[1]
if source == 'auto':
    command = "$DriftGuardRoute = Get-NetRoute -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' | Sort-Object RouteMetric | Select-Object -First 1; (Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $DriftGuardRoute.InterfaceIndex | Where-Object { $_.AddressState -eq 'Preferred' -and $_.IPAddress -notlike '169.254.*' } | Select-Object -First 1).IPAddress"
    source = subprocess.check_output(['powershell.exe','-NoProfile','-Command',command],text=True).strip()
os.environ['DRIFTGUARD_SOURCE_IPV4'] = source
configure_network()
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')
