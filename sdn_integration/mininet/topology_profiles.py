#!/usr/bin/env python3
"""ISOLATED LAB ONLY. Mininet + Open vSwitch topology with *assumed* network-condition profiles.
The profile numbers are illustrative assumptions for controlled experiments -- they are NOT measurements
of any Bangladeshi ISP. Run on a Linux VM with Mininet, OVS and a Ryu controller on 127.0.0.1:6653.
  sudo python3 topology_profiles.py --profile mobile-like --duration 120
"""
import argparse, os, sys, time
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.link import TCLink
from mininet.log import setLogLevel

PROFILES = {  # bw Mbit/s, one-way delay ms, loss %
    "broadband-like": dict(bw=20, delay="10ms", loss=0.5),
    "mobile-like": dict(bw=5, delay="30ms", loss=2),
    "congested-high-latency": dict(bw=2, delay="75ms", loss=5),
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profile", choices=PROFILES, required=True); ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--attack", action="store_true", help="run labelled SYN/UDP flood between lab hosts only")
    a = ap.parse_args()
    if os.geteuid() != 0: sys.exit("needs root inside the isolated lab VM")
    setLogLevel("info"); p = PROFILES[a.profile]
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink)
    net.addController("c0", controller=RemoteController, ip="127.0.0.1", port=6653)
    s1, s2 = net.addSwitch("s1", protocols="OpenFlow13"), net.addSwitch("s2", protocols="OpenFlow13")
    srv = net.addHost("srv", ip="10.0.0.100"); net.addLink(srv, s1, **p)
    clients = [net.addHost(f"h{i}", ip=f"10.0.0.{i}") for i in range(1, 7)]
    for i, h in enumerate(clients): net.addLink(h, s1 if i < 3 else s2, **p)
    net.addLink(s1, s2, bw=p["bw"] * 4)
    net.start()
    srv.cmd("python3 -m http.server 80 &")
    for h in clients[:3]: h.cmd(f"while true; do curl -s http://10.0.0.100/ >/dev/null; sleep 0.5; done &")   # benign (label 0)
    if a.attack:   # attackers h4..h6 -> srv, inside Mininet only (label 1); hping3 must be installed in the VM
        for h in clients[3:]: h.cmd("hping3 -S --flood -p 80 10.0.0.100 >/dev/null 2>&1 &")
    time.sleep(a.duration); net.stop()

if __name__ == "__main__": main()
