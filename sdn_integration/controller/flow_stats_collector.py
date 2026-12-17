"""Ryu app: polls OpenFlow flow stats every 5 s and appends per-flow rows to a CSV (label supplied by the lab run).
Run:  ryu-manager flow_stats_collector.py   (isolated lab VM only)."""
import csv, os, time
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, set_ev_cls
from ryu.lib import hub

OUT = os.environ.get("FLOW_CSV", "dataset/Bangladesh_SDN_Simulation/flows.csv"); LABEL = os.environ.get("FLOW_LABEL", "unlabelled")
FIELDS = ["ts", "dpid", "src", "dst", "proto", "packet_count", "byte_count", "duration_s", "label"]

class Collector(app_manager.RyuApp):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.dps = {}; os.makedirs(os.path.dirname(OUT), exist_ok=True)
        if not os.path.exists(OUT): csv.writer(open(OUT, "w", newline="")).writerow(FIELDS)
        hub.spawn(self._poll)
    @set_ev_cls(ofp_event.EventOFPStateChange, MAIN_DISPATCHER)
    def _state(self, ev): self.dps[ev.datapath.id] = ev.datapath
    def _poll(self):
        while True:
            for dp in list(self.dps.values()): dp.send_msg(dp.ofproto_parser.OFPFlowStatsRequest(dp))
            hub.sleep(5)
    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _reply(self, ev):
        w = csv.writer(open(OUT, "a", newline=""))
        for s in ev.msg.body:
            m = s.match
            w.writerow([time.time(), ev.msg.datapath.id, m.get("ipv4_src", ""), m.get("ipv4_dst", ""), m.get("ip_proto", ""), s.packet_count, s.byte_count, s.duration_sec, LABEL])
