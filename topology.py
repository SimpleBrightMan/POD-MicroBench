"""Resolve the selected fabric against local rootinfo and direct mesh edges."""
import json
from pathlib import Path


def read_device(root_path, physical):
    path = Path(root_path)
    root = json.loads(path.read_text())
    entries = [r for r in root["rank_list"] if str(r["device_id"]) == str(physical)]
    if len(entries) != 1:
        raise ValueError(f"expected one rootinfo record for device {physical}")
    topo = json.loads((path.parent / root["topo_file_path"]).read_text())
    return entries[0], topo["edge_list"]


def resolve(device, edges, kind, remote_local_id):
    local = str(device["local_id"])
    peer = str(remote_local_id)
    ports = set()
    if kind == "mesh":
        for edge in edges:
            for a, b in (("a", "b"), ("b", "a")):
                if (str(edge.get("local_" + a)) == local and str(edge.get("local_" + b)) == peer
                        and edge.get("topo_type") != "CLOS"):
                    ports.update(edge.get(f"local_{a}_ports", []))
        if not ports:
            raise ValueError(f"no direct mesh ports for local IDs {local}, {peer}")
    matches = set()
    for level in device["level_list"]:
        net = level["net_type"]
        for entry in level["rank_addr_list"]:
            if entry.get("addr_type") != "EID":
                continue
            ep_ports = set(entry["ports"])
            if kind == "mesh":
                ok = net in ("MESH", "TOPO_FILE_DESC") and bool(ports & ep_ports)
            else:
                ok = net == "CLOS" and len(ep_ports) == int(kind[4:])
            if ok:
                eid = bytes.fromhex(entry["addr"])
                if len(eid) != 16:
                    raise ValueError("invalid 128-bit EID")
                matches.add((eid.hex(), tuple(sorted(ep_ports))))
    if len(matches) != 1:
        raise ValueError(f"{kind} local={local} peer={peer}: expected one EID, got {matches}")
    eid, ports = matches.pop()
    return dict(eid=eid, ports=list(ports))
