import json
from collections import defaultdict
from rtl_scan import scan_rtl
from netlist_scan import scan_netlist

def build_flat_index(net_modules):
    """
    Build index:
      module -> base_name -> list of net records
    Each net record has: raw, path, indices(list[int])
    """
    idx = {}
    for mod, info in net_modules.items():
        base_map = defaultdict(list)
        for n in info["nets"]:
            base_map[n["base"]].append(n)
        idx[mod] = base_map
    return idx

def organize_nets_by_indices(net_list):
    """
    net_list: list of dicts: {"raw","path","base","indices":[...]}
    Return one of:
      - {"scalar": raw}
      - {"bits": {bit: raw}}
      - {"matrix": {i: {bit: raw}}}
    """
    # Separate by dimensionality
    dims = defaultdict(list)
    for n in net_list:
        dims[len(n["indices"])].append(n)

    # Prefer higher dimensional if present (2D over 1D over scalar)
    if 2 in dims:
        mat = defaultdict(dict)
        for n in dims[2]:
            i, b = n["indices"][0], n["indices"][1]
            mat[str(i)][str(b)] = n["raw"]
        return {"matrix": mat}

    if 1 in dims:
        bits = {}
        for n in dims[1]:
            b = n["indices"][0]
            bits[str(b)] = n["raw"]
        return {"bits": bits}

    if 0 in dims and dims[0]:
        # If multiple scalars exist with same base, just list them
        if len(dims[0]) == 1:
            return {"scalar": dims[0][0]["raw"]}
        else:
            return {"scalars": [n["raw"] for n in dims[0]]}

    return {}

def map_rtl_to_gls(rtl_modules, net_modules):
    net_idx = build_flat_index(net_modules)
    out = {}

    for mod, rinfo in rtl_modules.items():
        # Your netlist has only tt_um_BLE_RX module, so we map RTL signals into that module.
        # If your RTL module names differ, we’ll still map by base name under the netlist top.
        pass

    # Since the netlist only contains tt_um_BLE_RX, map all RTL signals into that netlist module.
    # You can later add path filtering (mf/, sniffer/, etc.) once you want module-specific probing.
    net_top = list(net_modules.keys())[0]  # tt_um_BLE_RX
    out[net_top] = {}

    # Collect all RTL signals from all RTL modules (flatten RTL side too)
    rtl = rtl_modules
    all_rtl_signals = []
    for mname, info in rtl.items():
        for sig in info["signals"]:
            all_rtl_signals.append(sig["name"])

    all_rtl_signals = sorted(set(all_rtl_signals))

    for rtl_name in all_rtl_signals:
        if rtl_name not in net_idx[net_top]:
            continue
        nets = net_idx[net_top][rtl_name]
        organized = organize_nets_by_indices(nets)
        if organized:
            out[net_top][rtl_name] = organized

    return out

if __name__ == "__main__":
    rtl = scan_rtl()
    net = scan_netlist()
    mapping = map_rtl_to_gls(rtl, net)

    top = list(mapping.keys())[0]
    total = len(mapping[top])
    scal = sum(1 for v in mapping[top].values() if "scalar" in v or "scalars" in v)
    vec1 = sum(1 for v in mapping[top].values() if "bits" in v)
    vec2 = sum(1 for v in mapping[top].values() if "matrix" in v)

    print(f"{top}: total_mapped={total}, scalars={scal}, 1D_vectors={vec1}, 2D_vectors={vec2}")

    with open("rtl_to_gls_map_v2.json", "w") as f:
        json.dump(mapping, f, indent=2)

    print("Wrote rtl_to_gls_map_v2.json")
