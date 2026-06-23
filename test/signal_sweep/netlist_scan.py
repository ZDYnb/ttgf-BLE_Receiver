from pathlib import Path
import re
from pprint import pprint

# Path to your flattened gate-level netlist
NETLIST = Path("../gate_level_netlist.v")

# Regex patterns
re_module = re.compile(r"^\s*module\s+(\w+)\b")
re_endmodule = re.compile(r"^\s*endmodule\b")

# wire \u_top/mf/signal_name[2][6] ;
re_wire_decl = re.compile(
    r"^\s*wire\b\s*([^;]+)\s*;"
)

def strip_comments(line: str) -> str:
    return re.sub(r"//.*$", "", line).strip()

def parse_flat_net_name(raw: str):
    """
    Parse flattened escaped net name.

    Example:
      raw = "\\u_top/mf/s2_reg_low_q_i_partial[2][6]"

    Returns:
      {
        "raw": raw,
        "path": "u_top/mf",
        "base": "s2_reg_low_q_i_partial",
        "indices": [2, 6]
      }
    """
    name = raw.strip()

    # Remove leading backslash for parsing
    if name.startswith("\\"):
        name = name[1:]

    # Extract all indices
    indices = [int(x) for x in re.findall(r"\[(\d+)\]", name)]

    # Remove index parts
    stem = re.sub(r"\[\d+\]", "", name)

    # Split path and base
    if "/" in stem:
        path, base = stem.rsplit("/", 1)
    else:
        path = ""
        base = stem

    return {
        "raw": raw.strip(),
        "path": path,
        "base": base,
        "indices": indices
    }

def scan_netlist():
    text = NETLIST.read_text(errors="ignore")
    lines = text.splitlines()

    modules = {}
    current = None

    for raw_line in lines:
        line = strip_comments(raw_line)
        if not line:
            continue

        # Module begin
        if current is None:
            m = re_module.match(line)
            if m:
                current = m.group(1)
                modules[current] = {
                    "nets": []
                }
            continue

        # Module end
        if re_endmodule.match(line):
            current = None
            continue

        # Wire declaration
        m = re_wire_decl.match(line)
        if m:
            blob = m.group(1)

            # Split multiple declarations: wire a, b, c;
            names = [n.strip() for n in blob.split(",")]

            for n in names:
                parsed = parse_flat_net_name(n)
                modules[current]["nets"].append(parsed)

    return modules

if __name__ == "__main__":
    data = scan_netlist()

    # Print summary
    for mod, info in data.items():
        total = len(info["nets"])
        multi_dim = sum(1 for n in info["nets"] if len(n["indices"]) > 1)
        print(f"{mod}: total_nets={total}, multi_dim_nets={multi_dim}")

    # Optional: dump one example per base name (sanity check)
    example = {}
    for n in data[list(data.keys())[0]]["nets"]:
        b = n["base"]
        if b not in example:
            example[b] = n
        if len(example) > 10:
            break

    print("\nExample parsed nets:")
    pprint(example)

