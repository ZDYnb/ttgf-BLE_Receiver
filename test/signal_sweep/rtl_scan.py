from pathlib import Path
import re
from pprint import pprint

SRC_DIR = Path("../../src")

# --- regex helpers ---
re_module = re.compile(r"^\s*module\s+(\w+)\b")
re_endmodule = re.compile(r"^\s*endmodule\b")
re_header_end = re.compile(r"\)\s*;\s*$")  # end of port list: ");


# Port directions in module header (we only trust these while in header)
re_port = re.compile(
    r"\b(input|output|inout)\b"
    r"(?:\s+(?:wire|logic|reg))?"
    r"(?:\s+signed)?"
    r"(?:\s*(\[[^\]]+\]))?"
    r"\s+(\w+)\b"
)

# Internal net/var declaration (only after header end)
# Supports: logic signed [7:0] a, b, c;
re_decl = re.compile(
    r"^\s*(wire|logic|reg)\b"
    r"(?:\s+signed)?"
    r"(?:\s*(\[[^\]]+\]))?"
    r"\s+([^;]+)\s*;"
)

def strip_comments(line: str) -> str:
    # Remove // comments (good enough for now; block comments can be added later)
    return re.sub(r"//.*$", "", line)

def split_names(name_blob: str):
    # Remove initializations: "a = 0" -> "a"
    # Split by commas
    parts = [p.strip() for p in name_blob.split(",")]
    names = []
    for p in parts:
        p = re.sub(r"\s*=.*$", "", p).strip()
        # Drop unpacked array suffix like "foo [3:0]" if it shows up (optional)
        p = re.sub(r"\s*\[.*\]\s*$", "", p).strip()
        if re.match(r"^[A-Za-z_]\w*$", p):
            names.append(p)
    return names

def scan_rtl():
    modules = {}

    for sv_file in SRC_DIR.glob("*.sv"):
        text = sv_file.read_text(errors="ignore")
        lines = text.splitlines()

        current = None
        in_header = False

        for raw in lines:
            line = strip_comments(raw).strip()
            if not line:
                continue

            if current is None:
                m = re_module.match(line)
                if m:
                    current = m.group(1)
                    modules[current] = {"file": sv_file.name, "ports": [], "signals": []}
                    in_header = True
                continue

            if re_endmodule.match(line):
                current = None
                in_header = False
                continue

            if in_header:
                # Parse ports
                for m in re_port.finditer(line):
                    modules[current]["ports"].append(
                        {"dir": m.group(1), "width": m.group(2), "name": m.group(3)}
                    )
                # Detect end of module header
                if re_header_end.search(line):
                    in_header = False
                continue

            # After header: parse internal declarations only
            m = re_decl.match(line)
            if m:
                sig_type = m.group(1)
                width = m.group(2)
                names_blob = m.group(3)
                for name in split_names(names_blob):
                    modules[current]["signals"].append(
                        {"type": sig_type, "width": width, "name": name}
                    )

    return modules

if __name__ == "__main__":
    data = scan_rtl()
    pprint(data)
