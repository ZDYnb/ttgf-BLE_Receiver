import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, ClockCycles
import csv

# --- helpers: walk hierarchy and pick signals ---

def iter_children(h):
    try:
        for ch in h:
            yield ch
    except Exception:
        return

def get_name(h):
    return getattr(h, "_name", None) or str(h)

def walk_handles(root, max_nodes=200000):
    """Return list of (path_str, handle)."""
    out = []
    stack = [("dut", root)]
    seen = set()

    while stack and len(out) < max_nodes:
        path, h = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        out.append((path, h))

        for ch in iter_children(h):
            cname = get_name(ch)
            stack.append((f"{path}.{cname}", ch))

    return out

def is_value_handle(h):
    # heuristic: objects with ".value" are signals/nets/regs
    return hasattr(h, "value")

def safe_int(h):
    try:
        return int(h.value)
    except Exception:
        return None

# --- main test ---

@cocotb.test()
async def dump_internal_wires(dut):
    # Start clock (same as your test.py)
    clock = Clock(dut.clk, 62.5, unit="ns")
    cocotb.start_soon(clock.start())

    # Minimal reset (copy your reset style)
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 20)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 10)

    # 1) Discover all handles
    nodes = walk_handles(dut, max_nodes=200000)

    # 2) Select signals to dump (EDIT THESE PATTERNS)
    # Example patterns for your flattened netlist:
    # - "u_top" and "mf" and "s2_reg_low_q_i_partial"
    patterns = ["u_top", "mf", "s2_reg_low_q_i_partial"]

    selected = []
    for path, h in nodes:
        if not is_value_handle(h):
            continue
        if all(p in path for p in patterns):
            selected.append((path, h))

    # Limit so CSV doesn’t explode
    max_signals = 200
    selected = selected[:max_signals]

    dut._log.info(f"Selected {len(selected)} signals using patterns={patterns}")
    if len(selected) > 0:
        dut._log.info("Example selected:")
        for p, _ in selected[:10]:
            dut._log.info(f"  {p}")

    # 3) Dump for N cycles
    N = 200  # adjust
    with open("internal_dump.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cycle"] + [p for p, _ in selected])

        for cycle in range(N):
            await RisingEdge(dut.clk)
            await ReadOnly()
            row = [cycle] + [safe_int(h) for _, h in selected]
            w.writerow(row)

    dut._log.info("Wrote internal_dump.csv")
