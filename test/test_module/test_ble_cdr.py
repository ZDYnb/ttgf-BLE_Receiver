#!/usr/bin/env python3

###########################################
# Top level testbench template for cocotb #
###########################################


import cocotb, os, sys, yaml, builtins, re
from cocotb.triggers import RisingEdge, FallingEdge, Timer
from cocotb.clock import Clock
from cocotb.runner import get_runner
from pathlib import Path


proj_path = Path(__file__).resolve().parent
sys.path.append(str(proj_path.parent))
modules_path = os.environ.get("MODULES_PATH", "../../Python/Modules")
if modules_path.startswith(os.sep):
    modules_path_absolute = Path(modules_path)
else:
    modules_path_absolute = os.path.join(proj_path, modules_path)

sys.path.insert(0, str(modules_path_absolute))
from phy.iq import *
from phy.demodulation import *
from helpers import *


import numpy as np
from math import pi
from collections import defaultdict
import random


def load_generated_options(filepath: Path) -> dict:
    '''
    Load the options used in generating rtl
    '''
    generated_options = {}
    with open(__file__.replace("test_", "").replace(".py", "") + "_options.yml") as f:
        yaml_options = yaml.safe_load(f)

    for k, v in yaml_options.items():
        type_func = str
        if 'type' in v:
            type_func = getattr(builtins, v['type'])
        if 'default' in v:
            generated_options[k] = type_func(v['default'])

    try:
        with open(filepath, "r") as f:
            rtl = f.read().strip()
    except FileNotFoundError:
        rtl = ""

    options = re.match(r"\/\*([^/*]*)\*\/", rtl)
    if options:
        table_ix = 0
        for option in options.group(1).splitlines():
            option = option.strip()
            if re.match(r"\+[-+]*\+$", option):
                table_ix += 1
                continue

            if table_ix % 3 == 2:
                k, v = re.search(r"\|\s*(\S+)\s*\|\s*(\S+)", option).group(1, 2)
                if k not in yaml_options:
                    continue

                if 'type' in yaml_options[k]:
                    v = getattr(builtins, yaml_options[k]['type'])(v)
                generated_options[k] = v

        rtl = rtl[options.end():]

    for line in rtl.splitlines():
        line = line.strip()
        include_file = re.match(r"`include \"(.*)\"$", line)
        if include_file:
            generated_options.update(load_generated_options(os.path.join(os.sep.join(filepath.split(os.sep)[:-1]), include_file.group(1))))

    return generated_options


globals().update(load_generated_options(os.path.join(proj_path, os.path.basename(__file__).replace("test_", "").replace(".py", ".sv"))))


DF = 0.25 * fsym
SAMP_RATE = int(clk_freq / fsym)
BT = 1 / fsym

max_val = 2 ** (adc_width - 1) - 1
min_val = -2 ** (adc_width - 1)

amp = (max_val - min_val) / 2
offset = (max_val + min_val) / 2


### Define any helper functions here ###
def load_example_packet(packet_name: str) -> str:
    '''
    Load an example packet from the models directory given the extensionless name
    '''
    packet_strings_path = os.environ.get("PACKETS_PATH", "../../Packet Strings")
    with open(os.path.join(proj_path, packet_strings_path, f"{packet_name}.txt"), "r", encoding="UTF-8") as f:
        return f.read()


def conv_signed_int(bin_str, bit_vals):
    return sum([int(bit) * bit_val for bit, bit_val in zip(bin_str, bit_vals)])


### Define any test functions here ###
async def test_cdr(dut, test_seq, compare, packets_expected):
    dut.i_bpf.value = 0
    dut.q_bpf.value = 0
    dut.resetn.value = 0
    dut.en.value = 0

    log_level = len(test_seq) < 100000

    extra_samples = dut.PIPELINE_STAGES.value - 1
    test_i_data = [int(i) for i in np.real(test_seq)] + [0] * extra_samples
    test_q_data = [int(q) for q in np.imag(test_seq)] + [0] * extra_samples

    acc_addr_len = 32
    acc_addr = compare[:acc_addr_len]
    dut._log.info(f"Access address: {hex(int(acc_addr, 2))}")
    dut.acc_addr.value = int(acc_addr, 2)
    dut.channel.value = 37
    dut.modify_sniffer_settings.value = 1

    recovered_bitstream = np.array([], dtype=int)
    high_clocks = np.array([], dtype=int)
    period_counts = defaultdict(int)
    last_clock = 0
    packet_detections = []
    p_packet_detect = False

    cocotb.start_soon(Clock(dut.clk, 1, units="ns").start())
    await RisingEdge(dut.clk)
    dut.resetn.value = 1
    # dut.modify_sniffer_settings.value = 0
    await FallingEdge(dut.clk)
    dut.en.value = 1

    ## Send IQ data
    for i, q in zip(test_i_data[:extra_samples], test_q_data[:extra_samples]):
        await Timer(0.25, units="ns")
        dut.i_bpf.value = i
        dut.q_bpf.value = q
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
    
    for sample_num, (i, q) in enumerate(zip(test_i_data[extra_samples:], test_q_data[extra_samples:])):
        await Timer(0.25, units="ns")
        dut.i_bpf.value = i
        dut.q_bpf.value = q
        await RisingEdge(dut.clk)

        if dut.packet_detected.value.integer:
            if not p_packet_detect:
                packet_len = dut.packet_len.value.integer
                if packet_len > 0:
                    packet_detections.append(sample_num)
                    packet_bits = dut.packet_out.value.binstr
                    packet_bits = packet_bits[-packet_len:]
                    if log_level:
                        dut._log.info(f"Packet detected at sample {sample_num} (Length: {packet_len})")
                        dut._log.info(f"Dewhitened packet: {hex(int(packet_bits, 2))}")
                elif log_level:
                    dut._log.info(f"Packet detected at sample {sample_num} with 0 length")
            
            p_packet_detect = True
        else:
            p_packet_detect = False

        await FallingEdge(dut.clk)
        if dut.demod_symbol_clk.value.integer and last_clock == 0:
            if len(high_clocks) > 0:
                period_counts[sample_num - high_clocks[-1]] += 1
            high_clocks = np.concatenate((high_clocks, [sample_num]))
            recovered_bitstream = np.concatenate((recovered_bitstream, [dut.demod_symbol.value.integer]))

        last_clock = dut.demod_symbol_clk.value.integer

    matches = find_matches(recovered_bitstream, np.array([int(bit) for bit in compare]))
    vals = np.array([])
    for delta, count in period_counts.items():
        vals = np.concatenate((vals, [delta] * count))

    rmse = np.sqrt(np.mean((SAMP_RATE - vals) ** 2))

    if hasattr(dut.cr, "MATCHED_FILTER_CLOCK_RECOVERY"):
        sim_matches, sim_high_clocks, sim_rmse, sim_recovered_bitstream = cdr(ifreq, DF, BT, SAMP_RATE, test_seq, amp, np.array([int(bit) for bit in compare]), 0, 0, 0, True)
    else:
        sim_matches, sim_high_clocks, sim_rmse, sim_recovered_bitstream = cdr(ifreq, DF, BT, SAMP_RATE, test_seq, amp, np.array([int(bit) for bit in compare]), dut.cr.E_K_SHIFT.value, dut.cr.TAU_SHIFT.value, dut.cr.SAMPLE_POS.value, False)
    
    assert len(sim_matches) == len(packet_detections), "Number of packets detected not equal"
    assert len(packet_detections) == packets_expected, "Incorrect number of packets detected"

    dut._log.info(f"Bitstream length:\n\tSimulator: {len(sim_recovered_bitstream)}; RTL: {len(recovered_bitstream)}")
    dut._log.info(f"RMSE:\n\tSimulator: {sim_rmse}; RTL: {rmse}")

    for match_num, (sim_match, match) in enumerate(zip(sim_matches, matches)):
        if sim_match[0] != match[0] or sim_match[1] != match[1]:
            dut._log.info(f"Match {match_num}. Simulator: {sim_match}; RTL: {match}")
        assert sim_match[0] == match[0], f"{match_num}. Match values not equal"
        assert sim_match[1] == match[1], f"{match_num}. Match positions not equal"

    for clk, (sim_clock, clock) in enumerate(zip(sim_high_clocks, high_clocks)):
        if sim_clock != clock:
            dut._log.info(f"High clock {clk}. Simulator: {sim_clock}; RTL: {clock}")
        assert sim_clock == clock, f"High clock {clk} positions not equal"

    assert sim_rmse == rmse, "RMSE not equal"
    assert ''.join([str(bit) for bit in sim_recovered_bitstream]) == ''.join([str(bit) for bit in recovered_bitstream]), "Bitstreams not equal"


@cocotb.test()
async def test_packet(dut):
    """Test a single packet"""
    packet = load_example_packet("connectable_whitened_37")
    compare = packet[8:]
    bitstream = packet + packet[-1] * (376 - len(packet))

    test_seq = createFSK(bitstream, amp, ifreq, DF, SAMP_RATE, BT, offset)
    await test_cdr(dut, test_seq, compare, 1)
    dut._log.info("Packet test passed")


@cocotb.test()
async def test_packet_random(dut):
    """Test a single packet in a random position"""
    packet = load_example_packet("connectable_whitened_37")
    compare = packet[8:]
    
    initial_phase = random.uniform(0, 2 * pi)
    test_seq = createFSK(packet, amp, ifreq, DF, SAMP_RATE, BT, offset, initial_phase=initial_phase)

    total_len = SAMP_RATE * 1000
    packet_pos = random.randint(0, total_len - len(test_seq))
    rng = np.random.default_rng()
    before = rng.integers(min_val, max_val, packet_pos) + 1j * rng.integers(min_val, max_val, packet_pos)
    after = rng.integers(min_val, max_val, total_len - len(test_seq) - packet_pos) + 1j * rng.integers(min_val, max_val, total_len - len(test_seq) - packet_pos)
    test_seq = np.concatenate((before, test_seq, after))
    dut._log.info(f"Packet position: {packet_pos}")
    dut._log.info(f"Test sequence length: {len(test_seq)}")

    await test_cdr(dut, test_seq, compare, 1)
    dut._log.info("Packet in random position test passed")


@cocotb.test()
async def test_per_random(dut):
    """Simulate a full packet error rate test"""
    packet = load_example_packet("connectable_whitened_37")
    compare = packet[8:]

    num_packets = 100
    packet_spacing = 1000 * SAMP_RATE
    firesetn_packet_pos = random.randint(0, packet_spacing - 1)
    packet_positions = np.arange(firesetn_packet_pos, firesetn_packet_pos + (packet_spacing * num_packets), packet_spacing)
    rng = np.random.default_rng()
    start_offsets = rng.integers(-10, 10, len(packet_positions))
    packet_positions += start_offsets

    test_seq = np.array([], dtype=complex)
    amt_before = packet_positions[0]
    
    for i, curr in enumerate(packet_positions):
        test_seq = np.concatenate((test_seq, rng.integers(min_val, max_val, amt_before) + 1j * rng.integers(min_val, max_val, amt_before)))
        initial_phase = random.uniform(0, 2 * pi)
        test_seq = np.concatenate((test_seq, createFSK(packet, amp, ifreq, DF, SAMP_RATE, BT, offset, initial_phase=initial_phase)))
        if i < len(packet_positions) - 1:
            amt_before = packet_positions[i + 1] - curr
    
    additional = packet_spacing - (len(test_seq) % packet_spacing)
    test_seq = np.concatenate((test_seq, rng.integers(min_val, max_val, additional) + 1j * rng.integers(min_val, max_val, additional)))

    dut._log.info(f"Number of packets: {len(packet_positions)}")
    dut._log.info(f"Test sequence length: {len(test_seq)}")

    await test_cdr(dut, test_seq, compare, num_packets)
    dut._log.info("Packet in random position test passed")


def runner(proj_name, proj_path, hdl_ext="sv"):
    sim = os.getenv("SIM", "verilator")
    print(f"Running {proj_name} test")
    print(f"Project path: {proj_path}")
    

    sources = [proj_path / f"{proj_name}.{hdl_ext}"]

    runner = get_runner(sim)
    if hdl_ext in ['v', 'sv', 'verilog', 'systemverilog']:
        runner.build(
            verilog_sources=sources,
            hdl_toplevel=f"{proj_name}",
            always=True,
            build_args=[f"-I{proj_path}"],
        )
    else:
        runner.build(
            vhdl_sources=sources,
            hdl_toplevel=f"{proj_name}",
            always=True,
            build_args=[f"-I{proj_path}"],
        )

    runner.test(test_module=f"test_{proj_name}", hdl_toplevel=f"{proj_name}", test_dir=proj_path, waves=True, verbose=True)


if __name__ == "__main__":
    runner(os.path.basename(__file__).replace(".py", "").replace("test_", ""), Path(__file__).resolve().parent, "sv")