# MAC and 16-input dot product (dot16) on Basys 3

A signed multiply-accumulate unit in Verilog, taken from a LUT-only version to a DSP48E1 mapping,
then used as the core of a 16-input neuron: `result = w[0]*x[0] + ... + w[15]*x[15]`.

- Board / part: Digilent Basys 3, Artix-7 `xc7a35tcpg236-1`
- Tool: Vivado (synthesis, implementation, xsim)
- Number format: Q1.7 inputs, Q2.14 products, 24-bit accumulator
- Reference model: Python (`sim/golden_mac.py`), compared bit for bit by the testbenches

## Files

| File | What it is |
|---|---|
| `rtl/mac_pipe.v` | 3-stage pipelined MAC, saturate or wrap |
| `rtl/mac_dsp_preg.v` | MAC with all registers, including the accumulator, inside one DSP48E1; wraps and sets a sticky overflow flag |
| `rtl/weight_rom.v`, `rtl/x_ram.v` | 16 x 8-bit weight ROM and input RAM, forced into block RAM |
| `rtl/dot16.v` | 16-element dot product: both memories, the DSP MAC and the control counter |
| `rtl/sync2.v` | Two-flip-flop synchroniser for a 1-bit asynchronous input |
| `sim/` | Self-checking testbenches, test vectors and the Python scripts that generate them |
| `constraints/mac.xdc` | Clock and I/O delay constraints for the week 5 MAC runs |

## Results (post-implementation)

### Pipelining (LUT-only MAC, 10 ns clock, data path delay)

| Slowest path of each kind | Combinational MAC | Pipelined MAC |
|---|---|---|
| input pin to register | **9.253 ns** (multiply + add + saturate) | 2.810 ns |
| register to register | 3.210 ns | **4.426 ns** (multiplier stage) |
| register to output pin | 4.403 ns | 4.364 ns |
| LUT / FF / DSP | 96 / 25 / 0 | 98 / 60 / 0 |

The longest logic path went from 9.25 ns to 4.43 ns, at the cost of 35 flip-flops and two cycles of
latency (throughput stays one result per cycle). The 9.25 ns path starts at an input pin, so it includes
the input buffer. Overall WNS barely changed, and both versions miss 5 ns with these I/O delay
constraints, because the pin paths then dominate. The combinational source (`mac_comb.v`) is not in
this folder.

### DSP48E1 mapping and dot16 (5 ns clock, 200 MHz, `create_clock` constraint only)

| Design | LUT | FF | DSP | BRAM tile | WNS |
|---|---|---|---|---|---|
| `mac_dsp_preg` | 2 | 4 | 1 | 0 | +3.402 ns |
| `dot16` | 16 | 44 | 1 | 1 | +0.789 ns |

- `mac_dsp_preg` replaces saturation with wrap-around plus an overflow flag: saturation logic inside the
  accumulate loop stops Vivado from using the DSP output register.
- `dot16` takes 21 cycles from `start` to `done`; `tb_dot16` passes 8 of 8 vectors.
- Its critical path runs from the block RAM output to the DSP input register.

## Simulating in Vivado

1. Add the files in `rtl/` as design sources.
2. Add the testbench and all `.mem` and `.txt` files in `sim/` as simulation sources.
3. Set the testbench as the simulation top (`tb_mac_pipe`, `tb_mac_dsp_preg`, `tb_dot16` or `tb_sync2`),
   launch the simulation and `run all`. Each prints PASS or FAIL.

For `dot16` synthesis, also add `sim/weights.mem` so the ROM can be initialised.

For the 200 MHz runs, use only the `create_clock` line of `constraints/mac.xdc` with a 5 ns period.

## Regenerating test vectors

Run inside `sim/`:

```bash
python golden_mac.py
python make_sat_vectors.py
python make_wrap_vectors.py
python gen_dot16.py
```
