# Motor Control Hardware-in-the-Loop on Basys 3 and Tiva C

**The FPGA is the motor, the microcontroller is the controller. Two boards, one closed loop, checked bit for bit against simulation.**

[▶ Watch the 3-minute video](video/motor_hil.mp4) (narrated; open the link, then *View raw* or download)

![Live dashboard on the real boards](docs/images/dashboard.png)

> **This is a vibe-coding project.** The code, tests, documentation and video were written by an AI (Claude Opus 5.6 in Claude Code),
> working on its own on the connected boards after one short briefing by Ömer Faruk Akbay. It extends the hand-written FPGA projects
> in this repository ([UART](../../Embedded%20Systems/UART%20Echo%20on%20Basys%203%20FPGA), [MAC and dot16](../../Embedded%20Systems/MAC%20and%20Dot16%20on%20Basys%203%20FPGA)).
> All hardware numbers below were measured on the two real boards; what was only simulated is marked as such.

---

## What it does

Testing a motor controller on a real motor is slow and can destroy hardware. In industry the motor is therefore often replaced by a
real-time simulator: *hardware-in-the-loop* (HIL) testing. This project builds a small one:

- **Basys 3 (Artix-7, Verilog):** solves the equations of a 24 V DC motor in 1 µs steps, including PWM ripple, friction, load, a
  4096-count encoder, a 12-bit current sensor with noise, and faults that can be switched on.
- **Tiva C LaunchPad (Cortex-M4F, bare-metal C):** controls position, speed and current at 10 kHz and must recognise every fault.
- **PC (Python):** passes the messages between the boards, runs the test campaign and shows a live dashboard.

```mermaid
flowchart LR
  subgraph FPGA["Basys 3 · Verilog"]
    PWM["PWM 20 kHz"] --> M["DC motor<br/>1 µs steps, one DSP48E1"]
    M --> ENC["encoder"] & ADC["12-bit current ADC"]
    F["fault injection"] -.-> ENC & ADC & M
  end
  subgraph MCU["Tiva C · C"]
    OBS["encoder tracking"] --> POS["position 1 kHz"] --> SPD["speed 1 kHz"] --> CUR["current 10 kHz"]
    SUP["supervision"] -.->|bridge off| CUR
  end
  ENC & ADC -->|"SENSE frame"| PC(("PC<br/>forwards<br/>and logs")) --> OBS
  CUR -->|"STEP frame: duty"| PC --> PWM
```

## Results

**13 of 13 scenarios pass on the hardware. 22,600 control periods (2.26 million motor steps), 0 differences between the boards and the simulation.**

"Bit-exact" compares every logged value of every control period: the motor's current, speed and position inside the FPGA, both
sensor values, and the controller's duty, state, faults, speed estimate and references.

| Scenario | Measured on the boards | Limit | Bit-exact |
|---|---|---|---|
| Current steps, +5 A then -5 A | rise time to 90 %: 1.00 ms<br>overshoot: 6.68 %<br>settling to 5 %: 1.50 ms | <= 1 ms<br><= 10 %<br><= 3 ms | 500 / 500 |
| Speed step to 200 rad/s, then a 4 A load | overshoot: 0.72 %<br>settling to 2 %: 32.10 ms<br>steady-state error: 0.07 rad/s<br>speed dip at 4 A load: 25.45 rad/s<br>load recovery to 2 %: 8.70 ms | <= 5 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 20 ms | 2000 / 2000 |
| Full-speed reversal | reversal +300 to -300 settled in: 81.00 ms<br>peak current: 4.39 A | <= 100 ms<br><= 12 A | 2000 / 2000 |
| Position: two turns forward, then back | overshoot: 0.00 counts<br>two turns settled in: 109.10 ms<br>final error: 2.77 counts | <= 4 counts<br><= 130 ms<br><= 4 counts | 3300 / 3300 |
| Hot winding (resistance +40 %) | overshoot: 0.81 %<br>settling to 2 %: 32.30 ms<br>steady-state error: 0.06 rad/s<br>speed dip at 4 A load: 26.35 rad/s<br>load recovery to 2 %: 8.60 ms | <= 5 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 20 ms | 2000 / 2000 |
| Double inertia | overshoot: 5.10 %<br>settling to 2 %: 39.60 ms<br>steady-state error: 0.10 rad/s<br>speed dip at 4 A load: 17.89 rad/s<br>load recovery to 2 %: 14.20 ms | <= 8 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 25 ms | 2000 / 2000 |
| Fault: encoder cable breaks | detected within: 9.20 ms | <= 30 ms | 1200 / 1200 |
| Fault: encoder line A stuck low | detected within: 9.20 ms | <= 30 ms | 1200 / 1200 |
| Fault: current sensor dead | detected within: 11.30 ms | <= 50 ms | 1200 / 1200 |
| Fault: rotor jammed | detected within: 261.30 ms | <= 300 ms | 4000 / 4000 |
| Fault: supply drops to 14 V | detected within: 0.00 ms | <= 1 ms | 1000 / 1000 |
| Fault: current sensor offset at start-up | detected within: 6.40 ms | <= 10 ms | 200 / 200 |
| Speed step again, over a damaged serial link | overshoot: 0.72 %<br>settling to 2 %: 32.10 ms<br>steady-state error: 0.07 rad/s<br>speed dip at 4 A load: 25.45 rad/s<br>load recovery to 2 %: 8.70 ms | <= 5 %<br><= 60 ms<br><= 0.5 rad/s<br><= 40 rad/s<br><= 20 ms | 2000 / 2000 |

![Speed step and load, measured on the boards](docs/images/speed_step.png)

| | |
|---|---|
| FPGA resources | 2571 LUT positions (12 %), 1423 flip-flops, 3 DSP48E1 (the motor needs 1), 0 block RAM |
| FPGA timing | 139.6 MHz possible, 100 MHz needed (estimate by nextpnr, not Vivado sign-off) |
| Motor step | 21 of 100 clock cycles |
| Control step on the Tiva C | at most 592 cycles = 7.4 µs of the 100 µs available |
| Firmware size | 5.5 KB flash, 0.5 KB static RAM |
| Fixed-point error of the motor model | 11 mA and 0.07 rad/s against double-precision RK4 |
| FPGA alone, random commands, faults and motors | 600,000 motor steps, 0 differences |

## How it works

### The exact loop over USB (lockstep)

There are no wires between the boards. Each message advances the motor by exactly one control period of 100 µs, then the FPGA waits.
USB delays therefore cannot change the result, and every run can be repeated exactly. The price: motor time runs roughly 20 to 40 times slower
than real time (250 to 500 control periods per second).

```
A5 | type | length | sequence number (2) | data | CRC-16 (2)
```

The PC forwards the frames unchanged, so the CRC protects the full path from board to board. If a frame is lost, the PC sends it again.
A board that already handled this sequence number **repeats its stored answer instead of calculating again**, so nothing happens twice.
The test *damaged serial link* flips random bits: 178 damaged bytes, 177 repeats, identical result.

### The motor on one DSP slice ([`rtl/plant.v`](rtl/plant.v))

```
i     += dt/L * (V - R*i - K*w)
w     += dt/J * (K*i - T_load - B*w)  -/+ friction (with real standstill)
theta += dt * w
```

All 8 products share one pipelined 25x18-bit multiply-accumulate. States have 48 to 56 bits. The PWM signal is measured by counting
how many of 100 clocks it was high in each microsecond, so the 20 kHz ripple is part of the simulation. All motor parameters can be changed while it runs.

### The controller ([`firmware/control.c`](firmware/control.c))

The file has no hardware access. The same source runs on the Tiva C and, compiled for the PC, in the simulation. Single-precision floats
without fused multiply-add give identical bits on both.

The supervision compares the encoder speed with a second estimate from voltage and current (back-EMF). If they disagree, a sensor is
broken: if the encoder stands still it is the encoder, otherwise it is reported as a sensor fault. The bridge is then opened until the fault is cleared.

## Mistakes the test bench found

**A dead current sensor was not noticed.** The first version required 10 ms of disagreement *in a row*. But without current feedback the
loop oscillates, the disagreement keeps crossing zero, and each crossing reset the counter, while up to 28 A flowed. Now the counter counts back
one step instead of restarting, and the threshold grows with the current. In simulation with random motors, detection rose from 9 of 60 (new threshold, old counter) to 40 of 40, with 0 false alarms in 80 healthy runs.

![Dead current sensor before and after the fix](docs/images/dead_sensor.png)

**9 % speed overshoot that no gain could remove.** The encoder filter reports the speed about 1 ms late, and the integrator wound up on
this delay during every ramp. Delaying the reference by the same time reduced the overshoot to 0.7 %.

## Limits

- **No real motor was driven.** The motor is a model with constant parameters; heating, saturation and cogging are not included.
- **The wired mode has not been tested with wires.** The FPGA side passes its simulation (PWM in, encoder and SPI out). The firmware side was
  only checked without a motor connected: it runs, detects the missing encoder and stops when the PC goes silent.
- **Detection takes time.** With a cut encoder the motor can still speed up strongly during the 9 ms before shutdown (from 1430 to about 3180 rpm in one live run),
  and with a dead current sensor 28 A flow before the bridge opens. A real drive also needs a hardware overcurrent switch-off.
- A dead current sensor is only noticed once current flows. At very low load it can stay hidden.

## Run it

Linux, Basys 3 and EK-TM4C123GXL connected by USB (Tiva: DEBUG port).

```bash
scripts/get_tools.sh                                  # FPGA tools and Python packages into .tools/
scripts/load_fpga.sh                                  # prebuilt bitstream, volatile
make -C firmware flash                                # build and flash the controller
.tools/venv/bin/python host/run_tests.py              # all 13 scenarios on the boards, about 1 minute
.tools/venv/bin/python host/live.py                   # dashboard: http://localhost:8790
```

Without boards:

```bash
scripts/sim.sh                                        # Verilog simulations (Verilator)
.tools/venv/bin/python host/run_tests.py --sil        # test campaign in simulation
.tools/venv/bin/python host/check_margins.py          # random motors, false alarms and detection rate
```

Rebuild the bitstream with `scripts/build_fpga.sh` (Yosys, nextpnr, Project X-Ray; no Vivado). `create_clock` and the pins are in [`constraints/basys3.xdc`](constraints/basys3.xdc).

On the board: the display shows the speed in rpm, LD15 to LD8 the current (2 A each), LD7 to LD4 the active faults, LD3 wired mode, LD2 bridge on, LD1 link, LD0 heartbeat.
The Tiva's LED is blue (idle), cyan (calibrating), green (running) or red (fault).

## Wired mode (prepared, for later)

With nine jumper wires the loop runs in real time: real PWM, encoder and SPI signals. Both boards use 3.3 V.
**Connect the wires with both boards switched off, ground first.** Then set SW15 of the Basys 3 to 1 and send the parameter `HW_MODE = 1` to the Tiva C.

| Signal | Tiva C pin | Basys 3 Pmod JA | Direction |
|---|---|---|---|
| PWM (M0PWM0) | PB6 | JA1 (J1) | Tiva → FPGA |
| DIR | PE4 | JA2 (L2) | Tiva → FPGA |
| EN | PE5 | JA3 (J2) | Tiva → FPGA |
| Encoder A (PhA1) | PC5 | JA4 (G2) | FPGA → Tiva |
| Encoder B (PhB1) | PC6 | JA7 (H1) | FPGA → Tiva |
| SPI clock (SSI0Clk) | PA2 | JA8 (K2) | Tiva → FPGA |
| SPI chip select (SSI0Fss) | PA3 | JA9 (H2) | Tiva → FPGA |
| SPI data (SSI0Rx) | PA4 | JA10 (G3) | FPGA → Tiva |
| Ground | GND | JA5 or JA11 | |

Leave PD0 of the LaunchPad unused: it is connected to PB6 through resistor R9. In wired mode the supply voltage is assumed to be 24 V, so the undervoltage test needs lockstep mode.

## Files

| Path | Content |
|---|---|
| `rtl/` | Verilog: motor, PWM, encoder, ADC, SPI, UART, framing, top level |
| `sim/` | Testbenches and the generator for random UART conversations (bad CRCs, repeats, cut-off frames, faults) |
| `firmware/` | Tiva C: `control.c` (controller), `main.c` (drivers), start-up code, linker script |
| `host/hil/` | Python: bit-exact motor model, PC build of the controller, serial links, scenarios |
| `host/` | Test campaign, dashboard, single-board checks, figures |
| `results/` | Hardware logs of every scenario and `summary.json` |
| `prebuilt/` | Bitstream and firmware used for these results |
| `video/` | The video and the scripts that made it |

---

*Vibe-coded with [Claude Code](https://claude.com/claude-code), 2026.*
