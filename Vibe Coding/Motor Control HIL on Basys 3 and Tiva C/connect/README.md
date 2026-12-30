# Plugging the Tiva C straight into the Basys 3

`simulate.py` tries all 576 positions (2 headers, 2 rotations, both sides of the Basys 3, every sideways and height shift).
For each one it pushes the boards together until something touches, checks every pin contact, and looks for a complete set of motor signals.
Open `viewer.html` for the 3D view. `positions.csv` and `contacts.csv` hold every result.

| Result | Positions |
|---|---|
| Works | 14 |
| Tight: a Tiva button is pressed against a port | 74 |
| Safe, but too few signals | 300 |
| Dangerous: short circuit, 5 V on the FPGA, or RESET/button on a supply | 188 |

## The 14 positions that work

| # | Tiva header | Port | Signals | Current value over | Tiva stands |
|---|---|---|---|---|---|
| 1 | J2/J4 up | JC | 6 | UART2 | upright |
| 2 | J2/J4 up | JA | 6 | UART2 | upright |
| 3 | J2/J4 up | JC | 6 | UART1 | upright |
| 4 | J2/J4 up | JA | 6 | UART1 | upright |
| 5 | J2/J4 down | JB | 8 | SPI SSI0 | below the Basys 3 |
| 6 | J2/J4 down | JB | 6 | UART3 | below the Basys 3 |
| 7 | J2/J4 down | JB | 6 | UART1 | below the Basys 3 |
| 8 | J2/J4 down | JB | 6 | UART1 | below the Basys 3 |
| 9 | J2/J4 down | JXADC | 8 | SPI SSI0 | below the Basys 3 |
| 10 | J2/J4 down | JXADC | 6 | UART3 | below the Basys 3 |
| 11 | J2/J4 down | JXADC | 6 | UART1 | below the Basys 3 |
| 12 | J2/J4 down | JXADC | 6 | UART1 | below the Basys 3 |
| 13 | J2/J4 down | JB+JC | 8 | SPI SSI0 | below the Basys 3 |
| 14 | J2/J4 down | JXADC+JA | 8 | SPI SSI0 | below the Basys 3 |

## Six columns in JB, three in the air, one in JC

This position fits mechanically, but every version of it is dangerous:

| Tiva header | Reason |
|---|---|
| J2/J4 up | J2.5 RESET on JB12: RESET button and debugger short 3.3 V to ground |
| J1/J3 up | J3.1 5V on JB1: 5 V on a 3.3 V FPGA pin |
| J2/J4 down | J2.5 RESET on JB5: Tiva is held in reset |
| J1/J3 down | J3.1 5V on JC7: 5 V on a 3.3 V FPGA pin |

## Position 1 on the real boards

Tested on 30 December 2026: it fits, and the contacts are where the model expects them. The Tiva C measured ground on PC4, 3.3 V on PB3 and PE0, and free lines on the seven signal pins.

**Power order: Tiva C first, Basys 3 last; switch off the Basys 3 first.** The simulation only judges the case with both boards on. With only the Basys 3 on, PB3 and PE0 feed the unpowered Tiva C through its protection diodes.
Positions 1 to 4, 7, 8 and 11 to 14 also have such supply contacts; check the contact list in the viewer before using one of them.

There is no direct ground contact in any of the 14 positions. Both boards share ground through the USB ports of the same computer.

## Limits

Header positions, pin length (8.4 mm) and connector depth come from data sheets. The overhang of the ports (3.9 mm) and the distance to the
board corners are scaled from the photo in the Basys 3 manual, and the heights of small parts are typical values. The 14 working positions were
therefore repeated with 400 random deviations each (parts +-0.5 mm, heights and pin length +-0.4 mm, overhang +-0.7 mm); all of them still fit.
