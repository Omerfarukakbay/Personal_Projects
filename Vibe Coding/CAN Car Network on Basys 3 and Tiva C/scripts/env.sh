# Finds the tools: .tools in this project (scripts/get_tools.sh) or those of the motor project next to it.
for d in "${TOOLS:-}" "$PWD/.tools" "$PWD/../motor-hil/.tools"; do [ -n "$d" ] && [ -d "$d/oss" ] && { T=$(cd "$d" && pwd); break; }; done
[ -n "${T:-}" ] && export PATH="$T/oss/oss-cad-suite/bin:$PATH"
mkdir -p build
RTL=$(echo rtl/{can_core,lab_top,vehicle,injector,recorder,msg_rx,msg_tx,uart_rx,uart_tx,sync2,seg7,tester,vga_bus,ps2_mouse}.v)
OBJ=$(mktemp -d); trap 'rm -rf "$OBJ"' EXIT        # Verilator's makefiles fail in paths with spaces
vsim() { local top=$1; shift; verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style --top-module "$top" -Irtl -Mdir "$OBJ/$top" "$@" > "build/verilator_$top.log" 2>&1 || { grep -A3 %Error "build/verilator_$top.log"; exit 1; }; }
