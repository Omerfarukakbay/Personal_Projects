# Tests the two link cables from the Tiva C with weak pull resistors only (nothing is driven).
# openocd -f board/ti_ek-tm4c123gxl.cfg -f host/check_cables.tcl
init
halt
proc rd {a} { return [lindex [read_memory $a 32 1] 0] }
proc orr {a m} { mww $a [expr {[rd $a] | $m}] }
proc clr {a m} { mww $a [expr {[rd $a] & ~$m}] }
set B 0x40005000; set D 0x40007000; set E 0x40024000
orr 0x400FE608 0x1A
sleep 5
proc setup {p m} { clr [expr {$p+0x400}] $m; clr [expr {$p+0x420}] $m; clr [expr {$p+0x510}] $m; clr [expr {$p+0x514}] $m; orr [expr {$p+0x51C}] $m }
setup $B 0xF8
setup $D 0x03
setup $E 0x01
proc lines {} { global B D; set b [rd [expr {$B+0x3FC}]]; set d [rd [expr {$D+0x3FC}]]
  return "PB5=[expr {$b>>5&1}] PB7=[expr {$b>>7&1}] PD1=[expr {$d>>1&1}] | PB4=[expr {$b>>4&1}] PB6=[expr {$b>>6&1}] PD0=[expr {$d&1}]" }
proc pull {p m up} { if {$up} { clr [expr {$p+0x514}] $m; orr [expr {$p+0x510}] $m } else { clr [expr {$p+0x510}] $m; orr [expr {$p+0x514}] $m }; sleep 5 }
foreach {n m} {PB5 0x20 PB4 0x10} { foreach up {1 0 1 0} { pull $B $m $up; echo "pull on $n $up : [lines]" }; clr [expr {$B+0x510}] $m; clr [expr {$B+0x514}] $m }
pull $B 0x08 0; pull $E 0x01 0
echo "supply pins with pull-down: PB3=[expr {[rd [expr {$B+0x3FC}]]>>3&1}] PE0=[expr {[rd [expr {$E+0x3FC}]]&1}]  (1 = Basys 3 has power)"
reset run
shutdown
