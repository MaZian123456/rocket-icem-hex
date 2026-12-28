# Native Pointwise read-only acceptance for a single FLUID zone with linear HEXA_8.
# Run in the product's batch tclsh, in its own process. No project is saved.
# Arguments: file.cgns expected_node_count expected_cell_count [Examine functions ...]
# Volume and cell types are always checked. The counts must describe the final file.
set epoch [clock milliseconds]
proc tell {args} {
 global epoch
 puts [format "%.2fs %s" [expr {([clock milliseconds]-$epoch)*0.001}] [join $args " "]]
 flush stdout
}
if {[llength $argv]<3} {error "Usage: file nodes cells ?metrics ...?"}
lassign $argv file n m
if {![string is integer -strict $n] || ![string is integer -strict $m] || $m<1 || $n<8} {
 error "Provide positive expected counts for a linear hexahedral grid"
}
set file [file normalize $file]
if {![file isfile $file]} {error "CGNS does not exist"}
package require PWI_Glyph
tell [pw::Application getVersion]
tell reading [file tail $file]
set blocks [pw::Grid import -type CGNS $file]
if {[llength $blocks] != 1} {error "Expected one zone of HEX8"}
set b [lindex $blocks 0]
tell block [$b getName] nodes [$b getPointCount] cells [$b getCellCount] blockFaces [$b getFaceCount]
if {[$b getPointCount]!=$n||[$b getCellCount]!=$m} {error "Count mismatch"}
set checks [lrange $argv 3 end]
foreach type {BlockVolume BlockCellType} {if {[lsearch -exact $checks $type]<0} {lappend checks $type}}
foreach type $checks {
 set e [pw::Examine create $type]
 $e addEntity $blocks
 $e examine
 # For a categorical field an unqualified getValueCount can count just one item.
 set count [$e getValueCount $b]
 set lo [$e getMinimum]
 set hi [$e getMaximum]
 set avg [$e getAverage]
 tell $type $count min $lo max $hi avg $avg
 if {$type eq "BlockCellType"} {
  set tally 0
  foreach cat [$e getCategories] {
   set nc [$e getCategoryCount $cat]
   tell category $cat $nc
   if {$cat eq "Hex"} {set tally $nc} elseif {$nc!=0} {error "Non-Hex category $cat"}
  }
  if {$tally!=$m} {error "Check the Hex cell category total"}
 }
 $e delete
 if {$type eq "BlockCellType" && ($lo!=8 || $hi!=8 || $count!=$m)} {error "Non HEX8 elements or missing cells"}
 if {$type eq "BlockVolume" && (!($lo>0 && $hi<Inf) || $count!=$m)} {error "Nonpositive or missing volumes"}
}
tell SUCCESS
